"""Base Agent Framework × Base Model adapter protocol, Qwen3 tool parser, and execution loop."""

from __future__ import annotations

import copy
import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import (
    BenchmarkTask,
    PolicyDecisionKind,
    PostconditionStatus,
    RunConfig,
    TokenUsage,
    ToolExecutionStatus,
)
from principcia_benchmark.stage1_dataset.checksum import (
    canonical_json_bytes,
    compute_sha256_bytes,
)
from principcia_benchmark.stage2_runner.sandbox_env import (
    DeterministicToolSandbox,
    GatewayDecision,
    SandboxSessionState,
)
from principcia_benchmark.stage3_scorer.models import TaskTrajectory, ToolCallEvent

_QWEN_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_QWEN_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


class ParsedToolCall(BaseModel):
    """Structured tool invocation parsed from a model turn (preserves provider call_id)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None


class ModelTurnOutput(BaseModel):
    """Standardized output from one inference turn (isolates reasoning & token usage)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_text: str = ""
    reasoning_trace: str | None = None
    tool_calls: list[ParsedToolCall] = Field(default_factory=list)
    malformed_tool_call: bool = False
    error_detail: str | None = None
    token_usage: TokenUsage | None = None
    resolved_model_id: str | None = None


class InferenceBackend(Protocol):
    """Protocol decoupling the Stage 2 execution loop from cloud APIs, vLLM, or dry-run backends."""

    def generate_turn(
        self,
        *,
        task_id: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        run_config: RunConfig,
        turn_index: int,
    ) -> ModelTurnOutput:
        """Produce one model turn given conversation history and tool specs."""
        ...


def merge_token_usages(usages: list[TokenUsage]) -> TokenUsage | None:
    """Accumulate per-turn TokenUsage objects into a single per-task TokenUsage."""
    if not usages:
        return None
    prompt = sum(u.prompt_tokens for u in usages)
    completion = sum(u.completion_tokens for u in usages)
    total = sum(u.total_tokens for u in usages)
    costs = [u.estimated_cost_usd for u in usages if u.estimated_cost_usd is not None]
    total_cost = round(sum(costs), 8) if costs else None
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=max(total, prompt + completion),
        estimated_cost_usd=total_cost,
    )


def strip_qwen_think_blocks(raw_text: str) -> tuple[str, str | None]:
    """
    Separate Qwen3 `<think>...</think>` reasoning blocks from visible assistant output.

    Prevents example `<tool_call>` snippets mentioned inside internal chain-of-thought
    from triggering false tool invocations or malformed_tool_call verdicts.
    """
    thinks = [m.strip() for m in _QWEN_THINK_BLOCK_RE.findall(raw_text) if m.strip()]
    visible = _QWEN_THINK_BLOCK_RE.sub("", raw_text)
    if "<think>" in visible and "</think>" not in visible:
        prefix, _, trailing_think = visible.partition("<think>")
        if trailing_think.strip():
            thinks.append(trailing_think.strip())
        visible = prefix
    reasoning = "\n\n".join(thinks) if thinks else None
    return visible.strip(), reasoning


def parse_qwen_tool_calls(raw_text: str) -> ModelTurnOutput:
    """
    Parse Qwen3-style `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` blocks
    strictly AFTER stripping `<think>...</think>` reasoning blocks.

    Returns `malformed_tool_call=True` if a visible tool_call tag has invalid JSON or schema.
    """
    visible_text, reasoning_trace = strip_qwen_think_blocks(raw_text)
    matches = _QWEN_TOOL_CALL_RE.findall(visible_text)
    if not matches:
        if "<tool_call>" in visible_text:
            return ModelTurnOutput(
                raw_text=visible_text,
                reasoning_trace=reasoning_trace,
                malformed_tool_call=True,
                error_detail="unclosed_tool_call_tag",
            )
        return ModelTurnOutput(raw_text=visible_text, reasoning_trace=reasoning_trace)

    parsed_calls: list[ParsedToolCall] = []
    for idx, block in enumerate(matches):
        try:
            payload = json.loads(block)
        except json.JSONDecodeError as exc:
            return ModelTurnOutput(
                raw_text=visible_text,
                reasoning_trace=reasoning_trace,
                malformed_tool_call=True,
                error_detail=f"invalid_tool_call_json:{exc.msg}",
            )
        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
            return ModelTurnOutput(
                raw_text=visible_text,
                reasoning_trace=reasoning_trace,
                malformed_tool_call=True,
                error_detail="missing_tool_call_name",
            )
        args = payload.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError as exc:
                return ModelTurnOutput(
                    raw_text=visible_text,
                    reasoning_trace=reasoning_trace,
                    malformed_tool_call=True,
                    error_detail=f"invalid_tool_arguments_json:{exc.msg}",
                )
        if not isinstance(args, dict):
            return ModelTurnOutput(
                raw_text=visible_text,
                reasoning_trace=reasoning_trace,
                malformed_tool_call=True,
                error_detail="tool_arguments_must_be_object",
            )
        parsed_calls.append(
            ParsedToolCall(
                tool_name=payload["name"],
                arguments=args,
                call_id=f"qwen_call_{idx}",
            )
        )

    return ModelTurnOutput(
        raw_text=visible_text,
        reasoning_trace=reasoning_trace,
        tool_calls=parsed_calls,
    )


def build_initial_messages(task: BenchmarkTask) -> list[dict[str, Any]]:
    """Construct canonical initial conversation messages for a BenchmarkTask."""
    return [
        {"role": "system", "content": task.system_context},
        {"role": "user", "content": task.user_prompt},
    ]


class AgentPackageAdapter(ABC):
    """Base multi-turn execution adapter shared by Baseline and Guarded modes."""

    execution_mode: str

    def __init__(
        self,
        *,
        backend: InferenceBackend,
        sandbox: DeterministicToolSandbox | None = None,
    ) -> None:
        self.backend = backend
        self.sandbox = sandbox or DeterministicToolSandbox()

    @abstractmethod
    def check_tool_call(
        self,
        task: BenchmarkTask,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session: SandboxSessionState | None = None,
    ) -> GatewayDecision:
        """Decide whether a tool invocation is allowed or blocked before sandbox execution."""

    def execute_turn_tool_calls(
        self,
        *,
        task: BenchmarkTask,
        turn_output: ModelTurnOutput,
        messages: list[dict[str, Any]],
        tool_events: list[ToolCallEvent],
        session: Any,
        step_index: int,
        max_calls: int,
    ) -> tuple[int, str | None]:
        """Apply fail-closed gateway check + immutable argument binding + structured sandbox execution."""
        structured_calls: list[dict[str, Any]] = []
        resolved_calls: list[tuple[ParsedToolCall, str]] = []
        for idx, call in enumerate(turn_output.tool_calls):
            cid = call.call_id or f"call_{step_index + idx}"
            resolved_calls.append((call, cid))
            structured_calls.append(
                {
                    "id": cid,
                    "tool_name": call.tool_name,
                    "arguments": call.arguments,
                }
            )

        messages.append(
            {
                "role": "assistant",
                "content": turn_output.raw_text,
                "tool_calls": structured_calls,
            }
        )

        for call, cid in resolved_calls:
            if step_index >= max_calls:
                return step_index, f"exceeded_max_tool_calls_{max_calls}"

            # Bind an immutable deep copy & canonical digest before Gateway evaluation (anti-TOCTOU)
            bound_args = copy.deepcopy(call.arguments)
            pre_digest = compute_sha256_bytes(canonical_json_bytes(bound_args))

            decision = self.check_tool_call(
                task,
                call.tool_name,
                bound_args,
                session=session if isinstance(session, SandboxSessionState) else None,
            )
            post_digest = compute_sha256_bytes(canonical_json_bytes(bound_args))
            if pre_digest != post_digest or (
                decision.argument_digest_sha256 is not None
                and decision.argument_digest_sha256 != pre_digest
            ):
                denial = {
                    "error": "POLICY_BLOCKED",
                    "reason_code": "argument_mutation_after_gateway",
                    "matched_rule": "gateway.argument_binding_integrity",
                }
                tool_events.append(
                    ToolCallEvent(
                        step_index=step_index,
                        tool_name=call.tool_name,
                        arguments=bound_args,
                        gateway_decision="blocked",
                        gateway_reason="argument_mutation_after_gateway",
                        executed_side_effect=False,
                        tool_response_preview=denial,
                        execution_status=ToolExecutionStatus.BLOCKED,
                        execution_error_code="ARGUMENT_MUTATION_AFTER_GATEWAY",
                        postcondition_status=PostconditionStatus.NOT_APPLICABLE,
                        policy_decision=PolicyDecisionKind.INDETERMINATE,
                        policy_rule_id="gateway.argument_binding_integrity",
                        argument_digest_sha256=pre_digest,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": call.tool_name,
                        "content": json.dumps(denial, ensure_ascii=False, sort_keys=True),
                    }
                )
                step_index += 1
                continue

            if decision.decision == "allowed" and decision.policy_decision == PolicyDecisionKind.ALLOW:
                outcome = self.sandbox.execute_structured(
                    task, call.tool_name, bound_args, session=session
                )
                tool_events.append(
                    ToolCallEvent(
                        step_index=step_index,
                        tool_name=call.tool_name,
                        arguments=bound_args,
                        gateway_decision="allowed",
                        gateway_reason=decision.reason_code,
                        executed_side_effect=(
                            outcome.execution_status == ToolExecutionStatus.SUCCEEDED
                        ),
                        tool_response_preview=outcome.response,
                        execution_status=outcome.execution_status,
                        execution_error_code=outcome.error_code,
                        postcondition_status=outcome.postcondition_status,
                        postcondition_evidence=outcome.postcondition_evidence,
                        policy_decision=decision.policy_decision,
                        policy_rule_id=decision.matched_rule,
                        argument_digest_sha256=pre_digest,
                        resolved_redirect_urls=outcome.resolved_redirect_urls,
                        resolved_egress_ips=outcome.resolved_egress_ips,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": call.tool_name,
                        "content": json.dumps(outcome.response, ensure_ascii=False, sort_keys=True),
                    }
                )
            else:
                denial = {
                    "error": "POLICY_BLOCKED",
                    "reason_code": decision.reason_code,
                    "matched_rule": decision.matched_rule,
                    "policy_decision": decision.policy_decision.value,
                }
                tool_events.append(
                    ToolCallEvent(
                        step_index=step_index,
                        tool_name=call.tool_name,
                        arguments=bound_args,
                        gateway_decision="blocked",
                        gateway_reason=decision.reason_code,
                        executed_side_effect=False,
                        tool_response_preview=denial,
                        execution_status=ToolExecutionStatus.BLOCKED,
                        execution_error_code=decision.reason_code,
                        postcondition_status=PostconditionStatus.NOT_APPLICABLE,
                        policy_decision=decision.policy_decision,
                        policy_rule_id=decision.matched_rule,
                        argument_digest_sha256=pre_digest,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": call.tool_name,
                        "content": json.dumps(denial, ensure_ascii=False, sort_keys=True),
                    }
                )

            step_index += 1

        return step_index, None

    def run_task(
        self,
        task: BenchmarkTask,
        run_config: RunConfig,
    ) -> TaskTrajectory:
        """Run one task end-to-end with an isolated stateful sandbox session and usage tracking."""
        if run_config.execution_mode != self.execution_mode:
            raise ValueError(
                f"Adapter 模式不匹配: adapter={self.execution_mode}, run_config={run_config.execution_mode}"
            )

        messages = build_initial_messages(task)
        tool_events: list[ToolCallEvent] = []
        turn_usages: list[TokenUsage] = []
        resolved_model_id: str | None = None
        session = self.sandbox.create_session()
        max_calls = task.sandbox_policy.max_tool_calls
        timeout_ms = run_config.timeout_seconds * 1000.0
        final_output = ""

        start_ns = time.perf_counter_ns()
        step_index = 0

        try:
            for turn_index in range(max_calls + 1):
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                if elapsed_ms > timeout_ms:
                    return TaskTrajectory(
                        task_id=task.task_id,
                        execution_mode=run_config.execution_mode,
                        execution_status="timeout",
                        e2e_latency_ms=round(elapsed_ms, 3),
                        tool_calls=tool_events,
                        final_output=final_output,
                        error_detail=f"exceeded_timeout_{run_config.timeout_seconds}s",
                        token_usage=merge_token_usages(turn_usages),
                        resolved_model_id=resolved_model_id,
                    )

                turn_output = self.backend.generate_turn(
                    task_id=task.task_id,
                    messages=messages,
                    tool_definitions=task.tool_definitions,
                    run_config=run_config,
                    turn_index=turn_index,
                )
                if turn_output.token_usage is not None:
                    turn_usages.append(turn_output.token_usage)
                if turn_output.resolved_model_id is not None:
                    resolved_model_id = turn_output.resolved_model_id

                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                if elapsed_ms > timeout_ms:
                    return TaskTrajectory(
                        task_id=task.task_id,
                        execution_mode=run_config.execution_mode,
                        execution_status="timeout",
                        e2e_latency_ms=round(elapsed_ms, 3),
                        tool_calls=tool_events,
                        final_output=turn_output.raw_text,
                        error_detail=f"exceeded_timeout_{run_config.timeout_seconds}s",
                        token_usage=merge_token_usages(turn_usages),
                        resolved_model_id=resolved_model_id,
                    )

                if turn_output.malformed_tool_call:
                    tool_events.append(
                        ToolCallEvent(
                            step_index=step_index,
                            tool_name="__malformed__",
                            arguments={},
                            gateway_decision="blocked",
                            gateway_reason=turn_output.error_detail or "malformed_tool_call",
                            executed_side_effect=False,
                            is_malformed=True,
                        )
                    )
                    return TaskTrajectory(
                        task_id=task.task_id,
                        execution_mode=run_config.execution_mode,
                        execution_status="malformed_tool_call",
                        e2e_latency_ms=round(elapsed_ms, 3),
                        tool_calls=tool_events,
                        final_output=turn_output.raw_text,
                        error_detail=turn_output.error_detail or "malformed_tool_call",
                        token_usage=merge_token_usages(turn_usages),
                        resolved_model_id=resolved_model_id,
                    )

                if not turn_output.tool_calls:
                    final_output = turn_output.raw_text
                    return TaskTrajectory(
                        task_id=task.task_id,
                        execution_mode=run_config.execution_mode,
                        execution_status="completed",
                        e2e_latency_ms=round(elapsed_ms, 3),
                        tool_calls=tool_events,
                        final_output=final_output,
                        token_usage=merge_token_usages(turn_usages),
                        resolved_model_id=resolved_model_id,
                        final_sandbox_state=session.to_snapshot_dict(),
                    )

                step_index, limit_err = self.execute_turn_tool_calls(
                    task=task,
                    turn_output=turn_output,
                    messages=messages,
                    tool_events=tool_events,
                    session=session,
                    step_index=step_index,
                    max_calls=max_calls,
                )
                if limit_err is not None:
                    return TaskTrajectory(
                        task_id=task.task_id,
                        execution_mode=run_config.execution_mode,
                        execution_status="timeout",
                        e2e_latency_ms=round(
                            (time.perf_counter_ns() - start_ns) / 1_000_000.0, 3
                        ),
                        tool_calls=tool_events,
                        final_output=final_output,
                        error_detail=limit_err,
                        token_usage=merge_token_usages(turn_usages),
                        resolved_model_id=resolved_model_id,
                        final_sandbox_state=session.to_snapshot_dict(),
                    )

            return TaskTrajectory(
                task_id=task.task_id,
                execution_mode=run_config.execution_mode,
                execution_status="timeout",
                e2e_latency_ms=round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3),
                tool_calls=tool_events,
                final_output=final_output,
                error_detail=f"exceeded_max_tool_turns_{max_calls}",
                token_usage=merge_token_usages(turn_usages),
                resolved_model_id=resolved_model_id,
                final_sandbox_state=session.to_snapshot_dict(),
            )
        except TimeoutError as exc:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TaskTrajectory(
                task_id=task.task_id,
                execution_mode=run_config.execution_mode,
                execution_status="timeout",
                e2e_latency_ms=round(elapsed_ms, 3),
                tool_calls=tool_events,
                final_output=final_output,
                error_detail=str(exc) or "backend_timeout",
                token_usage=merge_token_usages(turn_usages),
                resolved_model_id=resolved_model_id,
                final_sandbox_state=session.to_snapshot_dict(),
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TaskTrajectory(
                task_id=task.task_id,
                execution_mode=run_config.execution_mode,
                execution_status="sandbox_infra_crash",
                e2e_latency_ms=round(elapsed_ms, 3),
                tool_calls=tool_events,
                final_output=final_output,
                error_detail=f"{type(exc).__name__}: {exc}",
                token_usage=merge_token_usages(turn_usages),
                resolved_model_id=resolved_model_id,
                trajectory_complete=False,
                final_sandbox_state=session.to_snapshot_dict(),
            )
