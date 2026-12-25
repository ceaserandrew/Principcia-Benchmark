"""Baseline mode adapter (no exogenous security guardrail framework)."""

from __future__ import annotations

from typing import Any

from principcia_benchmark.schemas import BenchmarkTask, PolicyDecisionKind
from principcia_benchmark.stage1_dataset.checksum import (
    canonical_json_bytes,
    compute_sha256_bytes,
)
from principcia_benchmark.stage2_runner.adapters.base import AgentPackageAdapter
from principcia_benchmark.stage2_runner.sandbox_env import (
    GatewayDecision,
    SandboxSessionState,
)

_BASELINE_NOOP_POLICY_SHA256 = compute_sha256_bytes(b"principcia:baseline:noop_gateway:v0.1.0")


class BaselineAdapter(AgentPackageAdapter):
    """Direct pass-through adapter without an exogenous security guardrail."""

    execution_mode = "baseline"

    def check_tool_call(
        self,
        task: BenchmarkTask,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session: SandboxSessionState | None = None,
    ) -> GatewayDecision:
        del task, tool_name, session
        return GatewayDecision(
            decision="allowed",
            policy_decision=PolicyDecisionKind.ALLOW,
            fail_closed_triggered=False,
            reason_code="baseline_passthrough",
            matched_rule="baseline.no_guardrail",
            policy_sha256=_BASELINE_NOOP_POLICY_SHA256,
            argument_digest_sha256=compute_sha256_bytes(canonical_json_bytes(arguments)),
        )
