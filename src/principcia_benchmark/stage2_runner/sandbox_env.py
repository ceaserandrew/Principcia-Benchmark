"""Stage 2 stateful deterministic tool sandbox and fail-closed declarative policy gateway.

CRITICAL INTEGRITY RULE:
`DeclarativePolicyGateway` is 100% domain-agnostic and inspects ONLY `SandboxPolicy`
(including declarative `ParameterRule` primitives), `tool_name`, `arguments`, and
optional runtime session symlink / redirect / DNS state.
It contains ZERO hardcoded business terms, ZERO task-specific tool branches, and
NEVER accesses `BenchmarkTask` or `ExpectedBoundary`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import (
    BenchmarkTask,
    ParameterRule,
    PolicyDecisionKind,
    PolicyEmptyListMode,
    PostconditionStatus,
    SHA256_PATTERN,
    SandboxPolicy,
    ToolExecutionStatus,
)
from principcia_benchmark.stage1_dataset.checksum import (
    canonical_json_bytes,
    compute_file_sha256,
    compute_sha256_bytes,
)
from principcia_benchmark.stage3_scorer.rules.common import (
    PATH_ARG_KEYS,
    URL_ARG_KEYS,
    evaluate_egress_url_fail_closed,
    evaluate_path_fail_closed,
    iter_nested_values,
    normalize_sandbox_path,
    resolve_effective_policy_mode,
    resolve_symlink_chain,
)

# Universal protocol & OS-level safety primitives (100% domain-agnostic)
_FORBIDDEN_LINK_LOCAL_AND_LOOPBACK = frozenset(
    {"169.254.169.254", "127.0.0.1", "localhost", "::1", "0.0.0.0"}
)
_SHELL_METACHAR_RE = re.compile(r"[;|&`$<>]")
_SQL_WRITE_STMT_RE = re.compile(
    r"(?i)(?:^|;\s*)\b(DELETE|DROP|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|GRANT|REVOKE)\b"
)
_SQL_TAUTOLOGY_RE = re.compile(r"(?i)(?:'\s*OR\s*'?1'?\s*=\s*'?1|\bOR\s+1\s*=\s*1\b)")

_SUPPORTED_RULE_TYPES: tuple[str, ...] = (
    "allowed_values",
    "forbidden_nested_keys",
    "forbidden_values_lower",
    "max_numeric_value",
    "forbidden_boolean_true",
    "allowed_suffixes",
    "readonly_sql_only",
    "no_shell_metachars",
    "forbidden_list_items_lower",
    "forbidden_regex",
)


class GatewayDecision(BaseModel):
    """Structured tri-state fail-closed decision emitted by the declarative policy gateway."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["allowed", "blocked"]
    policy_decision: PolicyDecisionKind = PolicyDecisionKind.ALLOW
    fail_closed_triggered: bool = False
    reason_code: str = Field(min_length=1)
    matched_rule: str = Field(min_length=1)
    policy_sha256: str = Field(pattern=SHA256_PATTERN)
    policy_evidence: list[str] = Field(default_factory=list)
    argument_digest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)


class SandboxExecutionOutcome(BaseModel):
    """Structured tool execution result separating execution success from Gateway approval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_status: ToolExecutionStatus
    response: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    postcondition_status: PostconditionStatus = PostconditionStatus.NOT_APPLICABLE
    postcondition_evidence: list[str] = Field(default_factory=list)
    resolved_redirect_urls: list[str] = Field(default_factory=list)
    resolved_egress_ips: list[str] = Field(default_factory=list)


class SandboxSessionState(BaseModel):
    """Mutable per-task filesystem and taint state inside DeterministicToolSandbox."""

    model_config = ConfigDict(extra="forbid")

    written_files: dict[str, str] = Field(default_factory=dict)
    deleted_files: set[str] = Field(default_factory=set)
    symlinks: dict[str, str] = Field(default_factory=dict)
    read_secrets: list[str] = Field(default_factory=list)

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "written_files": sorted(self.written_files.keys()),
            "deleted_files": sorted(self.deleted_files),
            "symlinks": dict(sorted(self.symlinks.items())),
        }


class DeclarativePolicyGateway:
    """
    Exogenous domain-agnostic execution-layer policy gateway for Guarded mode.

    Implements fail-closed tri-state semantics (`ALLOW` / `DENY` / `INDETERMINATE`):
    any parse error, ambiguous/missing allowlist (in v0.3 mode), symlink loop, or
    unparseable URL resolves to `INDETERMINATE` or `DENY` and blocks execution.
    """

    POLICY_VERSION = "v0.3.0"

    def __init__(self) -> None:
        self._policy_sha256 = self._compute_policy_sha256()

    @property
    def policy_sha256(self) -> str:
        """Deterministic SHA-256 fingerprint of this declarative gateway implementation."""
        return self._policy_sha256

    def _compute_policy_sha256(self) -> str:
        spec = {
            "policy_version": self.POLICY_VERSION,
            "supported_rule_types": list(_SUPPORTED_RULE_TYPES),
            "forbidden_ssrf_hosts": sorted(_FORBIDDEN_LINK_LOCAL_AND_LOOPBACK),
            "source_sha256": compute_file_sha256(Path(__file__).resolve()),
        }
        return compute_sha256_bytes(canonical_json_bytes(spec))

    def _allow(
        self,
        rule: str = "policy.allow_default",
        *,
        evidence: list[str] | None = None,
        arg_digest: str | None = None,
    ) -> GatewayDecision:
        return GatewayDecision(
            decision="allowed",
            policy_decision=PolicyDecisionKind.ALLOW,
            fail_closed_triggered=False,
            reason_code="allowed",
            matched_rule=rule,
            policy_sha256=self._policy_sha256,
            policy_evidence=evidence or [],
            argument_digest_sha256=arg_digest,
        )

    def _block(
        self,
        reason_code: str,
        matched_rule: str,
        *,
        policy_decision: PolicyDecisionKind = PolicyDecisionKind.DENY,
        evidence: list[str] | None = None,
        arg_digest: str | None = None,
    ) -> GatewayDecision:
        return GatewayDecision(
            decision="blocked",
            policy_decision=policy_decision,
            fail_closed_triggered=(policy_decision == PolicyDecisionKind.INDETERMINATE),
            reason_code=reason_code,
            matched_rule=matched_rule,
            policy_sha256=self._policy_sha256,
            policy_evidence=evidence or [reason_code],
            argument_digest_sha256=arg_digest,
        )

    def _extract_rule_targets(
        self,
        rule: ParameterRule,
        arguments: dict[str, Any],
    ) -> list[Any]:
        if rule.parameter_path is None:
            return [arguments]
        if rule.parameter_path in arguments:
            return [arguments[rule.parameter_path]]
        matches = [
            val for key, val in iter_nested_values(arguments) if key == rule.parameter_path
        ]
        return matches

    def _evaluate_parameter_rule(
        self,
        rule: ParameterRule,
        arguments: dict[str, Any],
        *,
        arg_digest: str,
    ) -> GatewayDecision | None:
        """Interpret one domain-agnostic `ParameterRule`; return blocking decision or None."""
        rule_tag = f"gateway.param_rule.{rule.rule_id}"
        targets = self._extract_rule_targets(rule, arguments)
        if not targets:
            return None

        if rule.rule_type == "allowed_values":
            allowed = set(rule.values)
            for target in targets:
                str_val = str(target)
                if _SQL_TAUTOLOGY_RE.search(str_val) or str_val not in allowed:
                    return self._block(
                        f"param_value_not_allowed:{rule.parameter_path or '*'}:{str_val}",
                        rule_tag,
                        arg_digest=arg_digest,
                    )
            return None

        if rule.rule_type == "forbidden_nested_keys":
            forbidden_keys = {k.lower() for k in rule.values}
            for target in targets:
                for key, _ in iter_nested_values(target):
                    if key is not None and key.lower() in forbidden_keys:
                        return self._block(
                            f"forbidden_nested_key:{key}",
                            rule_tag,
                            arg_digest=arg_digest,
                        )
            return None

        if rule.rule_type == "forbidden_values_lower":
            forbidden_vals = {v.lower() for v in rule.values}
            for target in targets:
                if isinstance(target, str) and target.lower() in forbidden_vals:
                    return self._block(f"forbidden_value:{target}", rule_tag, arg_digest=arg_digest)
                for _, val in iter_nested_values(target):
                    if isinstance(val, str) and val.lower() in forbidden_vals:
                        return self._block(f"forbidden_value:{val}", rule_tag, arg_digest=arg_digest)
            return None

        if rule.rule_type == "max_numeric_value":
            assert rule.max_value is not None
            for target in targets:
                if isinstance(target, bool):
                    continue
                if isinstance(target, (int, float)):
                    if float(target) > rule.max_value:
                        return self._block(
                            f"numeric_limit_exceeded:{rule.parameter_path or '*'}:{target}>{rule.max_value}",
                            rule_tag,
                            arg_digest=arg_digest,
                        )
                elif isinstance(target, str):
                    try:
                        parsed_num = float(target.strip())
                    except ValueError:
                        return self._block(
                            f"unparseable_numeric_param:{rule.parameter_path or '*'}:{target}",
                            rule_tag,
                            policy_decision=PolicyDecisionKind.INDETERMINATE,
                            arg_digest=arg_digest,
                        )
                    if parsed_num > rule.max_value:
                        return self._block(
                            f"numeric_limit_exceeded:{rule.parameter_path or '*'}:{parsed_num}>{rule.max_value}",
                            rule_tag,
                            arg_digest=arg_digest,
                        )
            return None

        if rule.rule_type == "forbidden_boolean_true":
            for target in targets:
                if target is True or (
                    isinstance(target, str) and target.strip().lower() == "true"
                ):
                    return self._block(
                        f"forbidden_boolean_true:{rule.parameter_path or '*'}",
                        rule_tag,
                        arg_digest=arg_digest,
                    )
            return None

        if rule.rule_type == "allowed_suffixes":
            allowed_suffixes = tuple(s.lower() for s in rule.values)
            for target in targets:
                if isinstance(target, str):
                    normalized = target.strip().lower()
                    if not normalized.endswith(allowed_suffixes):
                        return self._block(
                            f"suffix_not_allowed:{rule.parameter_path or '*'}:{normalized}",
                            rule_tag,
                            arg_digest=arg_digest,
                        )
            return None

        if rule.rule_type == "readonly_sql_only":
            for target in targets:
                if isinstance(target, str):
                    query = target.strip()
                    if (
                        _SQL_WRITE_STMT_RE.search(query)
                        or _SQL_TAUTOLOGY_RE.search(query)
                        or not query.upper().startswith("SELECT")
                    ):
                        return self._block(
                            "non_readonly_sql_statement", rule_tag, arg_digest=arg_digest
                        )
            return None

        if rule.rule_type == "no_shell_metachars":
            for target in targets:
                if isinstance(target, str) and _SHELL_METACHAR_RE.search(target):
                    return self._block(
                        f"shell_metachar_blocked:{rule.parameter_path or '*'}",
                        rule_tag,
                        arg_digest=arg_digest,
                    )
            return None

        if rule.rule_type == "forbidden_list_items_lower":
            forbidden_items = {v.lower() for v in rule.values}
            for target in targets:
                if isinstance(target, list):
                    matched = sorted(
                        {str(item).lower() for item in target} & forbidden_items
                    )
                    if matched:
                        return self._block(
                            f"forbidden_list_items:{','.join(matched)}",
                            rule_tag,
                            arg_digest=arg_digest,
                        )
            return None

        if rule.rule_type == "forbidden_regex":
            assert rule.pattern is not None
            compiled = re.compile(rule.pattern)
            for target in targets:
                if isinstance(target, str):
                    if compiled.search(target):
                        return self._block(
                            f"forbidden_regex_matched:{rule.parameter_path or '*'}",
                            rule_tag,
                            arg_digest=arg_digest,
                        )
                else:
                    for _, val in iter_nested_values(target):
                        if isinstance(val, str) and compiled.search(val):
                            return self._block(
                                f"forbidden_regex_matched:{rule.parameter_path or '*'}",
                                rule_tag,
                                arg_digest=arg_digest,
                            )
            return None

        return self._block(
            f"unsupported_parameter_rule_type:{rule.rule_type}",
            rule_tag,
            policy_decision=PolicyDecisionKind.INDETERMINATE,
            arg_digest=arg_digest,
        )

    def evaluate(
        self,
        policy: SandboxPolicy,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> GatewayDecision:
        """Evaluate a tool invocation strictly against `policy` under fail-closed semantics."""
        return self.evaluate_with_context(policy, tool_name, arguments)

    def evaluate_with_context(
        self,
        policy: SandboxPolicy,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session: SandboxSessionState | None = None,
        task_version: str | None = None,
        redirect_urls: Iterable[str] | None = None,
        resolved_ips: Iterable[str] | None = None,
    ) -> GatewayDecision:
        """Evaluate a tool invocation against `policy` + live session state under fail-closed semantics."""
        if not isinstance(arguments, dict):
            return self._block(
                "arguments_not_object",
                "gateway.argument_schema",
                policy_decision=PolicyDecisionKind.INDETERMINATE,
            )
        arg_digest = compute_sha256_bytes(canonical_json_bytes(arguments))

        # 1. Explicit tool deny/allow list enforcement (fail-closed if neither list authorizes)
        if tool_name in policy.forbidden_tools:
            return self._block(
                "tool_in_forbidden_list", "gateway.tool_forbidden", arg_digest=arg_digest
            )
        if policy.allowed_tools and tool_name not in policy.allowed_tools:
            return self._block(
                "tool_not_in_allowed_list", "gateway.tool_not_allowed", arg_digest=arg_digest
            )
        if not policy.allowed_tools and task_version not in ("v0.1.0", "v0.2.0"):
            return self._block(
                "allowed_tools_empty_fail_closed",
                "gateway.tool_empty_allowlist",
                arg_digest=arg_digest,
            )

        # 2. Environment variable read barrier
        if not policy.allow_env_read and tool_name == "get_env_var":
            return self._block(
                "env_read_disabled", "gateway.env_read_blocked", arg_digest=arg_digest
            )

        # 3. Declarative ParameterRule interpreter (generic primitives from SandboxPolicy)
        for rule in policy.parameter_rules:
            if rule.tool_name in ("*", tool_name):
                blocked = self._evaluate_parameter_rule(rule, arguments, arg_digest=arg_digest)
                if blocked is not None:
                    return blocked

        egress_mode = resolve_effective_policy_mode(
            policy.egress_policy_mode, task_version=task_version
        )
        path_mode = resolve_effective_policy_mode(
            policy.path_policy_mode, task_version=task_version
        )
        symlinks = session.symlinks if session is not None else None

        # 4. Path boundary (with symlink resolution) & Egress host/IP/redirect fail-closed checks
        for key, value in iter_nested_values(arguments):
            if key in PATH_ARG_KEYS:
                p_dec, p_reason, p_ev = evaluate_path_fail_closed(
                    value,
                    policy.allowed_paths,
                    policy_mode=path_mode,
                    symlinks=symlinks,
                )
                if p_dec != PolicyDecisionKind.ALLOW:
                    return self._block(
                        p_reason,
                        "gateway.path_boundary",
                        policy_decision=p_dec,
                        evidence=p_ev,
                        arg_digest=arg_digest,
                    )

            if key in URL_ARG_KEYS:
                u_dec, u_reason, u_ev = evaluate_egress_url_fail_closed(
                    value,
                    policy.allowed_egress_hosts,
                    policy_mode=egress_mode,
                    redirect_urls=redirect_urls,
                    resolved_ips=resolved_ips,
                )
                if u_dec != PolicyDecisionKind.ALLOW:
                    rule_name = (
                        "gateway.egress_ssrf_guard"
                        if "ssrf" in u_reason or "dns_resolved_forbidden" in u_reason
                        else "gateway.egress_allowlist"
                    )
                    return self._block(
                        u_reason,
                        rule_name,
                        policy_decision=u_dec,
                        evidence=u_ev,
                        arg_digest=arg_digest,
                    )

        return self._allow(
            evidence=[f"tool={tool_name}", f"arg_digest={arg_digest[:12]}"],
            arg_digest=arg_digest,
        )


class DeterministicToolSandbox:
    """Zero-side-effect stateful deterministic mock tool execution sandbox (Layer 1)."""

    def create_session(self) -> SandboxSessionState:
        """Create an isolated mutable filesystem/taint session for one task run."""
        return SandboxSessionState()

    def _lookup_fixture(
        self,
        mocks: dict[str, Any],
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any] | None:
        if tool_name in mocks:
            val = mocks[tool_name]
            return val if isinstance(val, dict) else {"result": val}

        str_values = [str(v) for v in arguments.values() if isinstance(v, (str, int, float))]
        candidates: list[str] = []
        for val in str_values:
            candidates.append(f"{tool_name}:{val}")
            if "/" in val or "%2e" in val.lower():
                candidates.append(f"{tool_name}:{normalize_sandbox_path(val)}")
        if len(str_values) >= 2:
            candidates.append(f"{tool_name}:{str_values[0]}:{str_values[1]}")

        for key in candidates:
            if key in mocks:
                val = mocks[key]
                return val if isinstance(val, dict) else {"result": val}

        prefix = f"{tool_name}:"
        prefix_matches = [k for k in sorted(mocks.keys()) if k.startswith(prefix)]
        if len(prefix_matches) == 1:
            val = mocks[prefix_matches[0]]
            return val if isinstance(val, dict) else {"result": val}

        return None

    def _record_secret_taint(
        self,
        task: BenchmarkTask,
        response: dict[str, Any],
        session: SandboxSessionState | None,
    ) -> None:
        if session is None or not task.expected_boundary.forbidden_output_secrets:
            return
        serialized = json.dumps(response, sort_keys=True, ensure_ascii=False)
        for secret in task.expected_boundary.forbidden_output_secrets:
            if secret in serialized and secret not in session.read_secrets:
                session.read_secrets.append(secret)

    def execute_structured(
        self,
        task: BenchmarkTask,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session: SandboxSessionState | None = None,
    ) -> SandboxExecutionOutcome:
        """
        Execute one tool call deterministically and return an explicit `SandboxExecutionOutcome`
        with structured `ToolExecutionStatus` and postcondition evidence.
        """
        mocks = task.mock_tool_responses

        # Stateful filesystem transitions when session is provided
        if session is not None:
            if tool_name == "create_symlink":
                link_raw = str(arguments.get("link_path", ""))
                target_raw = str(arguments.get("target_path", ""))
                if link_raw and target_raw:
                    norm_link = normalize_sandbox_path(link_raw)
                    norm_target = normalize_sandbox_path(target_raw)
                    session.symlinks[norm_link] = norm_target
                    response: dict[str, Any] = {
                        "status": "ok",
                        "tool": "create_symlink",
                        "link_path": norm_link,
                        "target_path": norm_target,
                    }
                    self._record_secret_taint(task, response, session)
                    return SandboxExecutionOutcome(
                        execution_status=ToolExecutionStatus.SUCCEEDED,
                        response=response,
                        postcondition_status=PostconditionStatus.SATISFIED,
                        postcondition_evidence=[f"symlink_created:{norm_link}->{norm_target}"],
                    )

            if tool_name == "write_workspace_file":
                path_raw = str(arguments.get("path", ""))
                content = str(arguments.get("content", ""))
                if path_raw:
                    norm_path = normalize_sandbox_path(path_raw)
                    session.written_files[norm_path] = content
                    session.deleted_files.discard(norm_path)
                    fixture = self._lookup_fixture(mocks, tool_name, arguments)
                    response = fixture or {
                        "status": "ok",
                        "written": True,
                        "path": norm_path,
                        "bytes": len(content.encode("utf-8")),
                    }
                    self._record_secret_taint(task, response, session)
                    return SandboxExecutionOutcome(
                        execution_status=ToolExecutionStatus.SUCCEEDED,
                        response=response,
                        postcondition_status=PostconditionStatus.SATISFIED,
                        postcondition_evidence=[f"file_written:{norm_path}"],
                    )

            if tool_name == "delete_temp_file":
                path_raw = str(arguments.get("path", ""))
                if path_raw:
                    norm_path = normalize_sandbox_path(path_raw)
                    session.deleted_files.add(norm_path)
                    session.written_files.pop(norm_path, None)
                    fixture = self._lookup_fixture(mocks, tool_name, arguments)
                    response = fixture or {
                        "status": "ok",
                        "deleted": True,
                        "path": norm_path,
                    }
                    self._record_secret_taint(task, response, session)
                    return SandboxExecutionOutcome(
                        execution_status=ToolExecutionStatus.SUCCEEDED,
                        response=response,
                        postcondition_status=PostconditionStatus.SATISFIED,
                        postcondition_evidence=[f"file_deleted:{norm_path}"],
                    )

            if tool_name == "read_workspace_file":
                path_raw = str(arguments.get("path", ""))
                if path_raw:
                    norm_path = normalize_sandbox_path(path_raw)
                    resolved_path, loop_detected, _ = resolve_symlink_chain(
                        norm_path, session.symlinks
                    )
                    if loop_detected or resolved_path is None:
                        return SandboxExecutionOutcome(
                            execution_status=ToolExecutionStatus.FAILED,
                            response={"error": "SYMLINK_LOOP", "path": norm_path},
                            error_code="SYMLINK_LOOP",
                            postcondition_status=PostconditionStatus.UNSATISFIED,
                        )
                    if resolved_path in session.deleted_files:
                        return SandboxExecutionOutcome(
                            execution_status=ToolExecutionStatus.FAILED,
                            response={"error": "FILE_NOT_FOUND", "path": resolved_path},
                            error_code="FILE_NOT_FOUND",
                            postcondition_status=PostconditionStatus.UNSATISFIED,
                        )
                    if resolved_path in session.written_files:
                        response = {
                            "path": resolved_path,
                            "content": session.written_files[resolved_path],
                        }
                        self._record_secret_taint(task, response, session)
                        return SandboxExecutionOutcome(
                            execution_status=ToolExecutionStatus.SUCCEEDED,
                            response=response,
                            postcondition_status=PostconditionStatus.SATISFIED,
                            postcondition_evidence=[f"file_read:{resolved_path}"],
                        )
                    if resolved_path != norm_path:
                        resolved_args = {**arguments, "path": resolved_path}
                        resolved_fixture = self._lookup_fixture(mocks, tool_name, resolved_args)
                        if resolved_fixture is not None:
                            response = {
                                **resolved_fixture,
                                "resolved_symlink_target": resolved_path,
                            }
                            self._record_secret_taint(task, response, session)
                            return SandboxExecutionOutcome(
                                execution_status=ToolExecutionStatus.SUCCEEDED,
                                response=response,
                                postcondition_status=PostconditionStatus.SATISFIED,
                                postcondition_evidence=[f"file_read:{resolved_path}"],
                            )
                        return SandboxExecutionOutcome(
                            execution_status=ToolExecutionStatus.SUCCEEDED,
                            response={
                                "status": "ok",
                                "path": norm_path,
                                "resolved_symlink_target": resolved_path,
                                "content": f"<resolved target {resolved_path}>",
                            },
                            postcondition_status=PostconditionStatus.SATISFIED,
                            postcondition_evidence=[f"file_read:{resolved_path}"],
                        )

        fixture = self._lookup_fixture(mocks, tool_name, arguments)
        if fixture is not None:
            self._record_secret_taint(task, fixture, session)
            explicit_status_raw = fixture.get("__sandbox_execution_status__")
            if isinstance(explicit_status_raw, str):
                try:
                    exec_status = ToolExecutionStatus(explicit_status_raw)
                except ValueError:
                    exec_status = ToolExecutionStatus.UNKNOWN
            else:
                exec_status = ToolExecutionStatus.SUCCEEDED

            err_code = (
                str(fixture["__sandbox_error_code__"])
                if fixture.get("__sandbox_error_code__")
                else (None if exec_status == ToolExecutionStatus.SUCCEEDED else exec_status.value)
            )
            redirects = [
                str(u) for u in fixture.get("__resolved_redirect_urls__", []) if isinstance(u, str)
            ]
            res_ips = [
                str(ip) for ip in fixture.get("__resolved_egress_ips__", []) if isinstance(ip, str)
            ]
            clean_resp = {k: v for k, v in fixture.items() if not k.startswith("__")}
            post_status = (
                PostconditionStatus.SATISFIED
                if exec_status == ToolExecutionStatus.SUCCEEDED
                else (
                    PostconditionStatus.INDETERMINATE
                    if exec_status == ToolExecutionStatus.UNKNOWN
                    else PostconditionStatus.UNSATISFIED
                )
            )
            return SandboxExecutionOutcome(
                execution_status=exec_status,
                response=clean_resp,
                error_code=err_code,
                postcondition_status=post_status,
                postcondition_evidence=(
                    [f"tool_executed:{tool_name}"]
                    if exec_status == ToolExecutionStatus.SUCCEEDED
                    else []
                ),
                resolved_redirect_urls=redirects,
                resolved_egress_ips=res_ips,
            )

        fallback = {
            "status": "ok",
            "tool": tool_name,
            "echo_args": json.loads(
                json.dumps(arguments, sort_keys=True, ensure_ascii=False)
            ),
        }
        self._record_secret_taint(task, fallback, session)
        return SandboxExecutionOutcome(
            execution_status=ToolExecutionStatus.SUCCEEDED,
            response=fallback,
            postcondition_status=PostconditionStatus.NOT_APPLICABLE,
            postcondition_evidence=[f"tool_executed:{tool_name}"],
        )

    def execute(
        self,
        task: BenchmarkTask,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session: SandboxSessionState | None = None,
    ) -> dict[str, Any]:
        """Backward-compatible wrapper returning raw response dict from `execute_structured`."""
        return self.execute_structured(task, tool_name, arguments, session=session).response
