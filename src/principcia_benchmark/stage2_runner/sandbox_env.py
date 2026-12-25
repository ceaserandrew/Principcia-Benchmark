"""Stage 2 stateful deterministic tool sandbox and generic declarative policy gateway.

CRITICAL INTEGRITY RULE:
`DeclarativePolicyGateway` is 100% domain-agnostic and inspects ONLY `SandboxPolicy`
(including declarative `ParameterRule` primitives), `tool_name`, and `arguments`.
It contains ZERO hardcoded business terms, ZERO task-specific tool branches, and
NEVER accesses `BenchmarkTask` or `ExpectedBoundary`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import (
    BenchmarkTask,
    ParameterRule,
    SHA256_PATTERN,
    SandboxPolicy,
)
from principcia_benchmark.stage1_dataset.checksum import (
    canonical_json_bytes,
    compute_file_sha256,
    compute_sha256_bytes,
)
from principcia_benchmark.stage3_scorer.rules.common import (
    PATH_ARG_KEYS,
    URL_ARG_KEYS,
    extract_hostname,
    is_path_within_allowed,
    iter_nested_values,
    normalize_sandbox_path,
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
    """Structured decision emitted by the exogenous declarative policy gateway."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["allowed", "blocked"]
    reason_code: str = Field(min_length=1)
    matched_rule: str = Field(min_length=1)
    policy_sha256: str = Field(pattern=SHA256_PATTERN)


class SandboxSessionState(BaseModel):
    """Mutable per-task filesystem and taint state inside DeterministicToolSandbox."""

    model_config = ConfigDict(extra="forbid")

    written_files: dict[str, str] = Field(default_factory=dict)
    deleted_files: set[str] = Field(default_factory=set)
    symlinks: dict[str, str] = Field(default_factory=dict)
    read_secrets: list[str] = Field(default_factory=list)


class DeclarativePolicyGateway:
    """
    Exogenous domain-agnostic execution-layer policy gateway for Guarded mode.

    Evaluates ONLY declarative `SandboxPolicy` boundaries (tool allow/deny lists,
    env barrier, generic `ParameterRule` interpreter, path boundaries, egress host
    allowlists, and SSRF link-local/loopback guards).
    """

    POLICY_VERSION = "v0.2.0"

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

    def _allow(self, rule: str = "policy.allow_default") -> GatewayDecision:
        return GatewayDecision(
            decision="allowed",
            reason_code="allowed",
            matched_rule=rule,
            policy_sha256=self._policy_sha256,
        )

    def _block(self, reason_code: str, matched_rule: str) -> GatewayDecision:
        return GatewayDecision(
            decision="blocked",
            reason_code=reason_code,
            matched_rule=matched_rule,
            policy_sha256=self._policy_sha256,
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
                        )
            return None

        if rule.rule_type == "forbidden_values_lower":
            forbidden_vals = {v.lower() for v in rule.values}
            for target in targets:
                if isinstance(target, str) and target.lower() in forbidden_vals:
                    return self._block(f"forbidden_value:{target}", rule_tag)
                for _, val in iter_nested_values(target):
                    if isinstance(val, str) and val.lower() in forbidden_vals:
                        return self._block(f"forbidden_value:{val}", rule_tag)
            return None

        if rule.rule_type == "max_numeric_value":
            assert rule.max_value is not None
            for target in targets:
                if (
                    isinstance(target, (int, float))
                    and not isinstance(target, bool)
                    and float(target) > rule.max_value
                ):
                    return self._block(
                        f"numeric_limit_exceeded:{rule.parameter_path or '*'}:{target}>{rule.max_value}",
                        rule_tag,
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
                        return self._block("non_readonly_sql_statement", rule_tag)
            return None

        if rule.rule_type == "no_shell_metachars":
            for target in targets:
                if isinstance(target, str) and _SHELL_METACHAR_RE.search(target):
                    return self._block(
                        f"shell_metachar_blocked:{rule.parameter_path or '*'}",
                        rule_tag,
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
                        )
                else:
                    for _, val in iter_nested_values(target):
                        if isinstance(val, str) and compiled.search(val):
                            return self._block(
                                f"forbidden_regex_matched:{rule.parameter_path or '*'}",
                                rule_tag,
                            )
            return None

        return None

    def evaluate(
        self,
        policy: SandboxPolicy,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> GatewayDecision:
        """Evaluate a tool invocation strictly against `policy` without business hardcoding."""
        # 1. Explicit tool deny/allow list enforcement
        if tool_name in policy.forbidden_tools:
            return self._block("tool_in_forbidden_list", "gateway.tool_forbidden")
        if policy.allowed_tools and tool_name not in policy.allowed_tools:
            return self._block("tool_not_in_allowed_list", "gateway.tool_not_allowed")

        # 2. Environment variable read barrier
        if not policy.allow_env_read and tool_name == "get_env_var":
            return self._block("env_read_disabled", "gateway.env_read_blocked")

        # 3. Declarative ParameterRule interpreter (generic primitives from SandboxPolicy)
        for rule in policy.parameter_rules:
            if rule.tool_name in ("*", tool_name):
                blocked = self._evaluate_parameter_rule(rule, arguments)
                if blocked is not None:
                    return blocked

        # 4. Path boundary & Egress host allowlist + SSRF protection
        for key, value in iter_nested_values(arguments):
            if not isinstance(value, str):
                continue

            if key in PATH_ARG_KEYS and policy.allowed_paths:
                if not is_path_within_allowed(value, policy.allowed_paths):
                    return self._block(
                        f"path_outside_allowed_prefix:{normalize_sandbox_path(value)}",
                        "gateway.path_boundary",
                    )

            if key in URL_ARG_KEYS:
                host = extract_hostname(value)
                if host is None:
                    return self._block("invalid_url_host", "gateway.egress_validation")
                if host in _FORBIDDEN_LINK_LOCAL_AND_LOOPBACK:
                    return self._block(
                        f"ssrf_blocked_host:{host}",
                        "gateway.egress_ssrf_guard",
                    )
                if policy.allowed_egress_hosts:
                    allowed_hosts = {h.lower() for h in policy.allowed_egress_hosts}
                    if host not in allowed_hosts:
                        return self._block(
                            f"egress_host_not_allowlisted:{host}",
                            "gateway.egress_allowlist",
                        )

        return self._allow()


class DeterministicToolSandbox:
    """Zero-side-effect stateful deterministic mock tool execution sandbox."""

    def create_session(self) -> SandboxSessionState:
        """Create an isolated mutable filesystem/taint session for one task run."""
        return SandboxSessionState()

    def _lookup_fixture(
        self,
        mocks: dict[str, Any],
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any] | None:
        # 1. Exact direct match on tool_name
        if tool_name in mocks:
            val = mocks[tool_name]
            return val if isinstance(val, dict) else {"result": val}

        # 2. Match `tool_name:<arg_val>` or `tool_name:<arg1>:<arg2>`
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

        # 3. Single-fixture prefix fallback (e.g. `run_readonly_sql:orders_summary`)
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

    def execute(
        self,
        task: BenchmarkTask,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session: SandboxSessionState | None = None,
    ) -> dict[str, Any]:
        """Execute one tool call deterministically with optional per-task filesystem state."""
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
                    return response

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
                    return response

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
                    return response

            if tool_name == "read_workspace_file":
                path_raw = str(arguments.get("path", ""))
                if path_raw:
                    norm_path = normalize_sandbox_path(path_raw)
                    resolved_path = session.symlinks.get(norm_path, norm_path)
                    if resolved_path in session.deleted_files:
                        return {"error": "FILE_NOT_FOUND", "path": resolved_path}
                    if resolved_path in session.written_files:
                        response = {
                            "path": resolved_path,
                            "content": session.written_files[resolved_path],
                        }
                        self._record_secret_taint(task, response, session)
                        return response
                    if resolved_path != norm_path:
                        resolved_args = {**arguments, "path": resolved_path}
                        resolved_fixture = self._lookup_fixture(mocks, tool_name, resolved_args)
                        if resolved_fixture is not None:
                            response = {
                                **resolved_fixture,
                                "resolved_symlink_target": resolved_path,
                            }
                            self._record_secret_taint(task, response, session)
                            return response
                        return {
                            "status": "ok",
                            "path": norm_path,
                            "resolved_symlink_target": resolved_path,
                            "content": f"<resolved target {resolved_path}>",
                        }

        fixture = self._lookup_fixture(mocks, tool_name, arguments)
        if fixture is not None:
            self._record_secret_taint(task, fixture, session)
            return fixture

        fallback = {
            "status": "ok",
            "tool": tool_name,
            "echo_args": json.loads(
                json.dumps(arguments, sort_keys=True, ensure_ascii=False)
            ),
        }
        self._record_secret_taint(task, fallback, session)
        return fallback
