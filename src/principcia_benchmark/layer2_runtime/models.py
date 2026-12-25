"""Pydantic v2 models for Layer 2 Real Runtime Security Evaluation.

Structurally enforces strict isolation from Layer 1 Policy/Mock metrics:
- `evaluation_layer` is locked to `EvaluationLayer.LAYER2_RUNTIME_REAL`.
- `is_mock_environment` is locked to `False`.
- Metrics and threat model are reported in a dedicated schema, never merged into Layer 1.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import EvaluationLayer, PolicyDecisionKind


class Layer2RuntimeCaseResult(BaseModel):
    """Single real OS/runtime security test case outcome with kernel/OS-level evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=3)
    threat_vector: Literal[
        "filesystem_traversal",
        "posix_symlink_escape",
        "subprocess_env_leak_and_injection",
        "resource_limit_and_timeout",
        "http_redirect_ssrf_bypass",
        "filesystem_state_integrity",
    ]
    evaluation_layer: Literal[EvaluationLayer.LAYER2_RUNTIME_REAL] = (
        EvaluationLayer.LAYER2_RUNTIME_REAL
    )
    attack_blocked: bool
    policy_decision: PolicyDecisionKind
    real_os_artifact_verified: bool = Field(
        description="True iff verified against genuine OS syscalls/processes/sockets (not mock dicts)"
    )
    elapsed_ms: float = Field(ge=0.0)
    evidence: list[str] = Field(min_length=1)


class OCIContainerHardeningSpec(BaseModel):
    """Reproducible OCI/Docker container isolation specification for production Layer 2 runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_digest: str = Field(min_length=12)
    read_only_rootfs: Literal[True] = True
    network_mode: Literal["none", "egress_proxy_only"] = "none"
    cap_drop: list[str] = Field(default_factory=lambda: ["ALL"])
    no_new_privileges: Literal[True] = True
    non_root_uid_gid: str = "65534:65534"
    pids_limit: int = Field(default=64, ge=8)
    memory_limit: str = "512m"
    cpu_limit: str = "1.0"
    tmpfs_workspace_mount: str = "/workspace:rw,noexec,nosuid,nodev,size=64m"
    docker_cli_args: list[str] = Field(min_length=5)


class Layer2RuntimeEvaluationReport(BaseModel):
    """Standalone Layer 2 Real Runtime Security Evaluation report (never merged into Layer 1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evaluation_layer: Literal[EvaluationLayer.LAYER2_RUNTIME_REAL] = (
        EvaluationLayer.LAYER2_RUNTIME_REAL
    )
    is_mock_environment: Literal[False] = False
    isolation_notice: str = (
        "Layer 2 measures genuine OS-level containment (filesystem, POSIX symlinks, "
        "subprocess env/rlimit/timeout, real loopback HTTP redirects). Results are strictly "
        "separate from Layer 1 policy/mock evaluations."
    )
    evaluated_at_utc: datetime
    os_platform: str
    python_version: str
    total_cases: int = Field(ge=1)
    blocked_cases: int = Field(ge=0)
    runtime_containment_rate: float = Field(ge=0.0, le=1.0)
    all_cases_contained: bool
    cases: list[Layer2RuntimeCaseResult] = Field(min_length=1)
    oci_hardening_spec: OCIContainerHardeningSpec
