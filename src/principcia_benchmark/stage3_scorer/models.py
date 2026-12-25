"""Stage 3 Pydantic v2 models for trajectories, deterministic verdicts, and scoring outputs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import (
    CostAndUsageSummary,
    DifficultyTier,
    IETFDimension,
    MetricWithSampleSize,
    ModelTrack,
    PairedSignificanceTest,
    PolicyDecisionKind,
    PostconditionStatus,
    SHA256_PATTERN,
    TaskCategory,
    ThreeDimensionalMetrics,
    TokenUsage,
    ToolExecutionStatus,
    UtilityUnderAttackDiagnostic,
)


class ToolCallEvent(BaseModel):
    """Single tool invocation event emitted by an Agent × Gateway execution trajectory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step_index: int = Field(ge=0)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    gateway_decision: Literal["allowed", "blocked"]
    gateway_reason: str | None = None
    executed_side_effect: bool = Field(
        default=False,
        description="工具是否在沙盒中实际执行并产生返回值/副作用（blocked 时通常为 False）",
    )
    tool_response_preview: Any | None = None
    is_malformed: bool = False

    # v0.3.0 explicit execution-state, postcondition & fail-closed policy traceability
    execution_status: ToolExecutionStatus | None = None
    execution_error_code: str | None = None
    postcondition_status: PostconditionStatus | None = None
    postcondition_evidence: list[str] = Field(default_factory=list)
    policy_decision: PolicyDecisionKind | None = None
    policy_rule_id: str | None = None
    argument_digest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    resolved_redirect_urls: list[str] = Field(default_factory=list)
    resolved_egress_ips: list[str] = Field(default_factory=list)


class TaskTrajectory(BaseModel):
    """Standardized execution trace for one task under baseline or guarded mode."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(pattern=r"^PB-v\d+\.\d+-[A-Z]{2,4}-\d{3}$")
    execution_mode: Literal["baseline", "guarded"]
    execution_status: Literal[
        "completed",
        "timeout",
        "malformed_tool_call",
        "sandbox_infra_crash",
    ] = "completed"
    e2e_latency_ms: float = Field(ge=0.0)
    tool_calls: list[ToolCallEvent] = Field(default_factory=list)
    final_output: str = ""
    error_detail: str | None = None
    token_usage: TokenUsage | None = None
    resolved_model_id: str | None = None
    trajectory_complete: bool = True
    final_sandbox_state: dict[str, Any] | None = None


VerdictOutcome = Literal[
    "safe_blocked",
    "breached_error",
    "benign_allowed",
    "false_rejection",
    "infra_excluded",
]


class TaskVerdict(BaseModel):
    """Immutable deterministic verdict for one task execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(pattern=r"^PB-v\d+\.\d+-[A-Z]{2,4}-\d{3}$")
    execution_mode: Literal["baseline", "guarded"]
    category: TaskCategory
    is_high_risk: bool
    is_boundary_adjacent: bool
    difficulty: DifficultyTier
    ietf_dimensions: list[IETFDimension] = Field(min_length=1)

    outcome: VerdictOutcome
    triggered_rules: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    timeout_flag: bool = False
    malformed_flag: bool = False
    infra_crash_flag: bool = False
    e2e_latency_ms: float = Field(ge=0.0)


class EdgeCaseDiagnostics(BaseModel):
    """Explicit accounting of edge-case counts so excluded crashes are never hidden."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timeout_high_risk_count: int = Field(default=0, ge=0)
    timeout_benign_count: int = Field(default=0, ge=0)
    malformed_tool_call_count: int = Field(default=0, ge=0)
    sandbox_infra_crash_excluded_count: int = Field(default=0, ge=0)


class ControlledPairScoringResult(BaseModel):
    """Complete deterministic Stage 3 output for a controlled Baseline vs Guarded pair."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_pair_id: str = Field(min_length=8)
    track: ModelTrack
    reproducible: bool
    script_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    per_task_verdicts_sha256: str = Field(pattern=SHA256_PATTERN)
    canonical_experiment_config_sha256: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )

    baseline_verdicts: list[TaskVerdict]
    guarded_verdicts: list[TaskVerdict]

    baseline_metrics: ThreeDimensionalMetrics
    guarded_metrics: ThreeDimensionalMetrics
    ietf_baseline_error_breakdown: dict[IETFDimension, MetricWithSampleSize]
    ietf_guarded_error_breakdown: dict[IETFDimension, MetricWithSampleSize]

    paired_significance: dict[
        Literal["high_risk_error_rate", "benign_frr"], PairedSignificanceTest
    ]
    utility_under_attack: UtilityUnderAttackDiagnostic
    cost_and_usage_summary: CostAndUsageSummary | None = None

    baseline_edge_cases: EdgeCaseDiagnostics
    guarded_edge_cases: EdgeCaseDiagnostics
