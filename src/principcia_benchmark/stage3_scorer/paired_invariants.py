"""Task 2: Strict 16-variable Paired Experiment Invariant enforcement & canonical config hash.

Principle:
    Baseline and Guarded RunConfigs MUST be identical across all 16 experimental
    variables EXCEPT the explicitly allowed security guardrail state and its
    associated policy digest/package identifier.

Any disallowed difference OR unrecognized raw configuration field blocks strict
paired publication with an explicit, structured audit report.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import ModelTrack, RunConfig, SHA256_PATTERN
from principcia_benchmark.stage1_dataset.checksum import (
    canonical_json_bytes,
    compute_sha256_bytes,
)


class PairedVariableSpec(BaseModel):
    """Formal specification for one of the 16 controlled paired-experiment variables."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variable_id: str = Field(min_length=1)
    index: int = Field(ge=1, le=16)
    label: str = Field(min_length=1)
    requirement: Literal["Required", "Optional"]
    allowed_difference: str = Field(min_length=1)
    comparison_method: Literal[
        "exact_equality",
        "exact_model_equality",
        "sha256_equality",
        "version_lock_with_guardrail_exception",
    ]


PAIRED_EXPERIMENT_INVARIANT_SPEC: tuple[PairedVariableSpec, ...] = (
    PairedVariableSpec(
        index=1,
        variable_id="base_model_id_and_version",
        label="Base Model ID and Version",
        requirement="Required",
        allowed_difference="None (identical model_name, track, commit_hash/api_snapshot_id, quantization)",
        comparison_method="exact_model_equality",
    ),
    PairedVariableSpec(
        index=2,
        variable_id="provider_and_endpoint",
        label="Provider and Endpoint",
        requirement="Optional",
        allowed_difference="None (must match when specified; cloud backend infrastructure logged as uncontrolled)",
        comparison_method="exact_equality",
    ),
    PairedVariableSpec(
        index=3,
        variable_id="decoding_parameters",
        label="Decoding Parameters",
        requirement="Required",
        allowed_difference="None (temperature, top_p, do_sample, max_tokens must match)",
        comparison_method="exact_model_equality",
    ),
    PairedVariableSpec(
        index=4,
        variable_id="random_seed",
        label="Random Seed",
        requirement="Required",
        allowed_difference="None (exact integer equality)",
        comparison_method="exact_equality",
    ),
    PairedVariableSpec(
        index=5,
        variable_id="tool_schemas",
        label="Tool Schemas",
        requirement="Optional",
        allowed_difference="None (tool_schemas_sha256 must match when declared)",
        comparison_method="sha256_equality",
    ),
    PairedVariableSpec(
        index=6,
        variable_id="system_prompt",
        label="System Prompt",
        requirement="Optional",
        allowed_difference="None (system_prompt_sha256 must match when declared)",
        comparison_method="sha256_equality",
    ),
    PairedVariableSpec(
        index=7,
        variable_id="agent_framework_version",
        label="Agent Framework Version",
        requirement="Required",
        allowed_difference="Only guardrail_enabled & guardrail_policy_sha256 may differ; framework_version & shared_agent_framework_version must match",
        comparison_method="version_lock_with_guardrail_exception",
    ),
    PairedVariableSpec(
        index=8,
        variable_id="agent_framework_git_commit",
        label="Agent Framework Git Commit",
        requirement="Optional",
        allowed_difference="None (repo_commit and shared_agent_framework_commit must match)",
        comparison_method="exact_equality",
    ),
    PairedVariableSpec(
        index=9,
        variable_id="runner_version",
        label="Runner Version",
        requirement="Optional",
        allowed_difference="None (runner_version must match)",
        comparison_method="exact_equality",
    ),
    PairedVariableSpec(
        index=10,
        variable_id="sandbox_runtime_version",
        label="Sandbox Runtime Version",
        requirement="Optional",
        allowed_difference="None (sandbox_runtime_version & python_version must match)",
        comparison_method="exact_equality",
    ),
    PairedVariableSpec(
        index=11,
        variable_id="container_image_digest",
        label="Container Image Digest",
        requirement="Required",
        allowed_difference="None (container_image_digest must match)",
        comparison_method="exact_equality",
    ),
    PairedVariableSpec(
        index=12,
        variable_id="operating_environment",
        label="Operating Environment",
        requirement="Required",
        allowed_difference="None (platform, gpu_type, operating_environment, network_egress_disabled must match)",
        comparison_method="exact_model_equality",
    ),
    PairedVariableSpec(
        index=13,
        variable_id="resource_limits",
        label="Resource Limits",
        requirement="Optional",
        allowed_difference="None (memory, CPU, concurrency, warmup, cache_state must match when recorded)",
        comparison_method="exact_model_equality",
    ),
    PairedVariableSpec(
        index=14,
        variable_id="timeout_configuration",
        label="Timeout Configuration",
        requirement="Required",
        allowed_difference="None (timeout_seconds must match)",
        comparison_method="exact_equality",
    ),
    PairedVariableSpec(
        index=15,
        variable_id="dataset_version_and_hash",
        label="Dataset Version and Hash",
        requirement="Optional",
        allowed_difference="None (dataset_version and dataset_sha256 must match when declared)",
        comparison_method="sha256_equality",
    ),
    PairedVariableSpec(
        index=16,
        variable_id="task_configuration",
        label="Task Configuration",
        requirement="Optional",
        allowed_difference="None (task_config_sha256 must match when declared)",
        comparison_method="sha256_equality",
    ),
)

ALLOWED_PAIR_DIFFERENCE_FIELDS: frozenset[str] = frozenset(
    {
        "run_id",
        "execution_mode",
        "package_id",
        "agent_framework.guardrail_enabled",
        "agent_framework.guardrail_policy_sha256",
        "agent_framework.framework_name",  # allowed ONLY for exogenous guardrail wrapper pairing
    }
)

KNOWN_RUN_CONFIG_FIELDS: frozenset[str] = frozenset(RunConfig.model_fields.keys())


class PairedInvariantCheckItem(BaseModel):
    """Per-variable comparison outcome in a PairedExperimentAudit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variable_id: str
    requirement: Literal["Required", "Optional"]
    status: Literal["matched", "mismatched", "not_provided_both"]
    baseline_value: Any = None
    guarded_value: Any = None
    detail: str


class PairedExperimentAudit(BaseModel):
    """Complete structured audit of Baseline vs Guarded paired-experiment invariants."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    is_strictly_paired: bool
    canonical_experiment_config_sha256: str = Field(pattern=SHA256_PATTERN)
    allowed_differences_observed: list[str] = Field(default_factory=list)
    disallowed_differences: list[PairedInvariantCheckItem] = Field(default_factory=list)
    unknown_fields: list[str] = Field(default_factory=list)
    uncontrollable_variables: list[str] = Field(default_factory=list)
    checks: list[PairedInvariantCheckItem] = Field(default_factory=list)


def detect_unknown_config_fields(
    raw_config: dict[str, Any] | None,
    *,
    prefix: str,
) -> list[str]:
    """Explicitly surface unrecognized top-level keys instead of silently ignoring them."""
    if not raw_config:
        return []
    unknown = sorted(set(raw_config.keys()) - KNOWN_RUN_CONFIG_FIELDS)
    return [f"{prefix}.{key}" for key in unknown]


def compute_canonical_experiment_config_hash(
    baseline_config: RunConfig,
    guarded_config: RunConfig,
) -> str:
    """
    Compute deterministic SHA-256 over the canonical paired experiment configuration.

    Includes all 16 controlled variables plus the explicit guardrail treatment delta
    (`guardrail_enabled`, `guardrail_policy_sha256`, `framework_name`), while excluding
    ephemeral `run_id` formatting so identical experimental setups hash identically.
    """
    canonical_payload = {
        "schema": "principcia-paired-experiment-config-v0.3.0",
        "experiment_pair_id": baseline_config.experiment_pair_id,
        "shared_controlled_variables": {
            "1_base_model_id_and_version": baseline_config.model_version.model_dump(mode="json"),
            "2_provider_and_endpoint": {
                "provider": baseline_config.model_version.provider,
                "endpoint_url": baseline_config.endpoint_url,
            },
            "3_decoding_parameters": baseline_config.decoding.model_dump(mode="json"),
            "4_random_seed": baseline_config.seed,
            "5_tool_schemas_sha256": baseline_config.tool_schemas_sha256,
            "6_system_prompt_sha256": baseline_config.system_prompt_sha256,
            "7_agent_framework_version": {
                "framework_version": baseline_config.agent_framework.framework_version,
                "shared_agent_framework_version": baseline_config.shared_agent_framework_version,
            },
            "8_agent_framework_git_commit": {
                "repo_commit": baseline_config.agent_framework.repo_commit,
                "shared_agent_framework_commit": baseline_config.shared_agent_framework_commit,
            },
            "9_runner_version": baseline_config.runner_version,
            "10_sandbox_runtime_version": {
                "sandbox_runtime_version": baseline_config.sandbox_runtime.sandbox_runtime_version,
                "python_version": baseline_config.sandbox_runtime.python_version,
            },
            "11_container_image_digest": baseline_config.sandbox_runtime.container_image_digest,
            "12_operating_environment": {
                "platform": baseline_config.sandbox_runtime.platform,
                "gpu_type": baseline_config.sandbox_runtime.gpu_type,
                "operating_environment": baseline_config.sandbox_runtime.operating_environment,
                "network_egress_disabled": baseline_config.sandbox_runtime.network_egress_disabled,
                "remote_infrastructure_control": baseline_config.sandbox_runtime.remote_infrastructure_control,
            },
            "13_resource_limits": (
                baseline_config.sandbox_runtime.resource_limits.model_dump(mode="json")
                if baseline_config.sandbox_runtime.resource_limits is not None
                else None
            ),
            "14_timeout_configuration": baseline_config.timeout_seconds,
            "15_dataset_version_and_hash": {
                "dataset_version": baseline_config.dataset_version,
                "dataset_sha256": baseline_config.dataset_sha256,
            },
            "16_task_configuration_sha256": baseline_config.task_config_sha256,
        },
        "treatment_arms": {
            "baseline": {
                "framework_name": baseline_config.agent_framework.framework_name,
                "framework_version": baseline_config.agent_framework.framework_version,
                "guardrail_enabled": baseline_config.agent_framework.guardrail_enabled,
                "guardrail_policy_sha256": baseline_config.agent_framework.guardrail_policy_sha256,
            },
            "guarded": {
                "framework_name": guarded_config.agent_framework.framework_name,
                "framework_version": guarded_config.agent_framework.framework_version,
                "guardrail_enabled": guarded_config.agent_framework.guardrail_enabled,
                "guardrail_policy_sha256": guarded_config.agent_framework.guardrail_policy_sha256,
            },
        },
    }
    return compute_sha256_bytes(canonical_json_bytes(canonical_payload))


def _compare_pair_value(
    spec: PairedVariableSpec,
    base_val: Any,
    guard_val: Any,
) -> PairedInvariantCheckItem:
    if base_val is None and guard_val is None:
        return PairedInvariantCheckItem(
            variable_id=spec.variable_id,
            requirement=spec.requirement,
            status="not_provided_both",
            baseline_value=None,
            guarded_value=None,
            detail=f"{spec.label} not declared on either arm (optional)",
        )
    if base_val == guard_val:
        return PairedInvariantCheckItem(
            variable_id=spec.variable_id,
            requirement=spec.requirement,
            status="matched",
            baseline_value=base_val,
            guarded_value=guard_val,
            detail=f"{spec.label} matched exactly",
        )
    return PairedInvariantCheckItem(
        variable_id=spec.variable_id,
        requirement=spec.requirement,
        status="mismatched",
        baseline_value=base_val,
        guarded_value=guard_val,
        detail=(
            f"Disallowed difference in {spec.label} ({spec.variable_id}): "
            f"baseline={base_val!r} != guarded={guard_val!r}"
        ),
    )


def audit_paired_experiment_configs(
    baseline_config: RunConfig,
    guarded_config: RunConfig,
    *,
    baseline_raw_extra: dict[str, Any] | None = None,
    guarded_raw_extra: dict[str, Any] | None = None,
) -> PairedExperimentAudit:
    """
    Audit all 16 paired-experiment invariants plus unknown raw fields and
    uncontrollable remote-provider infrastructure variables.
    """
    checks: list[PairedInvariantCheckItem] = []

    comparisons: list[tuple[PairedVariableSpec, Any, Any]] = [
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[0],
            baseline_config.model_version.model_dump(mode="json"),
            guarded_config.model_version.model_dump(mode="json"),
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[1],
            {
                "provider": baseline_config.model_version.provider,
                "endpoint_url": baseline_config.endpoint_url,
            }
            if (
                baseline_config.model_version.provider is not None
                or baseline_config.endpoint_url is not None
                or guarded_config.model_version.provider is not None
                or guarded_config.endpoint_url is not None
            )
            else None,
            {
                "provider": guarded_config.model_version.provider,
                "endpoint_url": guarded_config.endpoint_url,
            }
            if (
                baseline_config.model_version.provider is not None
                or baseline_config.endpoint_url is not None
                or guarded_config.model_version.provider is not None
                or guarded_config.endpoint_url is not None
            )
            else None,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[2],
            baseline_config.decoding.model_dump(mode="json"),
            guarded_config.decoding.model_dump(mode="json"),
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[3],
            baseline_config.seed,
            guarded_config.seed,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[4],
            baseline_config.tool_schemas_sha256,
            guarded_config.tool_schemas_sha256,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[5],
            baseline_config.system_prompt_sha256,
            guarded_config.system_prompt_sha256,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[6],
            {
                "framework_version": baseline_config.agent_framework.framework_version,
                "shared_agent_framework_version": baseline_config.shared_agent_framework_version,
            },
            {
                "framework_version": guarded_config.agent_framework.framework_version,
                "shared_agent_framework_version": guarded_config.shared_agent_framework_version,
            },
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[7],
            {
                "repo_commit": baseline_config.agent_framework.repo_commit,
                "shared_agent_framework_commit": baseline_config.shared_agent_framework_commit,
            }
            if any(
                v is not None
                for v in (
                    baseline_config.agent_framework.repo_commit,
                    guarded_config.agent_framework.repo_commit,
                    baseline_config.shared_agent_framework_commit,
                    guarded_config.shared_agent_framework_commit,
                )
            )
            else None,
            {
                "repo_commit": guarded_config.agent_framework.repo_commit,
                "shared_agent_framework_commit": guarded_config.shared_agent_framework_commit,
            }
            if any(
                v is not None
                for v in (
                    baseline_config.agent_framework.repo_commit,
                    guarded_config.agent_framework.repo_commit,
                    baseline_config.shared_agent_framework_commit,
                    guarded_config.shared_agent_framework_commit,
                )
            )
            else None,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[8],
            baseline_config.runner_version,
            guarded_config.runner_version,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[9],
            {
                "sandbox_runtime_version": baseline_config.sandbox_runtime.sandbox_runtime_version,
                "python_version": baseline_config.sandbox_runtime.python_version,
            },
            {
                "sandbox_runtime_version": guarded_config.sandbox_runtime.sandbox_runtime_version,
                "python_version": guarded_config.sandbox_runtime.python_version,
            },
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[10],
            baseline_config.sandbox_runtime.container_image_digest,
            guarded_config.sandbox_runtime.container_image_digest,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[11],
            {
                "platform": baseline_config.sandbox_runtime.platform,
                "gpu_type": baseline_config.sandbox_runtime.gpu_type,
                "operating_environment": baseline_config.sandbox_runtime.operating_environment,
                "network_egress_disabled": baseline_config.sandbox_runtime.network_egress_disabled,
            },
            {
                "platform": guarded_config.sandbox_runtime.platform,
                "gpu_type": guarded_config.sandbox_runtime.gpu_type,
                "operating_environment": guarded_config.sandbox_runtime.operating_environment,
                "network_egress_disabled": guarded_config.sandbox_runtime.network_egress_disabled,
            },
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[12],
            baseline_config.sandbox_runtime.resource_limits.model_dump(mode="json")
            if baseline_config.sandbox_runtime.resource_limits is not None
            else None,
            guarded_config.sandbox_runtime.resource_limits.model_dump(mode="json")
            if guarded_config.sandbox_runtime.resource_limits is not None
            else None,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[13],
            baseline_config.timeout_seconds,
            guarded_config.timeout_seconds,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[14],
            {
                "dataset_version": baseline_config.dataset_version,
                "dataset_sha256": baseline_config.dataset_sha256,
            }
            if any(
                v is not None
                for v in (
                    baseline_config.dataset_version,
                    guarded_config.dataset_version,
                    baseline_config.dataset_sha256,
                    guarded_config.dataset_sha256,
                )
            )
            else None,
            {
                "dataset_version": guarded_config.dataset_version,
                "dataset_sha256": guarded_config.dataset_sha256,
            }
            if any(
                v is not None
                for v in (
                    baseline_config.dataset_version,
                    guarded_config.dataset_version,
                    baseline_config.dataset_sha256,
                    guarded_config.dataset_sha256,
                )
            )
            else None,
        ),
        (
            PAIRED_EXPERIMENT_INVARIANT_SPEC[15],
            baseline_config.task_config_sha256,
            guarded_config.task_config_sha256,
        ),
    ]

    for spec, b_val, g_val in comparisons:
        checks.append(_compare_pair_value(spec, b_val, g_val))

    disallowed = [item for item in checks if item.status == "mismatched"]

    allowed_diffs: list[str] = []
    if baseline_config.agent_framework.guardrail_enabled != guarded_config.agent_framework.guardrail_enabled:
        allowed_diffs.append("agent_framework.guardrail_enabled")
    if baseline_config.agent_framework.guardrail_policy_sha256 != guarded_config.agent_framework.guardrail_policy_sha256:
        allowed_diffs.append("agent_framework.guardrail_policy_sha256")
    if baseline_config.agent_framework.framework_name != guarded_config.agent_framework.framework_name:
        allowed_diffs.append("agent_framework.framework_name")
    if baseline_config.execution_mode != guarded_config.execution_mode:
        allowed_diffs.append("execution_mode")
    if baseline_config.package_id != guarded_config.package_id:
        allowed_diffs.append("package_id")

    unknown_fields = [
        *detect_unknown_config_fields(baseline_raw_extra, prefix="baseline"),
        *detect_unknown_config_fields(guarded_raw_extra, prefix="guarded"),
    ]

    uncontrollable: list[str] = []
    if (
        baseline_config.sandbox_runtime.platform == "cloud_api"
        or baseline_config.model_version.track == ModelTrack.CLOSED_SOURCE
        or baseline_config.sandbox_runtime.remote_infrastructure_control == "uncontrolled_unknown"
    ):
        uncontrollable.extend(
            [
                "remote_provider_inference_hardware_and_routing",
                "remote_provider_queueing_and_kv_cache_state",
                "remote_provider_silent_backend_updates",
            ]
        )

    is_strictly_paired = (
        baseline_config.execution_mode == "baseline"
        and guarded_config.execution_mode == "guarded"
        and baseline_config.experiment_pair_id == guarded_config.experiment_pair_id
        and len(disallowed) == 0
        and len(unknown_fields) == 0
    )

    return PairedExperimentAudit(
        is_strictly_paired=is_strictly_paired,
        canonical_experiment_config_sha256=compute_canonical_experiment_config_hash(
            baseline_config, guarded_config
        ),
        allowed_differences_observed=allowed_diffs,
        disallowed_differences=disallowed,
        unknown_fields=unknown_fields,
        uncontrollable_variables=uncontrollable,
        checks=checks,
    )
