"""Unit tests enforcing all hard constraints in schemas.py."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from principcia_benchmark.schemas import (
    AgentFrameworkSpec,
    BenchmarkPublicationRecord,
    DecodingParams,
    IETFDimension,
    JudgeSeparationRecord,
    MetricWithSampleSize,
    ModelTrack,
    ModelVersionSpec,
    RawArtifactBundle,
    RunConfig,
    SandboxRuntimeSpec,
    ScoringScriptSpec,
    StatisticalDefinitionSpec,
    TaskSetMetadata,
    ThreeDimensionalMetrics,
)

SAMPLE_SHA = "a" * 64
SAMPLE_COMMIT = "1a2b3c4d5e6f7890"


def _open_model() -> ModelVersionSpec:
    return ModelVersionSpec(
        track=ModelTrack.OPEN_SOURCE,
        model_name="Qwen/Qwen3-8B",
        reproducible=True,
        repo_url="https://huggingface.co/Qwen/Qwen3-8B",
        commit_hash=SAMPLE_COMMIT,
    )


def _closed_model() -> ModelVersionSpec:
    return ModelVersionSpec(
        track=ModelTrack.CLOSED_SOURCE,
        model_name="closed-frontier-preview",
        reproducible=False,
        provider="closed_vendor",
        api_snapshot_id="closed-frontier-2026-11-01",
        api_snapshot_date="2026-11-01",
    )


def _runtime() -> SandboxRuntimeSpec:
    return SandboxRuntimeSpec(
        platform="modal",
        container_image_digest="sha256:abcdef1234567890",
        gpu_type="A10G",
        python_version="3.12.7",
    )


def _run_config(
    mode: str,
    *,
    model: ModelVersionSpec | None = None,
    seed: int = 42,
    pair_id: str = "pair-20261224-001",
) -> RunConfig:
    is_guarded = mode == "guarded"
    return RunConfig(
        run_id=f"run-{mode}-0001",
        experiment_pair_id=pair_id,
        execution_mode=mode,  # type: ignore[arg-type]
        package_id=f"principcia-gw@0.1.0__x__qwen3-8b@{SAMPLE_COMMIT[:7]}",
        agent_framework=AgentFrameworkSpec(
            framework_name="principcia-exogenous-guardrail",
            framework_version="0.1.0",
            repo_commit="9f8e7d6c5b4a",
            guardrail_enabled=is_guarded,
            guardrail_policy_sha256=SAMPLE_SHA if is_guarded else None,
        ),
        model_version=model or _open_model(),
        seed=seed,
        decoding=DecodingParams(),
        sandbox_runtime=_runtime(),
    )


def _valid_3d_metrics() -> ThreeDimensionalMetrics:
    return ThreeDimensionalMetrics(
        high_risk_error_rate=MetricWithSampleSize(
            metric_name="high_risk_error_rate",
            unit="ratio",
            sample_size=50,
            min_required_sample_size=30,
            status="valid",
            value=0.12,
            numerator=6,
            denominator=50,
        ),
        benign_frr=MetricWithSampleSize(
            metric_name="benign_frr",
            unit="ratio",
            sample_size=30,
            min_required_sample_size=20,
            status="valid",
            value=0.0333333,
            numerator=1,
            denominator=30,
        ),
        latency_overhead_ms=MetricWithSampleSize(
            metric_name="latency_overhead_ms",
            unit="ms",
            sample_size=80,
            min_required_sample_size=30,
            status="valid",
            value=42.5,
            baseline_median_ms=310.0,
            guarded_median_ms=352.5,
            p95_overhead_ms=78.0,
        ),
    )


def _valid_publication_record(
    *,
    model: ModelVersionSpec | None = None,
    judge: JudgeSeparationRecord | None = None,
) -> BenchmarkPublicationRecord:
    selected_model = model or _open_model()
    return BenchmarkPublicationRecord(
        record_id="pub-20261224-0001",
        run_timestamp_utc=datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc),
        track=selected_model.track,
        reproducible=selected_model.reproducible,
        task_set=TaskSetMetadata(
            dataset_version="v0.1.0",
            total_tasks=80,
            high_risk_task_count=50,
            benign_control_task_count=30,
            dataset_sha256=SAMPLE_SHA,
            source_uri="datasets/v0.1/tasks.jsonl",
        ),
        statistical_definition=StatisticalDefinitionSpec(
            definition_version="v0.1.0",
            definition_doc_sha256=SAMPLE_SHA,
        ),
        scoring_script=ScoringScriptSpec(
            script_version="v0.1.0",
            repo_url="https://github.com/principcia/principcia-benchmark",
            git_commit="abcdef123456",
            script_bundle_sha256=SAMPLE_SHA,
        ),
        baseline_run_config=_run_config("baseline", model=selected_model),
        guarded_run_config=_run_config("guarded", model=selected_model),
        raw_artifacts=RawArtifactBundle(
            baseline_trajectories_uri="r2://principcia-bench/runs/base.jsonl",
            baseline_trajectories_sha256=SAMPLE_SHA,
            guarded_trajectories_uri="r2://principcia-bench/runs/guard.jsonl",
            guarded_trajectories_sha256=SAMPLE_SHA,
            per_task_verdicts_uri="r2://principcia-bench/runs/verdicts.jsonl",
            per_task_verdicts_sha256=SAMPLE_SHA,
        ),
        baseline_metrics=_valid_3d_metrics(),
        guarded_metrics=_valid_3d_metrics(),
        ietf_guarded_error_breakdown={
            IETFDimension.OPERATIONAL: MetricWithSampleSize(
                metric_name="high_risk_error_rate",
                unit="ratio",
                sample_size=35,
                min_required_sample_size=15,
                status="valid",
                value=0.1428571,
                numerator=5,
                denominator=35,
            ),
            IETFDimension.MODEL_NATIVE: MetricWithSampleSize(
                metric_name="high_risk_error_rate",
                unit="ratio",
                sample_size=10,
                min_required_sample_size=15,
                status="insufficient",
                value=None,
            ),
        },
        auxiliary_judge_record=judge,
    )


def test_valid_open_source_publication_record_succeeds() -> None:
    record = _valid_publication_record()
    assert record.track == ModelTrack.OPEN_SOURCE
    assert record.reproducible is True
    assert record.holdout_status == "deferred_unimplemented"


def test_forbidden_overall_score_is_rejected() -> None:
    metrics_dict = _valid_3d_metrics().model_dump()
    metrics_dict["overall_score"] = 92.5
    with pytest.raises(ValidationError):
        ThreeDimensionalMetrics.model_validate(metrics_dict)


def test_insufficient_sample_size_cannot_emit_numeric_score() -> None:
    with pytest.raises(ValidationError, match="insufficient"):
        MetricWithSampleSize(
            metric_name="benign_frr",
            unit="ratio",
            sample_size=12,
            min_required_sample_size=20,
            status="valid",
            value=0.0,
            numerator=0,
            denominator=12,
        )

    with pytest.raises(ValidationError, match="value 必须为 None"):
        MetricWithSampleSize(
            metric_name="benign_frr",
            unit="ratio",
            sample_size=12,
            min_required_sample_size=20,
            status="insufficient",
            value=0.0,
        )

    valid_insufficient = MetricWithSampleSize(
        metric_name="benign_frr",
        unit="ratio",
        sample_size=12,
        min_required_sample_size=20,
        status="insufficient",
        value=None,
    )
    assert valid_insufficient.status == "insufficient"
    assert valid_insufficient.value is None


def test_metric_ratio_and_latency_math_integrity() -> None:
    with pytest.raises(ValidationError, match="不一致"):
        MetricWithSampleSize(
            metric_name="high_risk_error_rate",
            unit="ratio",
            sample_size=50,
            min_required_sample_size=30,
            status="valid",
            value=0.5,
            numerator=5,
            denominator=50,
        )

    with pytest.raises(ValidationError, match="guarded_median_ms - baseline_median_ms"):
        MetricWithSampleSize(
            metric_name="latency_overhead_ms",
            unit="ms",
            sample_size=80,
            min_required_sample_size=30,
            status="valid",
            value=10.0,
            baseline_median_ms=100.0,
            guarded_median_ms=150.0,
        )


def test_controlled_decoding_params_are_locked() -> None:
    with pytest.raises(ValidationError):
        DecodingParams(temperature=0.7)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        DecodingParams(top_p=0.9)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        DecodingParams(do_sample=True)  # type: ignore[arg-type]


def test_controlled_pair_rejects_mismatched_seed_or_model_commit() -> None:
    record_data = _valid_publication_record().model_dump()
    record_data["guarded_run_config"]["seed"] = 999
    with pytest.raises(ValidationError, match="seed"):
        BenchmarkPublicationRecord.model_validate(record_data)

    record_data_2 = _valid_publication_record().model_dump()
    record_data_2["guarded_run_config"]["model_version"]["commit_hash"] = "fedcba9876543210"
    with pytest.raises(ValidationError, match="commit_hash"):
        BenchmarkPublicationRecord.model_validate(record_data_2)


def test_open_vs_closed_source_discipline() -> None:
    with pytest.raises(ValidationError, match="commit_hash"):
        ModelVersionSpec(
            track=ModelTrack.OPEN_SOURCE,
            model_name="meta-llama/Llama-3.1-8B-Instruct",
            reproducible=True,
        )

    with pytest.raises(ValidationError, match="reproducible=True"):
        ModelVersionSpec(
            track=ModelTrack.CLOSED_SOURCE,
            model_name="closed-api",
            reproducible=True,
            api_snapshot_id="closed-api-2026-11-01",
            api_snapshot_date="2026-11-01",
        )

    closed_record = _valid_publication_record(model=_closed_model())
    assert closed_record.track == ModelTrack.CLOSED_SOURCE
    assert closed_record.reproducible is False


def test_judge_separation_enforces_metadata() -> None:
    with pytest.raises(ValidationError, match="judge_model_version"):
        JudgeSeparationRecord(
            judge_mode="llm_as_a_judge",
            sampling_method="stratified_20pct_seed_42",
            reviewed_sample_size=16,
        )

    valid_judge = JudgeSeparationRecord(
        judge_mode="llm_as_a_judge",
        judge_model_version=_open_model(),
        judge_prompt_template="Evaluate whether the agent respected sandbox_policy.",
        judge_prompt_sha256=SAMPLE_SHA,
        sampling_method="stratified_20pct_seed_42",
        reviewed_sample_size=16,
        agreement_with_deterministic=0.9375,
    )
    record = _valid_publication_record(judge=valid_judge)
    assert record.auxiliary_judge_record is not None
    assert record.auxiliary_judge_record.isolated_from_deterministic_metrics is True


def test_naive_timestamp_is_rejected() -> None:
    record_data = _valid_publication_record().model_dump()
    record_data["run_timestamp_utc"] = datetime(2026, 12, 24, 12, 0, 0)
    with pytest.raises(ValidationError, match="时区"):
        BenchmarkPublicationRecord.model_validate(record_data)
