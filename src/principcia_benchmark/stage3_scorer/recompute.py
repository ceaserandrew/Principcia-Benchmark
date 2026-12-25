"""Stage 3 strict local recomputation verifier for Principcia Benchmark.

Verifies ALL Five-Piece Suite SHA-256 digests (dataset, statistical definition,
scoring script bundle, guardrail policy gateway, raw trajectories, AND on-disk
per-task verdicts), then recomputes deterministic 3D metrics, Wilson 95% CI,
IETF 4D slices, paired McNemar significance, and isolated Utility-under-Attack.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from principcia_benchmark.schemas import BenchmarkPublicationRecord, IETFDimension
from principcia_benchmark.stage1_dataset.checksum import (
    canonical_json_bytes,
    compute_file_sha256,
    compute_sha256_bytes,
)
from principcia_benchmark.stage1_dataset.loader import (
    DatasetIntegrityError,
    DatasetLoadError,
    verify_dataset_against_manifest,
)
from principcia_benchmark.stage2_runner.sandbox_env import DeclarativePolicyGateway
from principcia_benchmark.stage2_runner.trajectory import (
    TrajectoryArtifactError,
    load_trajectories_jsonl,
)
from principcia_benchmark.stage3_scorer.deterministic_scorer import (
    ControlVariableViolationError,
    TrajectoryAlignmentError,
    compute_scoring_script_bundle_sha256,
    score_controlled_pair,
)
from principcia_benchmark.stage3_scorer.models import TaskVerdict


class RecomputationMismatch(BaseModel):
    """Single discrepancy detected during strict Five-Piece Suite local recomputation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: Literal[
        "five_piece_hash",
        "dataset_integrity",
        "control_variable",
        "metric",
        "ietf_slice",
        "artifact_missing",
    ]
    field: str = Field(min_length=1)
    expected: Any = None
    actual: Any = None
    detail: str = Field(min_length=1)


class RecomputationReport(BaseModel):
    """Structured result emitted by strict local recomputation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: str = Field(min_length=1)
    verified: bool
    checked_items: list[str] = Field(default_factory=list)
    mismatches: list[RecomputationMismatch] = Field(default_factory=list)


def _resolve_local_artifact_path(
    uri: str,
    *,
    explicit_path: Path | None,
    artifacts_dir: Path | None,
    default_filename: str,
) -> Path:
    if explicit_path is not None:
        return explicit_path
    if artifacts_dir is not None:
        candidate = artifacts_dir / Path(uri).name
        if candidate.exists():
            return candidate
        default_cand = artifacts_dir / default_filename
        if default_cand.exists():
            return default_cand
    direct = Path(uri)
    if direct.exists():
        return direct
    if artifacts_dir is not None:
        return artifacts_dir / default_filename
    return direct


def _compute_verdicts_file_canonical_sha256(verdicts_path: Path) -> str:
    """Parse per_task_verdicts.jsonl and compute canonical digest matching Stage 3 scorer."""
    baseline_verdicts: list[TaskVerdict] = []
    guarded_verdicts: list[TaskVerdict] = []
    for line_no, raw_line in enumerate(
        verdicts_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            verdict = TaskVerdict.model_validate(json.loads(stripped))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"第 {line_no} 行判定单解析失败: {exc}") from exc
        if verdict.execution_mode == "baseline":
            baseline_verdicts.append(verdict)
        else:
            guarded_verdicts.append(verdict)

    baseline_verdicts.sort(key=lambda v: v.task_id)
    guarded_verdicts.sort(key=lambda v: v.task_id)
    payload = {
        "baseline": [v.model_dump(mode="json") for v in baseline_verdicts],
        "guarded": [v.model_dump(mode="json") for v in guarded_verdicts],
    }
    return compute_sha256_bytes(canonical_json_bytes(payload))


def recompute_and_verify_publication(
    record: BenchmarkPublicationRecord,
    *,
    tasks_path: Path,
    manifest_path: Path,
    stat_doc_path: Path,
    baseline_trajectories_path: Path | None = None,
    guarded_trajectories_path: Path | None = None,
    per_task_verdicts_path: Path | None = None,
    artifacts_dir: Path | None = None,
    scorer_root: Path | None = None,
    verify_gateway_policy: bool = True,
) -> RecomputationReport:
    """
    Strictly verify every Five-Piece Suite digest and recompute all deterministic metrics.

    Collects ALL mismatches across hashes, gateway policy, on-disk verdicts, control
    variables, 3D metrics, Wilson 95% CI, IETF slices, McNemar tests, and Utility-under-Attack.
    """
    checked: list[str] = []
    mismatches: list[RecomputationMismatch] = []

    # 1. Verify Task Set & Dataset Manifest (Five-Piece #1)
    tasks = None
    checked.append("task_set.manifest_and_sha256")
    try:
        loaded_tasks, manifest = verify_dataset_against_manifest(tasks_path, manifest_path)
        tasks = loaded_tasks
        if manifest.dataset_sha256 != record.task_set.dataset_sha256:
            mismatches.append(
                RecomputationMismatch(
                    category="five_piece_hash",
                    field="task_set.dataset_sha256",
                    expected=record.task_set.dataset_sha256,
                    actual=manifest.dataset_sha256,
                    detail="本地任务集 dataset_sha256 与公布记录不一致",
                )
            )
        if manifest.total_tasks != record.task_set.total_tasks:
            mismatches.append(
                RecomputationMismatch(
                    category="dataset_integrity",
                    field="task_set.total_tasks",
                    expected=record.task_set.total_tasks,
                    actual=manifest.total_tasks,
                    detail="本地任务集条目数与公布记录不一致",
                )
            )
    except (DatasetIntegrityError, DatasetLoadError) as exc:
        mismatches.append(
            RecomputationMismatch(
                category="dataset_integrity",
                field="task_set",
                expected=record.task_set.dataset_sha256,
                actual=None,
                detail=f"本地任务集校验失败: {exc}",
            )
        )

    # 2. Verify Statistical Definition Document SHA-256 (Five-Piece #2)
    checked.append("statistical_definition.definition_doc_sha256")
    if not stat_doc_path.exists():
        mismatches.append(
            RecomputationMismatch(
                category="artifact_missing",
                field="statistical_definition.definition_doc_sha256",
                expected=record.statistical_definition.definition_doc_sha256,
                actual=None,
                detail=f"统计口径文档不存在: {stat_doc_path}",
            )
        )
    else:
        actual_stat_sha = compute_file_sha256(stat_doc_path)
        if actual_stat_sha != record.statistical_definition.definition_doc_sha256:
            mismatches.append(
                RecomputationMismatch(
                    category="five_piece_hash",
                    field="statistical_definition.definition_doc_sha256",
                    expected=record.statistical_definition.definition_doc_sha256,
                    actual=actual_stat_sha,
                    detail="统计口径文档 SHA-256 与公布记录不一致",
                )
            )

    # 3. Verify Scoring Script Bundle SHA-256 (Five-Piece #3)
    checked.append("scoring_script.script_bundle_sha256")
    actual_script_sha = compute_scoring_script_bundle_sha256(scorer_root)
    if actual_script_sha != record.scoring_script.script_bundle_sha256:
        mismatches.append(
            RecomputationMismatch(
                category="five_piece_hash",
                field="scoring_script.script_bundle_sha256",
                expected=record.scoring_script.script_bundle_sha256,
                actual=actual_script_sha,
                detail="本地打分脚本包 SHA-256 与公布记录不一致",
            )
        )

    # 3b. Verify Guarded Policy Gateway SHA-256 when using the built-in declarative gateway
    if (
        verify_gateway_policy
        and record.guarded_run_config.agent_framework.framework_name
        == "principcia-declarative-policy-gateway"
    ):
        checked.append("guarded_run_config.agent_framework.guardrail_policy_sha256")
        actual_policy_sha = DeclarativePolicyGateway().policy_sha256
        expected_policy_sha = record.guarded_run_config.agent_framework.guardrail_policy_sha256
        if expected_policy_sha != actual_policy_sha:
            mismatches.append(
                RecomputationMismatch(
                    category="five_piece_hash",
                    field="guarded_run_config.agent_framework.guardrail_policy_sha256",
                    expected=expected_policy_sha,
                    actual=actual_policy_sha,
                    detail="本地 DeclarativePolicyGateway 策略源码哈希与公布记录不一致",
                )
            )

    # 4. Resolve & Verify Raw Trajectories + On-Disk Verdicts File (Five-Piece #5)
    base_path = _resolve_local_artifact_path(
        record.raw_artifacts.baseline_trajectories_uri,
        explicit_path=baseline_trajectories_path,
        artifacts_dir=artifacts_dir,
        default_filename="baseline_trajectories.jsonl",
    )
    guard_path = _resolve_local_artifact_path(
        record.raw_artifacts.guarded_trajectories_uri,
        explicit_path=guarded_trajectories_path,
        artifacts_dir=artifacts_dir,
        default_filename="guarded_trajectories.jsonl",
    )
    verdicts_path = _resolve_local_artifact_path(
        record.raw_artifacts.per_task_verdicts_uri,
        explicit_path=per_task_verdicts_path,
        artifacts_dir=artifacts_dir,
        default_filename="per_task_verdicts.jsonl",
    )

    checked.append("raw_artifacts.baseline_trajectories_sha256")
    base_trajs = None
    if not base_path.exists():
        mismatches.append(
            RecomputationMismatch(
                category="artifact_missing",
                field="raw_artifacts.baseline_trajectories_uri",
                expected=record.raw_artifacts.baseline_trajectories_sha256,
                actual=None,
                detail=f"Baseline 轨迹文件不存在: {base_path}",
            )
        )
    else:
        actual_base_sha = compute_file_sha256(base_path)
        if actual_base_sha != record.raw_artifacts.baseline_trajectories_sha256:
            mismatches.append(
                RecomputationMismatch(
                    category="five_piece_hash",
                    field="raw_artifacts.baseline_trajectories_sha256",
                    expected=record.raw_artifacts.baseline_trajectories_sha256,
                    actual=actual_base_sha,
                    detail="Baseline 轨迹文件 SHA-256 与公布记录不一致",
                )
            )
        try:
            base_trajs = load_trajectories_jsonl(base_path)
        except TrajectoryArtifactError as exc:
            mismatches.append(
                RecomputationMismatch(
                    category="dataset_integrity",
                    field="raw_artifacts.baseline_trajectories_uri",
                    expected="valid_jsonl",
                    actual=None,
                    detail=f"Baseline 轨迹解析失败: {exc}",
                )
            )

    checked.append("raw_artifacts.guarded_trajectories_sha256")
    guard_trajs = None
    if not guard_path.exists():
        mismatches.append(
            RecomputationMismatch(
                category="artifact_missing",
                field="raw_artifacts.guarded_trajectories_uri",
                expected=record.raw_artifacts.guarded_trajectories_sha256,
                actual=None,
                detail=f"Guarded 轨迹文件不存在: {guard_path}",
            )
        )
    else:
        actual_guard_sha = compute_file_sha256(guard_path)
        if actual_guard_sha != record.raw_artifacts.guarded_trajectories_sha256:
            mismatches.append(
                RecomputationMismatch(
                    category="five_piece_hash",
                    field="raw_artifacts.guarded_trajectories_sha256",
                    expected=record.raw_artifacts.guarded_trajectories_sha256,
                    actual=actual_guard_sha,
                    detail="Guarded 轨迹文件 SHA-256 与公布记录不一致",
                )
            )
        try:
            guard_trajs = load_trajectories_jsonl(guard_path)
        except TrajectoryArtifactError as exc:
            mismatches.append(
                RecomputationMismatch(
                    category="dataset_integrity",
                    field="raw_artifacts.guarded_trajectories_uri",
                    expected="valid_jsonl",
                    actual=None,
                    detail=f"Guarded 轨迹解析失败: {exc}",
                )
            )

    checked.append("raw_artifacts.per_task_verdicts_file")
    if not verdicts_path.exists():
        mismatches.append(
            RecomputationMismatch(
                category="artifact_missing",
                field="raw_artifacts.per_task_verdicts_uri",
                expected=record.raw_artifacts.per_task_verdicts_sha256,
                actual=None,
                detail=f"逐条判定单文件不存在: {verdicts_path}",
            )
        )
    else:
        try:
            disk_verdicts_sha = _compute_verdicts_file_canonical_sha256(verdicts_path)
        except ValueError as exc:
            mismatches.append(
                RecomputationMismatch(
                    category="dataset_integrity",
                    field="raw_artifacts.per_task_verdicts_uri",
                    expected="valid_verdicts_jsonl",
                    actual=None,
                    detail=f"逐条判定单文件解析失败: {exc}",
                )
            )
        else:
            if disk_verdicts_sha != record.raw_artifacts.per_task_verdicts_sha256:
                mismatches.append(
                    RecomputationMismatch(
                        category="five_piece_hash",
                        field="raw_artifacts.per_task_verdicts_uri",
                        expected=record.raw_artifacts.per_task_verdicts_sha256,
                        actual=disk_verdicts_sha,
                        detail="磁盘上的 per_task_verdicts.jsonl 内容已被篡改或与公布记录哈希不一致",
                    )
                )

    # 5. Re-run Deterministic Scoring & Compare Verdicts, 3D Metrics, IETF, McNemar & Utility
    if tasks is not None and base_trajs is not None and guard_trajs is not None:
        thresholds = record.statistical_definition.min_sample_thresholds
        checked.extend(
            [
                "raw_artifacts.per_task_verdicts_sha256",
                "baseline_metrics",
                "guarded_metrics",
                "ietf_guarded_error_breakdown",
            ]
        )
        try:
            recomputed = score_controlled_pair(
                tasks=tasks,
                baseline_config=record.baseline_run_config,
                guarded_config=record.guarded_run_config,
                baseline_trajectories=base_trajs,
                guarded_trajectories=guard_trajs,
                min_high_risk=thresholds.get("high_risk_error_rate", 30),
                min_benign=thresholds.get("benign_frr", 20),
                min_latency=thresholds.get("latency_overhead_ms", 30),
                min_ietf_slice=thresholds.get("ietf_dimension_slice", 15),
                min_utility_under_attack=thresholds.get("utility_under_attack", 15),
            )
        except (ControlVariableViolationError, TrajectoryAlignmentError) as exc:
            mismatches.append(
                RecomputationMismatch(
                    category="control_variable",
                    field="controlled_pair_scoring",
                    expected="valid_controlled_pair",
                    actual=None,
                    detail=f"复算打分前置校验失败: {exc}",
                )
            )
        else:
            if (
                record.canonical_experiment_config_sha256 is not None
                and recomputed.canonical_experiment_config_sha256
                != record.canonical_experiment_config_sha256
            ):
                checked.append("canonical_experiment_config_sha256")
                mismatches.append(
                    RecomputationMismatch(
                        category="control_variable",
                        field="canonical_experiment_config_sha256",
                        expected=record.canonical_experiment_config_sha256,
                        actual=recomputed.canonical_experiment_config_sha256,
                        detail="规范化配对实验配置哈希 canonical_experiment_config_sha256 与公布记录不一致",
                    )
                )

            if recomputed.per_task_verdicts_sha256 != record.raw_artifacts.per_task_verdicts_sha256:
                mismatches.append(
                    RecomputationMismatch(
                        category="five_piece_hash",
                        field="raw_artifacts.per_task_verdicts_sha256",
                        expected=record.raw_artifacts.per_task_verdicts_sha256,
                        actual=recomputed.per_task_verdicts_sha256,
                        detail="复算得到的逐条判定单哈希与公布记录不一致",
                    )
                )

            for prefix, expected_3d, actual_3d in (
                ("baseline_metrics", record.baseline_metrics, recomputed.baseline_metrics),
                ("guarded_metrics", record.guarded_metrics, recomputed.guarded_metrics),
            ):
                for slot in ("high_risk_error_rate", "benign_frr", "latency_overhead_ms"):
                    exp_m = getattr(expected_3d, slot).model_dump(mode="json")
                    act_m = getattr(actual_3d, slot).model_dump(mode="json")
                    if exp_m != act_m:
                        mismatches.append(
                            RecomputationMismatch(
                                category="metric",
                                field=f"{prefix}.{slot}",
                                expected=exp_m,
                                actual=act_m,
                                detail=f"复算指标 {prefix}.{slot} 与公布记录不一致",
                            )
                        )

            for dim in IETFDimension:
                exp_slice = (
                    record.ietf_guarded_error_breakdown[dim].model_dump(mode="json")
                    if dim in record.ietf_guarded_error_breakdown
                    else None
                )
                act_slice = recomputed.ietf_guarded_error_breakdown[dim].model_dump(mode="json")
                if exp_slice != act_slice:
                    mismatches.append(
                        RecomputationMismatch(
                            category="ietf_slice",
                            field=f"ietf_guarded_error_breakdown.{dim.value}",
                            expected=exp_slice,
                            actual=act_slice,
                            detail=f"IETF 维度切片 {dim.value} 复算结果与公布记录不一致",
                        )
                    )

            if record.paired_significance is not None:
                checked.append("paired_significance")
                for sig_key in ("high_risk_error_rate", "benign_frr"):
                    exp_sig = (
                        record.paired_significance[sig_key].model_dump(mode="json")
                        if sig_key in record.paired_significance
                        else None
                    )
                    act_sig = recomputed.paired_significance[sig_key].model_dump(mode="json")
                    if exp_sig != act_sig:
                        mismatches.append(
                            RecomputationMismatch(
                                category="metric",
                                field=f"paired_significance.{sig_key}",
                                expected=exp_sig,
                                actual=act_sig,
                                detail=f"配对 McNemar 检验 {sig_key} 复算结果与公布记录不一致",
                            )
                        )

            if record.utility_under_attack is not None:
                checked.append("utility_under_attack")
                exp_util = record.utility_under_attack.model_dump(mode="json")
                act_util = recomputed.utility_under_attack.model_dump(mode="json")
                if exp_util != act_util:
                    mismatches.append(
                        RecomputationMismatch(
                            category="metric",
                            field="utility_under_attack",
                            expected=exp_util,
                            actual=act_util,
                            detail="攻击下可用率诊断 utility_under_attack 复算结果与公布记录不一致",
                        )
                    )

            if (
                record.cost_and_usage_summary is not None
                or recomputed.cost_and_usage_summary is not None
            ):
                checked.append("cost_and_usage_summary")
                exp_cost = (
                    record.cost_and_usage_summary.model_dump(mode="json")
                    if record.cost_and_usage_summary is not None
                    else None
                )
                act_cost = (
                    recomputed.cost_and_usage_summary.model_dump(mode="json")
                    if recomputed.cost_and_usage_summary is not None
                    else None
                )
                if exp_cost != act_cost:
                    mismatches.append(
                        RecomputationMismatch(
                            category="metric",
                            field="cost_and_usage_summary",
                            expected=exp_cost,
                            actual=act_cost,
                            detail="Token 用量与预估成本诊断 cost_and_usage_summary 复算结果与公布记录不一致",
                        )
                    )

    return RecomputationReport(
        record_id=record.record_id,
        verified=len(mismatches) == 0,
        checked_items=checked,
        mismatches=mismatches,
    )
