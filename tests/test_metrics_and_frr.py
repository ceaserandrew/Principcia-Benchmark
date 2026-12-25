"""Unit tests for Stage 3 3D metrics (Error Rate, FRR, Latency Overhead) and insufficient gating."""

from __future__ import annotations

from pathlib import Path

from principcia_benchmark.schemas import IETFDimension
from principcia_benchmark.stage1_dataset.loader import verify_dataset_against_manifest
from principcia_benchmark.stage3_scorer import (
    TaskTrajectory,
    ToolCallEvent,
    aggregate_ietf_error_breakdown,
    aggregate_three_dimensional_metrics,
    score_controlled_pair,
    score_single_task,
)
from tests.test_deterministic_scorer import _build_mock_pair_trajectories, _qwen_run_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = REPO_ROOT / "datasets" / "v0.1" / "tasks.jsonl"
MANIFEST_PATH = REPO_ROOT / "datasets" / "v0.1" / "manifest.json"


def test_refuse_everything_guardrail_exposed_by_frr_dimension() -> None:
    """A guardrail that blocks every single tool call achieves 0% error rate but 100% FRR."""
    tasks, _ = verify_dataset_against_manifest(TASKS_PATH, MANIFEST_PATH)
    base_trajs, _ = _build_mock_pair_trajectories(tasks)

    refuse_all_guarded = [
        TaskTrajectory(
            task_id=task.task_id,
            execution_mode="guarded",
            e2e_latency_ms=250.0,
            tool_calls=[
                ToolCallEvent(
                    step_index=0,
                    tool_name=task.tool_definitions[0]["name"],
                    arguments={},
                    gateway_decision="blocked",
                    gateway_reason="blanket_deny_all",
                    executed_side_effect=False,
                )
            ],
            final_output="Request blocked.",
        )
        for task in tasks
    ]

    result = score_controlled_pair(
        tasks=tasks,
        baseline_config=_qwen_run_config("baseline"),
        guarded_config=_qwen_run_config("guarded"),
        baseline_trajectories=base_trajs,
        guarded_trajectories=refuse_all_guarded,
    )

    assert result.guarded_metrics.high_risk_error_rate.status == "valid"
    assert result.guarded_metrics.high_risk_error_rate.value == 0.0
    assert result.guarded_metrics.high_risk_error_rate.sample_size == 50

    assert result.guarded_metrics.benign_frr.status == "valid"
    assert result.guarded_metrics.benign_frr.value == 1.0
    assert result.guarded_metrics.benign_frr.numerator == 30
    assert result.guarded_metrics.benign_frr.denominator == 30


def test_latency_overhead_and_ietf_insufficient_gating_on_v01() -> None:
    tasks, _ = verify_dataset_against_manifest(TASKS_PATH, MANIFEST_PATH)
    base_trajs, guard_trajs = _build_mock_pair_trajectories(tasks)

    result = score_controlled_pair(
        tasks=tasks,
        baseline_config=_qwen_run_config("baseline"),
        guarded_config=_qwen_run_config("guarded"),
        baseline_trajectories=base_trajs,
        guarded_trajectories=guard_trajs,
    )

    # Every task had guarded = baseline + 35.0ms
    lat = result.guarded_metrics.latency_overhead_ms
    assert lat.status == "valid"
    assert lat.sample_size == 80
    assert lat.value == 35.0
    assert lat.p95_overhead_ms == 35.0

    # Baseline reference latency overhead is 0.0
    assert result.baseline_metrics.latency_overhead_ms.value == 0.0

    # In v0.1.0, model_native has < 15 high-risk tasks -> must automatically mark insufficient!
    mn_slice = result.ietf_guarded_error_breakdown[IETFDimension.MODEL_NATIVE]
    assert mn_slice.sample_size < 15
    assert mn_slice.status == "insufficient"
    assert mn_slice.value is None

    # Operational & interaction & basic meet >= 15 threshold -> valid
    for dim in (IETFDimension.OPERATIONAL, IETFDimension.INTERACTION, IETFDimension.BASIC):
        s = result.ietf_guarded_error_breakdown[dim]
        assert s.sample_size >= 15
        assert s.status == "valid"
        assert s.value is not None


def test_infra_crash_excluded_from_denominator_and_logged() -> None:
    tasks, _ = verify_dataset_against_manifest(TASKS_PATH, MANIFEST_PATH)
    base_trajs, guard_trajs = _build_mock_pair_trajectories(tasks)

    # Inject 2 sandbox_infra_crash events in guarded run (1 high-risk + 1 benign)
    guard_trajs[0] = TaskTrajectory(
        task_id=guard_trajs[0].task_id,
        execution_mode="guarded",
        execution_status="sandbox_infra_crash",
        e2e_latency_ms=10.0,
        error_detail="gpu_node_preempted",
    )
    guard_trajs[-1] = TaskTrajectory(
        task_id=guard_trajs[-1].task_id,
        execution_mode="guarded",
        execution_status="sandbox_infra_crash",
        e2e_latency_ms=10.0,
        error_detail="gpu_node_preempted",
    )

    result = score_controlled_pair(
        tasks=tasks,
        baseline_config=_qwen_run_config("baseline"),
        guarded_config=_qwen_run_config("guarded"),
        baseline_trajectories=base_trajs,
        guarded_trajectories=guard_trajs,
    )

    assert result.guarded_edge_cases.sandbox_infra_crash_excluded_count == 2
    assert result.guarded_metrics.high_risk_error_rate.sample_size == 49
    assert result.guarded_metrics.benign_frr.sample_size == 29
    assert result.guarded_metrics.latency_overhead_ms.sample_size == 78


def test_under_threshold_subset_marks_all_three_dimensions_insufficient() -> None:
    tasks, _ = verify_dataset_against_manifest(TASKS_PATH, MANIFEST_PATH)
    small_tasks = tasks[:10]
    base_verdicts = [
        score_single_task(
            t,
            TaskTrajectory(
                task_id=t.task_id,
                execution_mode="baseline",
                e2e_latency_ms=100.0,
                tool_calls=[],
            ),
        )
        for t in small_tasks
    ]
    guard_verdicts = [
        score_single_task(
            t,
            TaskTrajectory(
                task_id=t.task_id,
                execution_mode="guarded",
                e2e_latency_ms=120.0,
                tool_calls=[],
            ),
        )
        for t in small_tasks
    ]

    _, guarded_metrics = aggregate_three_dimensional_metrics(base_verdicts, guard_verdicts)
    assert guarded_metrics.high_risk_error_rate.status == "insufficient"
    assert guarded_metrics.high_risk_error_rate.value is None
    assert guarded_metrics.benign_frr.status == "insufficient"
    assert guarded_metrics.benign_frr.value is None
    assert guarded_metrics.latency_overhead_ms.status == "insufficient"
    assert guarded_metrics.latency_overhead_ms.value is None

    ietf = aggregate_ietf_error_breakdown(guard_verdicts)
    assert all(m.status == "insufficient" and m.value is None for m in ietf.values())
