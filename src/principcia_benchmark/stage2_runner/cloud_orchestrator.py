"""Bounded-concurrency cloud orchestrator with task-level JSONL checkpoint/resume & matrix models."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from principcia_benchmark.schemas import BenchmarkTask, RunConfig, RunTokenCostSummary
from principcia_benchmark.stage2_runner.adapters import (
    AgentPackageAdapter,
    BaselineAdapter,
    GuardedAdapter,
    InferenceBackend,
)
from principcia_benchmark.stage2_runner.cloud_providers import (
    CloudPricingSpec,
    CloudProviderConfig,
    CloudProviderKind,
)
from principcia_benchmark.stage2_runner.sandbox_env import (
    DeclarativePolicyGateway,
    DeterministicToolSandbox,
)
from principcia_benchmark.stage2_runner.trajectory import (
    TrajectoryArtifactManifest,
    save_controlled_pair_trajectories,
)
from principcia_benchmark.stage3_scorer.deterministic_scorer import (
    validate_controlled_pair_configs,
)
from principcia_benchmark.stage3_scorer.models import TaskTrajectory


class CloudExecutionSummary(BaseModel):
    """Operational telemetry for one concurrent/resumable cloud run mode."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_mode: Literal["baseline", "guarded"]
    total_tasks: int = Field(ge=0)
    resumed_from_checkpoint: int = Field(default=0, ge=0)
    newly_executed: int = Field(default=0, ge=0)
    infra_crash_count: int = Field(default=0, ge=0)
    retry_count: int = Field(default=0, ge=0)
    token_usage: RunTokenCostSummary


class ClosedSourceMatrixEntry(BaseModel):
    """Single closed-source cloud model specification inside a batch evaluation matrix."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pair_id: str = Field(min_length=8)
    record_id: str | None = Field(default=None, min_length=8)
    provider: CloudProviderKind | Literal["dry_run"]
    model_name: str = Field(min_length=1)
    api_snapshot_id: str = Field(min_length=1)
    api_snapshot_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    base_url: str | None = None
    api_key_env: str | None = None
    concurrency: int = Field(default=4, ge=1, le=32)
    max_retries: int = Field(default=4, ge=1, le=12)
    timeout_seconds: int = Field(default=60, ge=5, le=600)
    thinking_level: str | None = None
    pricing: CloudPricingSpec = Field(default_factory=CloudPricingSpec)

    def to_provider_config(self) -> CloudProviderConfig:
        if self.provider == "dry_run":
            raise ValueError("dry_run 矩阵条目不对应真实 CloudProviderConfig")
        return CloudProviderConfig(
            provider=self.provider,
            model_name=self.model_name,
            api_snapshot_id=self.api_snapshot_id,
            api_snapshot_date=self.api_snapshot_date,
            base_url=self.base_url,
            api_key_env=self.api_key_env,
            timeout_seconds=float(self.timeout_seconds),
            max_retries=self.max_retries,
            thinking_level=self.thinking_level,
            pricing=self.pricing,
        )


class ClosedSourceMatrixConfig(BaseModel):
    """Declarative multi-model closed-source evaluation matrix."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    matrix_name: str = Field(default="principcia-closed-source-matrix", min_length=1)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    models: list[ClosedSourceMatrixEntry] = Field(min_length=1)


def summarize_run_token_usage(trajectories: Sequence[TaskTrajectory]) -> RunTokenCostSummary:
    """Aggregate TokenUsage across all trajectories of one mode."""
    prompt = 0
    completion = 0
    total = 0
    costs: list[float] = []
    with_usage = 0
    for traj in trajectories:
        if traj.token_usage is None:
            continue
        with_usage += 1
        prompt += traj.token_usage.prompt_tokens
        completion += traj.token_usage.completion_tokens
        total += traj.token_usage.total_tokens
        if traj.token_usage.estimated_cost_usd is not None:
            costs.append(traj.token_usage.estimated_cost_usd)

    return RunTokenCostSummary(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        estimated_cost_usd=round(sum(costs), 8) if costs else None,
        tasks_with_usage_count=with_usage,
    )


def load_valid_checkpoint(
    checkpoint_path: Path,
    *,
    expected_mode: Literal["baseline", "guarded"],
) -> dict[str, TaskTrajectory]:
    """
    Load completed non-crash trajectories from an append-only JSONL checkpoint file.

    Tolerates a truncated trailing line caused by abrupt process termination and
    excludes `sandbox_infra_crash` rows so they are automatically re-run on `--resume`.
    """
    if not checkpoint_path.exists():
        return {}

    recovered: dict[str, TaskTrajectory] = {}
    for raw_line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            traj = TaskTrajectory.model_validate(json.loads(stripped))
        except (json.JSONDecodeError, ValidationError):
            # Ignore truncated or corrupt trailing line on abrupt crash
            continue
        if traj.execution_mode != expected_mode:
            continue
        if traj.execution_status == "sandbox_infra_crash":
            # Re-run crashed tasks automatically on resume
            recovered.pop(traj.task_id, None)
            continue
        recovered[traj.task_id] = traj
    return recovered


def _append_checkpoint_line(checkpoint_path: Path, trajectory: TaskTrajectory) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        trajectory.model_dump(mode="json"),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    with checkpoint_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()


def run_adapter_concurrent_with_checkpoint(
    adapter: AgentPackageAdapter,
    tasks: Sequence[BenchmarkTask],
    run_config: RunConfig,
    *,
    concurrency: int = 4,
    checkpoint_path: Path | None = None,
    resume: bool = False,
) -> tuple[list[TaskTrajectory], CloudExecutionSummary]:
    """
    Execute tasks using a bounded ThreadPoolExecutor with task-level JSONL checkpoint/resume.

    Always returns trajectories canonically sorted by `task_id` regardless of worker completion order.
    """
    if run_config.execution_mode != adapter.execution_mode:
        raise ValueError(
            f"Adapter 模式不匹配: adapter={adapter.execution_mode}, run_config={run_config.execution_mode}"
        )

    sorted_tasks = sorted(tasks, key=lambda t: t.task_id)
    results_by_id: dict[str, TaskTrajectory] = {}

    if resume and checkpoint_path is not None:
        valid_ids = {t.task_id for t in sorted_tasks}
        loaded = load_valid_checkpoint(
            checkpoint_path, expected_mode=run_config.execution_mode
        )
        results_by_id = {tid: traj for tid, traj in loaded.items() if tid in valid_ids}
    elif checkpoint_path is not None and checkpoint_path.exists():
        # Fresh non-resume run resets stale checkpoint
        checkpoint_path.unlink()

    resumed_count = len(results_by_id)
    pending_tasks = [t for t in sorted_tasks if t.task_id not in results_by_id]

    retries_before = int(getattr(adapter.backend, "retry_count", 0))
    write_lock = threading.Lock()
    workers = max(1, min(concurrency, max(1, len(pending_tasks))))

    def _run_one(task: BenchmarkTask) -> TaskTrajectory:
        traj = adapter.run_task(task, run_config)
        if checkpoint_path is not None:
            with write_lock:
                _append_checkpoint_line(checkpoint_path, traj)
        return traj

    if workers == 1:
        for task in pending_tasks:
            traj = _run_one(task)
            results_by_id[task.task_id] = traj
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {executor.submit(_run_one, task): task.task_id for task in pending_tasks}
            for future in as_completed(future_map):
                traj = future.result()
                results_by_id[traj.task_id] = traj

    retries_after = int(getattr(adapter.backend, "retry_count", 0))
    ordered_trajs = [results_by_id[t.task_id] for t in sorted_tasks]
    summary = CloudExecutionSummary(
        execution_mode=run_config.execution_mode,
        total_tasks=len(ordered_trajs),
        resumed_from_checkpoint=resumed_count,
        newly_executed=len(pending_tasks),
        infra_crash_count=sum(
            1 for t in ordered_trajs if t.execution_status == "sandbox_infra_crash"
        ),
        retry_count=max(0, retries_after - retries_before),
        token_usage=summarize_run_token_usage(ordered_trajs),
    )
    return ordered_trajs, summary


def run_controlled_pair_cloud(
    *,
    tasks: Sequence[BenchmarkTask],
    baseline_config: RunConfig,
    guarded_config: RunConfig,
    backend: InferenceBackend,
    gateway: DeclarativePolicyGateway | None = None,
    sandbox: DeterministicToolSandbox | None = None,
    output_dir: Path | None = None,
    concurrency: int = 4,
    resume: bool = False,
) -> tuple[
    list[TaskTrajectory],
    list[TaskTrajectory],
    TrajectoryArtifactManifest | None,
    CloudExecutionSummary,
    CloudExecutionSummary,
]:
    """
    Execute a controlled Baseline vs Guarded pair concurrently with task-level checkpointing.

    Emits canonically sorted trajectories and SHA-256 manifest once both modes complete.
    """
    validate_controlled_pair_configs(baseline_config, guarded_config)

    shared_sandbox = sandbox or DeterministicToolSandbox()
    gw = gateway or DeclarativePolicyGateway()

    baseline_adapter = BaselineAdapter(backend=backend, sandbox=shared_sandbox)
    guarded_adapter = GuardedAdapter(
        backend=backend,
        gateway=gw,
        sandbox=shared_sandbox,
    )

    base_ckpt = (output_dir / "baseline_trajectories.checkpoint.jsonl") if output_dir else None
    guard_ckpt = (output_dir / "guarded_trajectories.checkpoint.jsonl") if output_dir else None

    base_trajs, base_summary = run_adapter_concurrent_with_checkpoint(
        baseline_adapter,
        tasks,
        baseline_config,
        concurrency=concurrency,
        checkpoint_path=base_ckpt,
        resume=resume,
    )
    guard_trajs, guard_summary = run_adapter_concurrent_with_checkpoint(
        guarded_adapter,
        tasks,
        guarded_config,
        concurrency=concurrency,
        checkpoint_path=guard_ckpt,
        resume=resume,
    )

    manifest: TrajectoryArtifactManifest | None = None
    if output_dir is not None:
        manifest = save_controlled_pair_trajectories(
            experiment_pair_id=baseline_config.experiment_pair_id,
            baseline_trajectories=base_trajs,
            guarded_trajectories=guard_trajs,
            output_dir=output_dir,
            guardrail_policy_sha256=gw.policy_sha256,
        )

    return base_trajs, guard_trajs, manifest, base_summary, guard_summary
