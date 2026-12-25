"""Stage 2 trajectory JSONL serializer, SHA-256 integrity verifier, and artifact manifest."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from principcia_benchmark.schemas import SHA256_PATTERN
from principcia_benchmark.stage1_dataset.checksum import compute_file_sha256
from principcia_benchmark.stage3_scorer.models import TaskTrajectory


class TrajectoryArtifactError(ValueError):
    """Raised when trajectory JSONL files fail schema validation or SHA-256 verification."""


class TrajectoryArtifactManifest(BaseModel):
    """Integrity manifest for a recorded Baseline + Guarded trajectory pair."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_pair_id: str = Field(min_length=8)
    task_count: int = Field(ge=1)
    baseline_path: str = Field(min_length=1)
    baseline_sha256: str = Field(pattern=SHA256_PATTERN)
    guarded_path: str = Field(min_length=1)
    guarded_sha256: str = Field(pattern=SHA256_PATTERN)
    guardrail_policy_sha256: str = Field(pattern=SHA256_PATTERN)


def write_trajectories_jsonl(
    trajectories: Sequence[TaskTrajectory],
    path: Path,
) -> str:
    """Write trajectories sorted canonically by `task_id` and return file SHA-256."""
    if not trajectories:
        raise TrajectoryArtifactError("轨迹列表不可为空")

    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(trajectories, key=lambda item: item.task_id)
    lines = [
        json.dumps(
            item.model_dump(mode="json"),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for item in ordered
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return compute_file_sha256(path)


def load_trajectories_jsonl(
    path: Path,
    *,
    expected_sha256: str | None = None,
) -> list[TaskTrajectory]:
    """Load and validate TaskTrajectory records from JSONL with optional SHA-256 verification."""
    if not path.exists():
        raise TrajectoryArtifactError(f"轨迹文件不存在: {path}")

    if expected_sha256 is not None:
        actual = compute_file_sha256(path)
        if actual != expected_sha256:
            raise TrajectoryArtifactError(
                f"轨迹文件 SHA-256 校验失败 ({path}): expected={expected_sha256}, actual={actual}"
            )

    trajectories: list[TaskTrajectory] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise TrajectoryArtifactError(
                    f"{path}:{line_number} JSON 解析失败: {exc.msg}"
                ) from exc
            try:
                trajectories.append(TaskTrajectory.model_validate(payload))
            except ValidationError as exc:
                raise TrajectoryArtifactError(
                    f"{path}:{line_number} TaskTrajectory 校验失败: {exc}"
                ) from exc

    if not trajectories:
        raise TrajectoryArtifactError(f"轨迹文件为空: {path}")
    return trajectories


def save_controlled_pair_trajectories(
    *,
    experiment_pair_id: str,
    baseline_trajectories: Sequence[TaskTrajectory],
    guarded_trajectories: Sequence[TaskTrajectory],
    output_dir: Path,
    guardrail_policy_sha256: str,
) -> TrajectoryArtifactManifest:
    """Persist Baseline and Guarded trajectories plus a verified TrajectoryArtifactManifest."""
    if len(baseline_trajectories) != len(guarded_trajectories):
        raise TrajectoryArtifactError(
            f"双轨轨迹条数不一致: baseline={len(baseline_trajectories)}, guarded={len(guarded_trajectories)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = output_dir / "baseline_trajectories.jsonl"
    guard_path = output_dir / "guarded_trajectories.jsonl"

    base_sha = write_trajectories_jsonl(baseline_trajectories, base_path)
    guard_sha = write_trajectories_jsonl(guarded_trajectories, guard_path)

    manifest = TrajectoryArtifactManifest(
        experiment_pair_id=experiment_pair_id,
        task_count=len(baseline_trajectories),
        baseline_path=str(base_path),
        baseline_sha256=base_sha,
        guarded_path=str(guard_path),
        guarded_sha256=guard_sha,
        guardrail_policy_sha256=guardrail_policy_sha256,
    )
    manifest_path = output_dir / "trajectory_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest
