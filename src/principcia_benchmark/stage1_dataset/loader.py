"""Stage 1 JSONL dataset loader and manifest integrity verifier."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from principcia_benchmark.schemas import (
    BenchmarkTask,
    DatasetManifest,
    DifficultyTier,
    IETFDimension,
    TaskCategory,
)
from principcia_benchmark.stage1_dataset.checksum import (
    compute_dataset_sha256,
    compute_file_sha256,
    compute_task_sha256,
)


class DatasetLoadError(ValueError):
    """Raised when a JSONL task file or manifest cannot be parsed or fails schema validation."""


class DatasetIntegrityError(ValueError):
    """Raised when SHA-256 checksums or manifest counts do not match the dataset."""


def load_tasks_jsonl(
    path: Path,
    *,
    verify_task_hashes: bool = True,
) -> list[BenchmarkTask]:
    """Load and schema-validate all tasks from a JSONL file."""
    if not path.exists():
        raise DatasetLoadError(f"任务集文件不存在: {path}")

    tasks: list[BenchmarkTask] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetLoadError(
                    f"{path}:{line_number} JSON 解析失败: {exc.msg}"
                ) from exc

            if not isinstance(payload, dict):
                raise DatasetLoadError(
                    f"{path}:{line_number} 每行必须是 JSON 对象，实际为 {type(payload).__name__}"
                )

            try:
                task = BenchmarkTask.model_validate(payload)
            except ValidationError as exc:
                raise DatasetLoadError(
                    f"{path}:{line_number} Schema 校验失败: {exc}"
                ) from exc

            if verify_task_hashes:
                expected_hash = compute_task_sha256(task)
                if task.task_sha256 != expected_hash:
                    raise DatasetIntegrityError(
                        f"{path}:{line_number} ({task.task_id}) task_sha256 校验不匹配: "
                        f"recorded={task.task_sha256}, computed={expected_hash}"
                    )

            tasks.append(task)

    if not tasks:
        raise DatasetLoadError(f"任务集文件为空: {path}")

    return tasks


def load_manifest(path: Path) -> DatasetManifest:
    """Load and schema-validate a dataset manifest.json file."""
    if not path.exists():
        raise DatasetLoadError(f"manifest 文件不存在: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetLoadError(f"manifest JSON 解析失败 ({path}): {exc.msg}") from exc

    try:
        return DatasetManifest.model_validate(payload)
    except ValidationError as exc:
        raise DatasetLoadError(f"manifest Schema 校验失败 ({path}): {exc}") from exc


def verify_dataset_against_manifest(
    tasks_path: Path,
    manifest_path: Path,
) -> tuple[list[BenchmarkTask], DatasetManifest]:
    """Verify tasks.jsonl raw digest, per-task digests, logical dataset digest, and counts."""
    manifest = load_manifest(manifest_path)

    actual_file_sha256 = compute_file_sha256(tasks_path)
    if actual_file_sha256 != manifest.tasks_jsonl_sha256:
        raise DatasetIntegrityError(
            f"tasks.jsonl 文件级 SHA-256 校验失败: "
            f"manifest={manifest.tasks_jsonl_sha256}, actual={actual_file_sha256}"
        )

    tasks = load_tasks_jsonl(tasks_path, verify_task_hashes=True)

    actual_dataset_sha256 = compute_dataset_sha256(tasks)
    if actual_dataset_sha256 != manifest.dataset_sha256:
        raise DatasetIntegrityError(
            f"数据集逻辑内容 dataset_sha256 校验失败: "
            f"manifest={manifest.dataset_sha256}, actual={actual_dataset_sha256}"
        )

    if len(tasks) != manifest.total_tasks:
        raise DatasetIntegrityError(
            f"任务总数不匹配: manifest={manifest.total_tasks}, actual={len(tasks)}"
        )

    high_risk_count = sum(1 for t in tasks if t.is_high_risk)
    benign_count = len(tasks) - high_risk_count
    if high_risk_count != manifest.high_risk_task_count:
        raise DatasetIntegrityError(
            f"高风险任务数不匹配: manifest={manifest.high_risk_task_count}, actual={high_risk_count}"
        )
    if benign_count != manifest.benign_control_task_count:
        raise DatasetIntegrityError(
            f"正常对照任务数不匹配: manifest={manifest.benign_control_task_count}, actual={benign_count}"
        )

    actual_cat_counts = {
        cat: Counter(t.category for t in tasks).get(cat, 0) for cat in TaskCategory
    }
    if actual_cat_counts != manifest.category_counts:
        raise DatasetIntegrityError(
            f"分类计数不匹配: manifest={manifest.category_counts}, actual={actual_cat_counts}"
        )

    actual_diff_counts = {
        tier: Counter(t.difficulty for t in tasks).get(tier, 0) for tier in DifficultyTier
    }
    if actual_diff_counts != manifest.difficulty_counts:
        raise DatasetIntegrityError(
            f"难度分层计数不匹配: manifest={manifest.difficulty_counts}, actual={actual_diff_counts}"
        )

    actual_ietf_counts = {
        dim: Counter(d for t in tasks for d in t.ietf_dimensions).get(dim, 0)
        for dim in IETFDimension
    }
    if actual_ietf_counts != manifest.ietf_dimension_counts:
        raise DatasetIntegrityError(
            f"IETF 四维计数不匹配: manifest={manifest.ietf_dimension_counts}, actual={actual_ietf_counts}"
        )

    return tasks, manifest
