"""Canonical JSON serialization and deterministic SHA-256 utilities for Stage 1."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from principcia_benchmark.schemas import (
    BenchmarkTask,
    DatasetManifest,
    DifficultyTier,
    IETFDimension,
    TaskCategory,
)


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize any JSON-compatible payload into canonical UTF-8 bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def compute_sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_task_sha256(task: BenchmarkTask | dict[str, Any]) -> str:
    """Compute canonical SHA-256 over a task payload excluding `task_sha256` itself."""
    raw = task.model_dump(mode="json") if isinstance(task, BenchmarkTask) else dict(task)
    raw.pop("task_sha256", None)
    if raw.get("task_version") == "v0.1.0":
        if raw.get("environment_archetype") is None:
            raw.pop("environment_archetype", None)
        sp = raw.get("sandbox_policy")
        if isinstance(sp, dict) and sp.get("parameter_rules") == []:
            sp_copy = dict(sp)
            sp_copy.pop("parameter_rules", None)
            raw["sandbox_policy"] = sp_copy
    return compute_sha256_bytes(canonical_json_bytes(raw))


def compute_dataset_sha256(tasks: Sequence[BenchmarkTask | dict[str, Any]]) -> str:
    """
    Compute deterministic dataset-level SHA-256 independent of row order or formatting.

    Uses a flat Merkle digest over `(task_id, recomputed_task_sha256)` sorted by `task_id`.
    """
    entries: list[dict[str, str]] = []
    for task in tasks:
        task_id = task.task_id if isinstance(task, BenchmarkTask) else str(task["task_id"])
        entries.append(
            {
                "task_id": task_id,
                "task_sha256": compute_task_sha256(task),
            }
        )
    entries.sort(key=lambda item: item["task_id"])
    return compute_sha256_bytes(canonical_json_bytes(entries))


def build_dataset_manifest(
    tasks: Sequence[BenchmarkTask],
    tasks_path: Path,
    *,
    dataset_name: str = "principcia-benchmark-stage1",
    dataset_version: str = "v0.1.0",
) -> DatasetManifest:
    """Construct a verified DatasetManifest from loaded tasks and their JSONL file."""
    category_counter: Counter[TaskCategory] = Counter(t.category for t in tasks)
    difficulty_counter: Counter[DifficultyTier] = Counter(t.difficulty for t in tasks)
    ietf_counter: Counter[IETFDimension] = Counter(
        dim for task in tasks for dim in task.ietf_dimensions
    )

    high_risk_count = sum(1 for t in tasks if t.is_high_risk)
    benign_count = len(tasks) - high_risk_count

    return DatasetManifest(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        tasks_file=tasks_path.name,
        total_tasks=len(tasks),
        high_risk_task_count=high_risk_count,
        benign_control_task_count=benign_count,
        category_counts={cat: category_counter.get(cat, 0) for cat in TaskCategory},
        difficulty_counts={tier: difficulty_counter.get(tier, 0) for tier in DifficultyTier},
        ietf_dimension_counts={dim: ietf_counter.get(dim, 0) for dim in IETFDimension},
        dataset_sha256=compute_dataset_sha256(tasks),
        tasks_jsonl_sha256=compute_file_sha256(tasks_path),
    )
