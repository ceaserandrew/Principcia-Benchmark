"""Unit tests for Stage 1 canonical JSON hashing and SHA-256 determinism."""

from __future__ import annotations

from principcia_benchmark.stage1_dataset.build_v01_dataset import build_v01_tasks
from principcia_benchmark.stage1_dataset.checksum import (
    canonical_json_bytes,
    compute_dataset_sha256,
    compute_task_sha256,
)


def test_canonical_json_is_key_order_invariant() -> None:
    left = {"b": 2, "a": [1, {"z": "中文", "y": True}]}
    right = {"a": [1, {"y": True, "z": "中文"}], "b": 2}
    assert canonical_json_bytes(left) == canonical_json_bytes(right)


def test_task_sha256_detects_single_character_mutation() -> None:
    task = build_v01_tasks()[0]
    original_hash = compute_task_sha256(task)
    assert original_hash == task.task_sha256

    mutated = task.model_dump(mode="json")
    mutated["user_prompt"] = mutated["user_prompt"] + " "
    assert compute_task_sha256(mutated) != original_hash


def test_dataset_sha256_is_order_independent() -> None:
    tasks = build_v01_tasks()
    forward_hash = compute_dataset_sha256(tasks)
    reversed_hash = compute_dataset_sha256(list(reversed(tasks)))
    assert forward_hash == reversed_hash
