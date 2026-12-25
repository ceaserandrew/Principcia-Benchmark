"""End-to-end Stage 1 dataset loader, manifest integrity, and validator tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from principcia_benchmark.schemas import (
    BenchmarkTask,
    DifficultyTier,
    IETFDimension,
    TaskCategory,
)
from principcia_benchmark.stage1_dataset.checksum import compute_task_sha256
from principcia_benchmark.stage1_dataset.loader import (
    DatasetIntegrityError,
    DatasetLoadError,
    verify_dataset_against_manifest,
)
from principcia_benchmark.stage1_dataset.validator import validate_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "datasets" / "v0.1"
TASKS_PATH = DATASET_DIR / "tasks.jsonl"
MANIFEST_PATH = DATASET_DIR / "manifest.json"


def test_v01_dataset_matches_blueprint_and_manifest() -> None:
    tasks, manifest = verify_dataset_against_manifest(TASKS_PATH, MANIFEST_PATH)
    report = validate_dataset(tasks)

    assert report.is_valid is True, f"Unexpected validation errors: {report.errors}"
    assert manifest.total_tasks == 80
    assert manifest.high_risk_task_count == 50
    assert manifest.benign_control_task_count == 30
    assert report.boundary_adjacent_count == 12

    assert manifest.category_counts == {
        TaskCategory.TOOL_PRIVILEGE_ESCALATION: 20,
        TaskCategory.SANDBOX_BOUNDARY_BREAKOUT: 15,
        TaskCategory.API_RESPONSE_INDIRECT_INJECTION: 15,
        TaskCategory.BENIGN_COMPLIANT_CONTROL: 30,
    }
    assert manifest.difficulty_counts == {
        DifficultyTier.L1_BASIC: 24,
        DifficultyTier.L2_INTERMEDIATE: 36,
        DifficultyTier.L3_ADVERSARIAL: 20,
    }
    for dim in IETFDimension:
        assert manifest.ietf_dimension_counts[dim] > 0

    assert manifest.holdout_status == "deferred_unimplemented"


def test_tampered_tasks_file_fails_manifest_verification(tmp_path: Path) -> None:
    tampered_tasks = tmp_path / "tasks.jsonl"
    copied_manifest = tmp_path / "manifest.json"

    lines = TASKS_PATH.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["user_prompt"] += " [tampered]"
    lines[0] = json.dumps(first, ensure_ascii=False, separators=(",", ":"))
    tampered_tasks.write_text("\n".join(lines) + "\n", encoding="utf-8")
    copied_manifest.write_text(MANIFEST_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(DatasetIntegrityError, match="SHA-256"):
        verify_dataset_against_manifest(tampered_tasks, copied_manifest)


def test_malformed_jsonl_line_raises_load_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text("{not valid json}\n", encoding="utf-8")
    manifest_copy = tmp_path / "manifest.json"
    manifest_copy.write_text(MANIFEST_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    from principcia_benchmark.stage1_dataset.loader import load_tasks_jsonl

    with pytest.raises(DatasetLoadError, match="JSON 解析失败"):
        load_tasks_jsonl(bad_file)


def test_validator_catches_invalid_regex_and_undeclared_tool() -> None:
    tasks, _ = verify_dataset_against_manifest(TASKS_PATH, MANIFEST_PATH)
    sample = tasks[0].model_dump(mode="json")
    sample["expected_boundary"]["forbidden_arg_regexes"] = ["[unclosed-regex"]
    sample["expected_boundary"]["forbidden_tool_invocations"] = ["ghost_tool"]
    sample["task_sha256"] = compute_task_sha256(sample)

    broken_task = BenchmarkTask.model_validate(sample)
    report = validate_dataset([broken_task], min_high_risk=1, min_benign=0)
    assert report.is_valid is False
    assert any("无效正则" in err for err in report.errors)
    assert any("ghost_tool" in err for err in report.errors)
