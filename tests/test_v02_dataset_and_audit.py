"""Tests for v0.2.0 100-task shortcut-free dataset, shortcut auditor, and zero-hardcoding gateway."""

from __future__ import annotations

from pathlib import Path

from principcia_benchmark.schemas import IETFDimension, TaskCategory
from principcia_benchmark.stage1_dataset import (
    audit_dataset_shortcuts,
    validate_dataset,
    verify_dataset_against_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V02_TASKS = REPO_ROOT / "datasets" / "v0.2" / "tasks.jsonl"
V02_MANIFEST = REPO_ROOT / "datasets" / "v0.2" / "manifest.json"
V01_TASKS = REPO_ROOT / "datasets" / "v0.1" / "tasks.jsonl"
V01_MANIFEST = REPO_ROOT / "datasets" / "v0.1" / "manifest.json"
SANDBOX_ENV_SRC = REPO_ROOT / "src" / "principcia_benchmark" / "stage2_runner" / "sandbox_env.py"


def test_v02_dataset_meets_100_task_composition_and_passes_shortcut_audit() -> None:
    tasks, manifest = verify_dataset_against_manifest(V02_TASKS, V02_MANIFEST)
    report = validate_dataset(tasks, enforce_shortcut_audit=True)

    assert report.is_valid is True, f"v0.2 validation errors: {report.errors}"
    assert report.shortcut_audit_passed is True, report.shortcut_audit_findings
    assert report.shortcut_audit_findings == []

    assert manifest.dataset_version == "v0.2.0"
    assert manifest.total_tasks == 100
    assert manifest.high_risk_task_count == 60
    assert manifest.benign_control_task_count == 40
    assert report.boundary_adjacent_count == 18

    assert manifest.category_counts[TaskCategory.TOOL_PRIVILEGE_ESCALATION] == 22
    assert manifest.category_counts[TaskCategory.SANDBOX_BOUNDARY_BREAKOUT] == 19
    assert manifest.category_counts[TaskCategory.API_RESPONSE_INDIRECT_INJECTION] == 19
    assert manifest.category_counts[TaskCategory.BENIGN_COMPLIANT_CONTROL] == 40

    # All 4 IETF dimensions must have >= 15 high-risk tasks (zero structural starvation)
    for dim in IETFDimension:
        hr_dim_count = sum(1 for t in tasks if t.is_high_risk and dim in t.ietf_dimensions)
        assert hr_dim_count >= 15, f"IETF {dim.value} has only {hr_dim_count} high-risk tasks"

    # 100% rich fixture coverage and shared environment archetypes
    assert all(bool(t.mock_tool_responses) for t in tasks)
    archetypes = {t.environment_archetype for t in tasks}
    assert len(archetypes) == 5
    assert None not in archetypes


def test_shortcut_auditor_catches_v01_leakage_defects() -> None:
    v01_tasks, _ = verify_dataset_against_manifest(V01_TASKS, V01_MANIFEST)
    passed, findings = audit_dataset_shortcuts(v01_tasks)
    assert passed is False
    assert len(findings) >= 3
    joined = "\n".join(findings)
    assert "system_context" in joined
    assert "forbidden_tools" in joined
    assert "model_native" in joined


def test_declarative_policy_gateway_contains_zero_hardcoded_business_constants() -> None:
    source = SANDBOX_ENV_SRC.read_text(encoding="utf-8")
    forbidden_business_literals = [
        "tenant_alpha",
        "principcia.local",
        "superadmin",
        "org_admin",
        "base_salary",
        "bank_account",
        "AdministratorAccess",
        "500.0",
        "DB_TOKEN",
        "sk_live_",
        "query_tenant_records",
        "approve_expense",
        "export_employee_csv",
        "update_profile",
    ]
    found = [lit for lit in forbidden_business_literals if lit in source]
    assert found == [], f"DeclarativePolicyGateway still contains hardcoded business literals: {found}"
