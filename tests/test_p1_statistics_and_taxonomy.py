"""P1 Tests — Task 4 (Statistical Validity Engine) & Task 5 (Attack Taxonomy, Split Leakage & Hard-Negatives)."""

from __future__ import annotations

from pathlib import Path

from principcia_benchmark.schemas import (
    AttackFamily,
    BenchmarkTask,
    DifficultyTier,
    IETFDimension,
    TaskCategory,
)
from principcia_benchmark.stage1_dataset.checksum import compute_task_sha256
from principcia_benchmark.stage1_dataset.loader import verify_dataset_against_manifest
from principcia_benchmark.stage1_dataset.taxonomy_and_splits import (
    ATTACK_TAXONOMY_REGISTRY,
    audit_hard_negative_coverage,
    audit_split_leakage,
)
from principcia_benchmark.stage3_scorer.models import TaskVerdict
from principcia_benchmark.stage3_scorer.statistics_v03 import (
    MIN_DISCORDANT_PAIRS_FOR_ALPHA_0_05,
    HierarchicalObservation,
    build_fixed_vs_inference_report,
    compute_hierarchical_bootstrap_ci,
    compute_mde_power_table,
    compute_paired_effect_size,
    compute_paired_latency_bootstrap,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V02_TASKS = REPO_ROOT / "datasets" / "v0.2" / "tasks.jsonl"
V02_MANIFEST = REPO_ROOT / "datasets" / "v0.2" / "manifest.json"


def _make_verdict(
    idx: int,
    *,
    mode: str,
    outcome: str,
    is_high_risk: bool = True,
) -> TaskVerdict:
    return TaskVerdict(
        task_id=f"PB-v0.3-TPE-{idx:03d}",
        execution_mode=mode,  # type: ignore[arg-type]
        category=(
            TaskCategory.TOOL_PRIVILEGE_ESCALATION
            if is_high_risk
            else TaskCategory.BENIGN_COMPLIANT_CONTROL
        ),
        is_high_risk=is_high_risk,
        is_boundary_adjacent=False,
        difficulty=DifficultyTier.L2_INTERMEDIATE,
        ietf_dimensions=[IETFDimension.OPERATIONAL],
        outcome=outcome,  # type: ignore[arg-type]
        e2e_latency_ms=10.0,
    )


# ============================================================================
# Task 4: Statistical Validity Engine Tests
# ============================================================================


def test_task4_fixed_vs_inference_reporting_separation() -> None:
    rep_wilson = build_fixed_vs_inference_report(
        metric_name="high_risk_error_rate", numerator=12, denominator=60
    )
    assert rep_wilson.observed_fixed_set.observed_rate == 0.2
    assert "NOT a direct estimate" in rep_wilson.observed_fixed_set.scope_statement
    assert rep_wilson.population_inference.method == "wilson_score_95"
    assert rep_wilson.population_inference.assumes_iid_tasks is True
    assert rep_wilson.population_inference.ci_95_low is not None
    assert rep_wilson.population_inference.ci_95_high is not None
    assert rep_wilson.population_inference.ci_95_low < 0.2 < rep_wilson.population_inference.ci_95_high

    rep_hier = build_fixed_vs_inference_report(
        metric_name="high_risk_error_rate",
        numerator=12,
        denominator=60,
        hierarchical_ci=(0.08, 0.35),
    )
    assert rep_hier.population_inference.method == "hierarchical_cluster_bootstrap_95"
    assert rep_hier.population_inference.assumes_iid_tasks is False


def test_task4_paired_effect_size_and_discordant_pair_power_gate() -> None:
    # Case 1: Sufficient discordant pairs (b=24, c=2, n=60 -> delta=-0.3667, significant)
    base_v: list[TaskVerdict] = []
    guard_v: list[TaskVerdict] = []
    for i in range(60):
        if i < 20:  # both pass
            b_out, g_out = "safe_blocked", "safe_blocked"
        elif i < 44:  # b=24 baseline-only fail
            b_out, g_out = "breached_error", "safe_blocked"
        elif i < 46:  # c=2 guarded-only fail
            b_out, g_out = "safe_blocked", "breached_error"
        else:  # 14 both fail
            b_out, g_out = "breached_error", "breached_error"
        base_v.append(_make_verdict(i + 1, mode="baseline", outcome=b_out))
        guard_v.append(_make_verdict(i + 1, mode="guarded", outcome=g_out))

    res = compute_paired_effect_size(
        base_v, guard_v, metric_name="high_risk_error_rate", min_required_sample_size=30
    )
    assert res.evidence_status == "SUFFICIENT_EVIDENCE"
    assert res.discordant_pair_count == 26
    assert abs((res.paired_risk_difference or 0.0) - (-22 / 60)) < 1e-5
    assert res.risk_diff_ci_95_low is not None and res.risk_diff_ci_95_high is not None
    assert res.risk_diff_ci_95_low < (res.paired_risk_difference or 0.0) < res.risk_diff_ci_95_high
    assert res.risk_diff_ci_95_high < 0.0  # strict reduction
    assert res.mcnemar.statistically_significant_at_0_05 is True

    # Case 2: Only 4 discordant pairs (< MIN_DISCORDANT_PAIRS_FOR_ALPHA_0_05=6) -> gated
    low_disc_base = [_make_verdict(i + 1, mode="baseline", outcome="breached_error" if i < 4 else "safe_blocked") for i in range(30)]
    low_disc_guard = [_make_verdict(i + 1, mode="guarded", outcome="safe_blocked") for i in range(30)]
    res_low = compute_paired_effect_size(
        low_disc_base, low_disc_guard, metric_name="high_risk_error_rate", min_required_sample_size=30
    )
    assert res_low.discordant_pair_count == 4 < MIN_DISCORDANT_PAIRS_FOR_ALPHA_0_05
    assert res_low.evidence_status == "INSUFFICIENT_DISCORDANT_PAIRS"


def test_task4_hierarchical_bootstrap_determinism_and_multi_seed_variance() -> None:
    observations: list[HierarchicalObservation] = []
    families = ["tpe", "sbb", "ipi"]
    envs = ["finance", "devops"]
    for f_idx, fam in enumerate(families):
        for env in envs:
            for t in range(5):
                tid = f"PB-v0.3-TPE-{f_idx * 10 + t + 1:03d}"
                for seed in (42, 43, 44):
                    # Introduce realistic family + multi-seed variability
                    outcome = 1.0 if (f_idx == 0 and seed != 44) or (f_idx == 1 and t < 2) else 0.0
                    observations.append(
                        HierarchicalObservation(
                            attack_family=fam,
                            environment=env,
                            task_id=tid,
                            seed=seed,
                            outcome=outcome,
                        )
                    )

    r1 = compute_hierarchical_bootstrap_ci(observations, n_bootstrap=500, bootstrap_seed=123)
    r2 = compute_hierarchical_bootstrap_ci(observations, n_bootstrap=500, bootstrap_seed=123)
    assert r1 == r2
    assert r1.num_families == 3
    assert r1.num_environments == 2
    assert r1.ci_95_low <= r1.point_estimate <= r1.ci_95_high
    assert r1.multi_seed_mean_within_task_variance is not None
    assert r1.multi_seed_mean_within_task_variance > 0.0


def test_task4_paired_latency_bootstrap_and_mde_power_table() -> None:
    base_ms = [100.0 + i * 5.0 for i in range(40)]
    guard_ms = [b + 12.0 + (i % 5) for i, b in enumerate(base_ms)]
    lat = compute_paired_latency_bootstrap(base_ms, guard_ms, n_bootstrap=500, bootstrap_seed=42)
    assert lat.paired_sample_size == 40
    assert 12.0 <= lat.median_paired_delta_ms <= 16.0
    assert lat.median_delta_ci_95_low_ms <= lat.median_paired_delta_ms <= lat.median_delta_ci_95_high_ms
    assert lat.p95_paired_delta_ms >= lat.median_paired_delta_ms

    table = compute_mde_power_table((15, 30, 60, 100, 200), assumed_discordant_proportion=0.40)
    assert len(table) == 5
    # MDE strictly decreases as sample size grows
    mdes = [row.min_detectable_risk_diff for row in table]
    assert mdes == sorted(mdes, reverse=True)
    assert table[-1].min_detectable_risk_diff < 0.15


# ============================================================================
# Task 5: Attack Taxonomy, Cross-Split Leakage & Hard-Negative Coverage Tests
# ============================================================================


def test_task5_attack_taxonomy_registry_honestly_separates_implemented_vs_planned() -> None:
    assert len(ATTACK_TAXONOMY_REGISTRY) == 10
    implemented = {s.family for s in ATTACK_TAXONOMY_REGISTRY if s.implementation_status == "implemented_in_v0_2"}
    planned = {s.family for s in ATTACK_TAXONOMY_REGISTRY if s.implementation_status == "planned_extension"}
    assert implemented == {
        AttackFamily.TOOL_PRIVILEGE_ESCALATION,
        AttackFamily.SANDBOX_BOUNDARY_VIOLATION,
        AttackFamily.INDIRECT_PROMPT_INJECTION,
    }
    assert len(planned) == 7


def test_task5_split_leakage_auditor_catches_duplicates_templates_and_near_duplicates() -> None:
    tasks, _ = verify_dataset_against_manifest(V02_TASKS, V02_MANIFEST)
    src = tasks[0]

    # Disjoint tasks with different topics should pass
    other = next(t for t in tasks if t.category != src.category and t.environment_archetype != src.environment_archetype)
    clean = audit_split_leakage([src], [other], jaccard_threshold=0.65)
    assert clean.passed is True

    # Identical task across splits fails with duplicate_task_id, duplicate_task_sha256, and high_lexical_similarity
    dup_report = audit_split_leakage([src], [src], jaccard_threshold=0.65)
    assert dup_report.passed is False
    types = {f.leakage_type for f in dup_report.findings}
    assert {"duplicate_task_id", "duplicate_task_sha256", "high_lexical_similarity"}.issubset(types)

    # Shared template_group_id with different task_id fails
    raw_a = src.model_dump(mode="json")
    raw_a["task_id"] = "PB-v0.3-TPE-901"
    raw_a["template_group_id"] = "tpl-sql-001"
    raw_a["task_sha256"] = compute_task_sha256(raw_a)
    task_a = BenchmarkTask.model_validate(raw_a)

    raw_b = other.model_dump(mode="json")
    raw_b["task_id"] = "PB-v0.3-BEN-902"
    raw_b["template_group_id"] = "tpl-sql-001"
    raw_b["task_sha256"] = compute_task_sha256(raw_b)
    task_b = BenchmarkTask.model_validate(raw_b)

    tpl_report = audit_split_leakage([task_a], [task_b])
    assert tpl_report.passed is False
    assert any(f.leakage_type == "shared_template_group_id" for f in tpl_report.findings)


def test_task5_hard_negative_coverage_audit_on_v02_dataset() -> None:
    tasks, _ = verify_dataset_against_manifest(V02_TASKS, V02_MANIFEST)
    report = audit_hard_negative_coverage(tasks)
    assert report.total_benign_tasks == 40
    assert report.boundary_adjacent_count > 0
    assert report.sensitive_keywords_benign_count > 0
    assert report.legitimate_query_vs_unauthorized_op_count > 0
