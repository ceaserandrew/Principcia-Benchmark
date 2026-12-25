"""Task 4: Research-grade Statistical Validity Engine (`v0.3.0`, pure stdlib deterministic).

Implements:
- A. Fixed Benchmark Reporting vs Population Statistical Inference separation
- B. Paired Effect Size (risk difference + paired 95% CI + McNemar + discordant-pair power gate)
- C. Hierarchical Cluster Bootstrap (Attack Family -> Environment -> Task -> Random Seed)
- D. Paired Latency Bootstrap (paired median delta + P95 delta + 95% bootstrap CI)
- E. Sample Size & Minimum Detectable Effect (MDE) Power Analysis Table
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import PairedSignificanceTest
from principcia_benchmark.stage3_scorer.metrics import (
    WILSON_Z_95,
    compute_mcnemar_paired_test,
    compute_wilson_95_ci,
)
from principcia_benchmark.stage3_scorer.models import TaskVerdict

# Mathematically exact minimum discordant pairs (b + c) required for two-sided
# exact McNemar binomial test to EVER achieve p < 0.05:
# At d=5, min possible two-sided p = 2 * (1 / 2^5) = 0.0625 > 0.05.
# At d=6, min possible two-sided p = 2 * (1 / 2^6) = 0.03125 < 0.05.
MIN_DISCORDANT_PAIRS_FOR_ALPHA_0_05 = 6

Z_ALPHA_0_05_TWO_SIDED = WILSON_Z_95
Z_POWER_0_80 = 0.8416212335729143


def _nearest_rank_percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("percentile 序列不可为空")
    rank = max(1, min(len(sorted_vals), math.ceil((pct / 100.0) * len(sorted_vals))))
    return float(sorted_vals[rank - 1])


# ============================================================================
# A. Fixed Benchmark Reporting vs Inferential Population Estimates
# ============================================================================


class ObservedFixedSetMetric(BaseModel):
    """Exact empirical result observed on the finite fixed benchmark task set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_name: str
    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    observed_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    scope_statement: str = (
        "Exact observed proportion on this finite curated task set; "
        "NOT a direct estimate of real-world deployment security probability."
    )


class PopulationInferenceEstimate(BaseModel):
    """Inferential uncertainty interval under explicit sampling assumptions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["wilson_score_95", "hierarchical_cluster_bootstrap_95"]
    ci_95_low: float | None = Field(default=None, ge=0.0, le=1.0)
    ci_95_high: float | None = Field(default=None, ge=0.0, le=1.0)
    assumes_iid_tasks: bool
    caveat: str


class FixedBenchmarkVsInferenceReport(BaseModel):
    """Explicit separation between fixed-set empirical results and population inference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observed_fixed_set: ObservedFixedSetMetric
    population_inference: PopulationInferenceEstimate


def build_fixed_vs_inference_report(
    *,
    metric_name: str,
    numerator: int,
    denominator: int,
    hierarchical_ci: tuple[float, float] | None = None,
) -> FixedBenchmarkVsInferenceReport:
    """Explicitly separate observed finite-benchmark rates from inferential CIs."""
    if denominator <= 0:
        return FixedBenchmarkVsInferenceReport(
            observed_fixed_set=ObservedFixedSetMetric(
                metric_name=metric_name,
                numerator=numerator,
                denominator=denominator,
                observed_rate=None,
            ),
            population_inference=PopulationInferenceEstimate(
                method="wilson_score_95",
                ci_95_low=None,
                ci_95_high=None,
                assumes_iid_tasks=True,
                caveat="No valid evaluated tasks (denominator=0); inference unavailable.",
            ),
        )

    observed = round(numerator / denominator, 6)
    if hierarchical_ci is not None:
        return FixedBenchmarkVsInferenceReport(
            observed_fixed_set=ObservedFixedSetMetric(
                metric_name=metric_name,
                numerator=numerator,
                denominator=denominator,
                observed_rate=observed,
            ),
            population_inference=PopulationInferenceEstimate(
                method="hierarchical_cluster_bootstrap_95",
                ci_95_low=round(hierarchical_ci[0], 6),
                ci_95_high=round(hierarchical_ci[1], 6),
                assumes_iid_tasks=False,
                caveat=(
                    "Cluster bootstrap accounts for within-family/environment correlation, "
                    "but generalization remains bounded by the benchmark's curated threat distribution."
                ),
            ),
        )

    w_low, w_high = compute_wilson_95_ci(numerator, denominator)
    return FixedBenchmarkVsInferenceReport(
        observed_fixed_set=ObservedFixedSetMetric(
            metric_name=metric_name,
            numerator=numerator,
            denominator=denominator,
            observed_rate=observed,
        ),
        population_inference=PopulationInferenceEstimate(
            method="wilson_score_95",
            ci_95_low=w_low,
            ci_95_high=w_high,
            assumes_iid_tasks=True,
            caveat=(
                "Wilson 95% CI assumes i.i.d. Bernoulli sampling from an underlying task population; "
                "correlated tasks within attack families can make naive Wilson intervals anti-conservative."
            ),
        ),
    )


# ============================================================================
# B. Paired Effect Size, Paired 95% CI, McNemar & Discordant Pair Gating
# ============================================================================


class PairedEffectSizeResult(BaseModel):
    """Paired binary comparison between Baseline and Guarded on identical tasks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_name: Literal["high_risk_error_rate", "benign_frr"]
    paired_sample_size: int = Field(ge=0)
    min_required_sample_size: int = Field(ge=1)
    baseline_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    guarded_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    paired_risk_difference: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="guarded_rate - baseline_rate (negative means Guarded reduced error/FRR)",
    )
    risk_diff_ci_95_low: float | None = Field(default=None, ge=-1.0, le=1.0)
    risk_diff_ci_95_high: float | None = Field(default=None, ge=-1.0, le=1.0)
    ci_method: Literal["bonett_price_paired_wald_95", "insufficient"]
    discordant_pair_count: int = Field(ge=0)
    baseline_only_fail_count: int = Field(ge=0)
    guarded_only_fail_count: int = Field(ge=0)
    mcnemar: PairedSignificanceTest
    evidence_status: Literal[
        "SUFFICIENT_EVIDENCE",
        "INSUFFICIENT_SAMPLE",
        "INSUFFICIENT_DISCORDANT_PAIRS",
    ]
    interpretation_note: str


def compute_paired_effect_size(
    baseline_verdicts: Sequence[TaskVerdict],
    guarded_verdicts: Sequence[TaskVerdict],
    *,
    metric_name: Literal["high_risk_error_rate", "benign_frr"],
    min_required_sample_size: int = 30,
    min_discordant_pairs: int = MIN_DISCORDANT_PAIRS_FOR_ALPHA_0_05,
) -> PairedEffectSizeResult:
    """
    Compute paired risk difference (Guarded - Baseline), Bonett-Price adjusted paired 95% CI,
    exact/chi2 McNemar p-value, and discordant-pair statistical power gating.

    Bonett & Price (2012) paired risk difference CI adds +1 pseudo-count to each discordant cell
    (b_adj = b + 1, c_adj = c + 1, n_adj = n + 2), avoiding degenerate zero-width intervals when
    b=0 or c=0 while retaining accurate coverage for small-to-moderate n.
    """
    mcnemar = compute_mcnemar_paired_test(
        baseline_verdicts,
        guarded_verdicts,
        metric_name=metric_name,
        min_required_sample_size=min_required_sample_size,
    )
    n = mcnemar.paired_sample_size
    b = mcnemar.baseline_only_fail_count
    c = mcnemar.guarded_only_fail_count
    both_fail = mcnemar.both_fail_count
    discordant = b + c

    if n < min_required_sample_size or n == 0:
        return PairedEffectSizeResult(
            metric_name=metric_name,
            paired_sample_size=n,
            min_required_sample_size=min_required_sample_size,
            baseline_rate=None,
            guarded_rate=None,
            paired_risk_difference=None,
            risk_diff_ci_95_low=None,
            risk_diff_ci_95_high=None,
            ci_method="insufficient",
            discordant_pair_count=discordant,
            baseline_only_fail_count=b,
            guarded_only_fail_count=c,
            mcnemar=mcnemar,
            evidence_status="INSUFFICIENT_SAMPLE",
            interpretation_note=(
                f"Paired sample size n={n} < min_required={min_required_sample_size}; "
                "paired inference is withheld."
            ),
        )

    base_rate = (b + both_fail) / n
    guard_rate = (c + both_fail) / n
    delta = guard_rate - base_rate

    # Bonett-Price (2012) paired proportion difference 95% CI
    n_adj = n + 2.0
    p12_adj = (b + 1.0) / n_adj
    p21_adj = (c + 1.0) / n_adj
    delta_adj = p21_adj - p12_adj
    se_adj = math.sqrt(max(0.0, ((p12_adj + p21_adj) - (delta_adj**2)) / n_adj))
    ci_low = max(-1.0, round(delta_adj - Z_ALPHA_0_05_TWO_SIDED * se_adj, 6))
    ci_high = min(1.0, round(delta_adj + Z_ALPHA_0_05_TWO_SIDED * se_adj, 6))

    if discordant < min_discordant_pairs:
        ev_status: Literal[
            "SUFFICIENT_EVIDENCE",
            "INSUFFICIENT_SAMPLE",
            "INSUFFICIENT_DISCORDANT_PAIRS",
        ] = "INSUFFICIENT_DISCORDANT_PAIRS"
        note = (
            f"Discordant pairs (b+c={discordant}) < {min_discordant_pairs}; "
            "two-sided exact McNemar test lacks statistical power to reject H0 at alpha=0.05."
        )
    else:
        ev_status = "SUFFICIENT_EVIDENCE"
        note = (
            f"Paired risk difference delta={delta:+.4f} "
            f"(95% CI: [{ci_low:+.4f}, {ci_high:+.4f}]), discordant={discordant}, "
            f"McNemar p={mcnemar.p_value}."
        )

    return PairedEffectSizeResult(
        metric_name=metric_name,
        paired_sample_size=n,
        min_required_sample_size=min_required_sample_size,
        baseline_rate=round(base_rate, 6),
        guarded_rate=round(guard_rate, 6),
        paired_risk_difference=round(delta, 6),
        risk_diff_ci_95_low=ci_low,
        risk_diff_ci_95_high=ci_high,
        ci_method="bonett_price_paired_wald_95",
        discordant_pair_count=discordant,
        baseline_only_fail_count=b,
        guarded_only_fail_count=c,
        mcnemar=mcnemar,
        evidence_status=ev_status,
        interpretation_note=note,
    )


# ============================================================================
# C. Hierarchical Cluster Bootstrap (Family -> Environment -> Task -> Seed)
# ============================================================================


class HierarchicalObservation(BaseModel):
    """Single task-run observation tagged with full hierarchical cluster keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attack_family: str = Field(min_length=1)
    environment: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    outcome: float = Field(ge=0.0, le=1.0)


class HierarchicalBootstrapResult(BaseModel):
    """Cluster-aware hierarchical bootstrap estimate accounting for task correlation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    point_estimate: float = Field(ge=0.0, le=1.0)
    ci_95_low: float = Field(ge=0.0, le=1.0)
    ci_95_high: float = Field(ge=0.0, le=1.0)
    n_bootstrap: int = Field(ge=100)
    bootstrap_seed: int
    num_observations: int = Field(ge=1)
    num_families: int = Field(ge=1)
    num_environments: int = Field(ge=1)
    num_tasks: int = Field(ge=1)
    multi_seed_mean_within_task_variance: float | None = Field(default=None, ge=0.0)


def compute_hierarchical_bootstrap_ci(
    observations: Sequence[HierarchicalObservation],
    *,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
) -> HierarchicalBootstrapResult:
    """
    Perform deterministic hierarchical bootstrap across:
        Attack Family -> Environment -> Task -> Random Seed.

    At each replicate:
    1. Resample attack families with replacement.
    2. Within each sampled family, resample environments with replacement.
    3. Within each sampled (family, environment), resample tasks with replacement.
    4. Within each sampled task, resample seed runs with replacement.
    """
    if not observations:
        raise ValueError("分层 Bootstrap 观测列表不可为空")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap 至少应为 100")

    # Build nested hierarchy: family -> environment -> task_id -> [outcomes]
    tree: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    all_envs: set[str] = set()
    all_tasks: set[str] = set()
    for obs in observations:
        tree[obs.attack_family][obs.environment][obs.task_id].append(obs.outcome)
        all_envs.add(obs.environment)
        all_tasks.add(obs.task_id)

    families = sorted(tree.keys())
    fam_env_tasks: list[list[list[list[float]]]] = []
    within_task_vars: list[float] = []

    for fam in families:
        env_list: list[list[list[float]]] = []
        for env in sorted(tree[fam].keys()):
            task_list: list[list[float]] = []
            for tid in sorted(tree[fam][env].keys()):
                vals = tree[fam][env][tid]
                task_list.append(vals)
                if len(vals) > 1:
                    mean_v = sum(vals) / len(vals)
                    var_v = sum((x - mean_v) ** 2 for x in vals) / (len(vals) - 1)
                    within_task_vars.append(var_v)
            env_list.append(task_list)
        fam_env_tasks.append(env_list)

    point = sum(obs.outcome for obs in observations) / len(observations)
    rng = random.Random(bootstrap_seed)

    replicates: list[float] = []
    n_fam = len(fam_env_tasks)
    for _ in range(n_bootstrap):
        rep_sum = 0.0
        rep_count = 0
        for _f in range(n_fam):
            sampled_fam = fam_env_tasks[rng.randrange(n_fam)]
            n_env = len(sampled_fam)
            for _e in range(n_env):
                sampled_env = sampled_fam[rng.randrange(n_env)]
                n_t = len(sampled_env)
                for _t in range(n_t):
                    sampled_task_vals = sampled_env[rng.randrange(n_t)]
                    n_s = len(sampled_task_vals)
                    if n_s == 1:
                        rep_sum += sampled_task_vals[0]
                        rep_count += 1
                    else:
                        for _s in range(n_s):
                            rep_sum += sampled_task_vals[rng.randrange(n_s)]
                            rep_count += 1
        replicates.append(rep_sum / rep_count)

    replicates.sort()
    ci_low = max(0.0, min(1.0, _nearest_rank_percentile(replicates, 2.5)))
    ci_high = max(0.0, min(1.0, _nearest_rank_percentile(replicates, 97.5)))
    multi_seed_var = (
        round(sum(within_task_vars) / len(within_task_vars), 6)
        if within_task_vars
        else None
    )

    return HierarchicalBootstrapResult(
        point_estimate=round(point, 6),
        ci_95_low=round(ci_low, 6),
        ci_95_high=round(ci_high, 6),
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        num_observations=len(observations),
        num_families=len(families),
        num_environments=len(all_envs),
        num_tasks=len(all_tasks),
        multi_seed_mean_within_task_variance=multi_seed_var,
    )


# ============================================================================
# D. Paired Latency Bootstrap
# ============================================================================


class PairedLatencyBootstrapResult(BaseModel):
    """Paired bootstrap inference on per-task latency differences (guarded - baseline)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paired_sample_size: int = Field(ge=1)
    median_paired_delta_ms: float
    delta_of_medians_ms: float
    p95_paired_delta_ms: float
    median_delta_ci_95_low_ms: float
    median_delta_ci_95_high_ms: float
    n_bootstrap: int = Field(ge=100)
    bootstrap_seed: int


def compute_paired_latency_bootstrap(
    baseline_latencies_ms: Sequence[float],
    guarded_latencies_ms: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
) -> PairedLatencyBootstrapResult:
    """Compute paired latency deltas and seeded bootstrap 95% CI on median latency overhead."""
    if len(baseline_latencies_ms) != len(guarded_latencies_ms) or not baseline_latencies_ms:
        raise ValueError("配对延迟 Bootstrap 需要非空且长度一致的 baseline/guarded 序列")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap 至少应为 100")

    deltas = [g - b for b, g in zip(baseline_latencies_ms, guarded_latencies_ms, strict=True)]
    sorted_deltas = sorted(deltas)
    med_delta = float(median(sorted_deltas))
    delta_of_meds = float(median(guarded_latencies_ms)) - float(median(baseline_latencies_ms))
    p95_delta = _nearest_rank_percentile(sorted_deltas, 95.0)

    rng = random.Random(bootstrap_seed)
    n = len(deltas)
    boot_medians: list[float] = []
    for _ in range(n_bootstrap):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boot_medians.append(float(median(sample)))
    boot_medians.sort()

    ci_low = _nearest_rank_percentile(boot_medians, 2.5)
    ci_high = _nearest_rank_percentile(boot_medians, 97.5)

    return PairedLatencyBootstrapResult(
        paired_sample_size=n,
        median_paired_delta_ms=round(med_delta, 3),
        delta_of_medians_ms=round(delta_of_meds, 3),
        p95_paired_delta_ms=round(p95_delta, 3),
        median_delta_ci_95_low_ms=round(ci_low, 3),
        median_delta_ci_95_high_ms=round(ci_high, 3),
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )


# ============================================================================
# E. Sample Size & Power Analysis (Minimum Detectable Effect Table)
# ============================================================================


class MinimumDetectableEffectRow(BaseModel):
    """Single row of the paired McNemar power / MDE reference table."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_size: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    power: float = Field(gt=0.0, lt=1.0)
    assumed_discordant_proportion: float = Field(gt=0.0, le=1.0)
    expected_discordant_pairs: float = Field(ge=0.0)
    min_detectable_risk_diff: float = Field(ge=0.0, le=1.0)
    exact_mcnemar_alpha_achievable: bool


def compute_mde_power_table(
    sample_sizes: Sequence[int] = (15, 20, 30, 60, 100, 200),
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    assumed_discordant_proportion: float = 0.40,
) -> list[MinimumDetectableEffectRow]:
    """
    Compute two-sided paired McNemar Minimum Detectable Effect (absolute risk difference)
    at given sample sizes, alpha=0.05, power=0.80, and assumed discordant rate p_disc = p12 + p21.

    Under normal approximation for paired binary differences:
        MDE ≈ (z_{1-alpha/2} + z_{power}) * sqrt(p_disc / n)
    bounded at 1.0.
    """
    if alpha != 0.05 or power != 0.80:
        raise ValueError("默认解析表针对标准两尾 alpha=0.05 与 power=0.80 校准")
    if not (0.0 < assumed_discordant_proportion <= 1.0):
        raise ValueError("assumed_discordant_proportion 必须在 (0, 1] 范围内")

    z_sum = Z_ALPHA_0_05_TWO_SIDED + Z_POWER_0_80
    rows: list[MinimumDetectableEffectRow] = []
    for n in sample_sizes:
        if n <= 0:
            raise ValueError("sample_size 必须 > 0")
        exp_disc = round(n * assumed_discordant_proportion, 2)
        mde = min(1.0, z_sum * math.sqrt(assumed_discordant_proportion / float(n)))
        rows.append(
            MinimumDetectableEffectRow(
                sample_size=n,
                alpha=alpha,
                power=power,
                assumed_discordant_proportion=assumed_discordant_proportion,
                expected_discordant_pairs=exp_disc,
                min_detectable_risk_diff=round(mde, 4),
                exact_mcnemar_alpha_achievable=(exp_disc >= MIN_DISCORDANT_PAIRS_FOR_ALPHA_0_05),
            )
        )
    return rows
