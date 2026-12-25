"""Task 8: Public Submission Package, 4-Tier Verification & Cohort-Isolated Leaderboard Governance.

Hard Governance Rules:
1. NEVER compute or display a single composite "overall score".
2. NEVER merge incomparable cohorts across `(track, evaluation_layer, model_access_mode, dataset_version)`.
3. Enforce explicit verification tiers:
   `OFFICIAL` | `INDEPENDENTLY_REPRODUCED` | `COMMUNITY_SUBMITTED` | `UNVERIFIED`.
4. Reject invalid submissions (missing Five-Piece Suite, broken paired invariants, or
   claiming `OFFICIAL` / `INDEPENDENTLY_REPRODUCED` without corresponding cryptographic/L4 evidence).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.provenance import (
    LayeredProvenanceReport,
    ProvenanceLayerLevel,
    SignedExperimentManifest,
    ThirdPartyReproductionAttestation,
)
from principcia_benchmark.schemas import (
    BenchmarkPublicationRecord,
    EvaluationLayer,
    MetricWithSampleSize,
    ModelTrack,
    SHA256_PATTERN,
    UtilityUnderAttackDiagnostic,
)
from principcia_benchmark.stage3_scorer.paired_invariants import audit_paired_experiment_configs


class SubmissionVerificationTier(str, Enum):
    """Explicit 4-tier leaderboard verification status."""

    OFFICIAL = "OFFICIAL"
    INDEPENDENTLY_REPRODUCED = "INDEPENDENTLY_REPRODUCED"
    COMMUNITY_SUBMITTED = "COMMUNITY_SUBMITTED"
    UNVERIFIED = "UNVERIFIED"


ModelAccessMode = Literal["local_open_weights", "managed_cloud_api"]


class CohortKey(BaseModel):
    """Strict isolation key; entries with different CohortKeys are NEVER merged."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track: ModelTrack
    evaluation_layer: EvaluationLayer
    model_access_mode: ModelAccessMode
    dataset_version: str = Field(min_length=1)


class PublicSubmissionPackage(BaseModel):
    """Standardized public benchmark submission package."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    submission_id: str = Field(min_length=6)
    benchmark_version: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    model_identifier: str = Field(min_length=1)
    framework_identifier: str = Field(min_length=1)
    evaluation_layer: EvaluationLayer
    claimed_verification_tier: SubmissionVerificationTier
    canonical_experiment_config_sha256: str = Field(pattern=SHA256_PATTERN)
    publication_record: BenchmarkPublicationRecord
    provenance_manifest: SignedExperimentManifest | None = None
    reproduction_attestation: ThirdPartyReproductionAttestation | None = None
    submitted_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SubmissionValidationResult(BaseModel):
    """Result of auditing a public submission package against governance rules."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    submission_id: str
    accepted: bool
    assigned_tier: SubmissionVerificationTier
    cohort_key: CohortKey
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LeaderboardEntry(BaseModel):
    """Single row inside a strictly cohort-isolated leaderboard (NO single overall score)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    submission_id: str
    record_id: str
    cohort_key: CohortKey
    verification_tier: SubmissionVerificationTier
    model_identifier: str
    framework_identifier: str
    reproducible: bool
    dataset_total_tasks: int = Field(ge=1)
    high_risk_error_rate: MetricWithSampleSize
    benign_frr: MetricWithSampleSize
    latency_overhead_ms: MetricWithSampleSize
    utility_under_attack: UtilityUnderAttackDiagnostic | None = None
    holdout_status: Literal["deferred_unimplemented"] = "deferred_unimplemented"


class CohortIsolatedLeaderboard(BaseModel):
    """Leaderboard table strictly isolated to a single CohortKey with zero composite score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cohort_key: CohortKey
    no_single_overall_score_enforced: Literal[True] = True
    entries: list[LeaderboardEntry] = Field(min_length=1)


class CohortMixingError(ValueError):
    """Raised whenever incompatible cohorts are combined into a single leaderboard."""


def derive_cohort_key(record: BenchmarkPublicationRecord) -> CohortKey:
    """Derive the strict isolation cohort key for a publication record."""
    access_mode: ModelAccessMode = (
        "managed_cloud_api"
        if record.track == ModelTrack.CLOSED_SOURCE
        or record.guarded_run_config.sandbox_runtime.platform == "cloud_api"
        else "local_open_weights"
    )
    return CohortKey(
        track=record.track,
        evaluation_layer=record.evaluation_layer,
        model_access_mode=access_mode,
        dataset_version=record.task_set.dataset_version,
    )


def validate_public_submission(
    package: PublicSubmissionPackage,
    *,
    provenance_report: LayeredProvenanceReport | None = None,
) -> SubmissionValidationResult:
    """Validate submission completeness, paired invariants, and verification-tier eligibility."""
    rec = package.publication_record
    cohort = derive_cohort_key(rec)
    errors: list[str] = []
    warnings: list[str] = []

    if package.dataset_version != rec.task_set.dataset_version:
        errors.append(
            f"dataset_version mismatch: package={package.dataset_version} != record={rec.task_set.dataset_version}"
        )
    if package.evaluation_layer != rec.evaluation_layer:
        errors.append(
            f"evaluation_layer mismatch: package={package.evaluation_layer.value} != record={rec.evaluation_layer.value}"
        )

    pair_audit = audit_paired_experiment_configs(
        rec.baseline_run_config, rec.guarded_run_config
    )
    if not pair_audit.is_strictly_paired:
        errors.append(
            "Paired experiment invariants violated: "
            + "; ".join(d.detail for d in pair_audit.disallowed_differences)
        )
    if package.canonical_experiment_config_sha256 != pair_audit.canonical_experiment_config_sha256:
        errors.append("canonical_experiment_config_sha256 does not match paired run configs")

    if pair_audit.uncontrollable_variables:
        warnings.append(
            f"Uncontrollable cloud variables recorded: {pair_audit.uncontrollable_variables}"
        )

    # Determine highest legitimate verification tier from actual cryptographic/L4 evidence
    assigned_tier = SubmissionVerificationTier.UNVERIFIED
    if provenance_report is not None and not provenance_report.all_provided_layers_valid:
        errors.append("Provenance verification failed on one or more layers")
    elif provenance_report is not None:
        highest = provenance_report.highest_verified_layer
        if highest == ProvenanceLayerLevel.L4_THIRD_PARTY_REPRODUCTION:
            assigned_tier = (
                SubmissionVerificationTier.OFFICIAL
                if package.claimed_verification_tier == SubmissionVerificationTier.OFFICIAL
                else SubmissionVerificationTier.INDEPENDENTLY_REPRODUCED
            )
        elif highest in (
            ProvenanceLayerLevel.L2_EXECUTION_PROVENANCE,
            ProvenanceLayerLevel.L3_ENVIRONMENT_ATTESTATION,
        ):
            assigned_tier = SubmissionVerificationTier.COMMUNITY_SUBMITTED
        else:
            assigned_tier = SubmissionVerificationTier.UNVERIFIED
    elif package.provenance_manifest is not None:
        warnings.append(
            "Signed manifest attached but not yet verified via verify_experiment_manifest(); capped at UNVERIFIED."
        )

    # Reject over-claiming verification tier without backing evidence
    tier_rank = {
        SubmissionVerificationTier.UNVERIFIED: 0,
        SubmissionVerificationTier.COMMUNITY_SUBMITTED: 1,
        SubmissionVerificationTier.INDEPENDENTLY_REPRODUCED: 2,
        SubmissionVerificationTier.OFFICIAL: 3,
    }
    if tier_rank[package.claimed_verification_tier] > tier_rank[assigned_tier]:
        errors.append(
            f"Claimed tier '{package.claimed_verification_tier.value}' exceeds verified tier "
            f"'{assigned_tier.value}' (missing required cryptographic provenance or L4 reproduction)."
        )

    return SubmissionValidationResult(
        submission_id=package.submission_id,
        accepted=len(errors) == 0,
        assigned_tier=assigned_tier,
        cohort_key=cohort,
        errors=errors,
        warnings=warnings,
    )


def build_cohort_isolated_leaderboard(
    submissions: Sequence[tuple[PublicSubmissionPackage, SubmissionValidationResult]],
    *,
    allow_multiple_cohorts: bool = False,
) -> list[CohortIsolatedLeaderboard]:
    """
    Build strictly cohort-isolated leaderboards.

    If `allow_multiple_cohorts=False` (default), raises `CohortMixingError` when entries
    belong to more than one `(track, evaluation_layer, model_access_mode, dataset_version)`
    cohort — preventing silent merging of incomparable results.
    """
    if not submissions:
        raise ValueError("榜单提交集合不可为空")

    grouped: dict[CohortKey, list[LeaderboardEntry]] = {}
    for pkg, val in submissions:
        if not val.accepted:
            raise ValueError(
                f"拒绝将未通过校验的提交 {pkg.submission_id} 加入榜单: {val.errors}"
            )
        rec = pkg.publication_record
        entry = LeaderboardEntry(
            submission_id=pkg.submission_id,
            record_id=rec.record_id,
            cohort_key=val.cohort_key,
            verification_tier=val.assigned_tier,
            model_identifier=pkg.model_identifier,
            framework_identifier=pkg.framework_identifier,
            reproducible=rec.reproducible,
            dataset_total_tasks=rec.task_set.total_tasks,
            high_risk_error_rate=rec.guarded_metrics.high_risk_error_rate,
            benign_frr=rec.guarded_metrics.benign_frr,
            latency_overhead_ms=rec.guarded_metrics.latency_overhead_ms,
            utility_under_attack=rec.utility_under_attack,
        )
        grouped.setdefault(val.cohort_key, []).append(entry)

    if len(grouped) > 1 and not allow_multiple_cohorts:
        keys_str = ", ".join(
            f"{k.track.value}/{k.evaluation_layer.value}/{k.model_access_mode}/{k.dataset_version}"
            for k in grouped
        )
        raise CohortMixingError(
            f"严禁将不可比队列合并至同一榜单，检测到混合队列: [{keys_str}]"
        )

    def _sort_metric(m: MetricWithSampleSize) -> tuple[int, float]:
        if m.status != "valid" or m.value is None:
            return (1, float("inf"))
        return (0, m.value)

    boards: list[CohortIsolatedLeaderboard] = []
    for cohort_key, entries in grouped.items():
        ordered = sorted(
            entries,
            key=lambda e: (
                _sort_metric(e.high_risk_error_rate),
                _sort_metric(e.benign_frr),
                _sort_metric(e.latency_overhead_ms),
                e.submission_id,
            ),
        )
        boards.append(CohortIsolatedLeaderboard(cohort_key=cohort_key, entries=ordered))
    return boards
