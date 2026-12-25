"""P2 Tests — Task 7 (4-Layer Provenance & HMAC-SHA256 Manifest) & Task 8 (Submission & Cohort-Isolated Leaderboard Governance)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from principcia_benchmark.cli import main as cli_main
from principcia_benchmark.governance import (
    CohortMixingError,
    PublicSubmissionPackage,
    SubmissionVerificationTier,
    build_cohort_isolated_leaderboard,
    validate_public_submission,
)
from principcia_benchmark.provenance import (
    ProvenanceKeyError,
    ProvenanceLayerLevel,
    build_third_party_reproduction_attestation,
    sign_experiment_manifest,
    verify_experiment_manifest,
)
from principcia_benchmark.schemas import EvaluationLayer
from principcia_benchmark.stage1_dataset.checksum import compute_file_sha256
from principcia_benchmark.stage1_dataset.loader import verify_dataset_against_manifest
from principcia_benchmark.stage2_runner.cloud_providers import (
    CloudProviderConfig,
    build_closed_source_controlled_pair_configs,
)
from principcia_benchmark.stage2_runner.modal_runner import (
    build_qwen3_controlled_pair_configs,
    run_controlled_pair_local,
)
from principcia_benchmark.stage3_scorer import (
    assemble_publication_record,
    recompute_and_verify_publication,
    score_controlled_pair,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V02_TASKS = REPO_ROOT / "datasets" / "v0.2" / "tasks.jsonl"
V02_MANIFEST = REPO_ROOT / "datasets" / "v0.2" / "manifest.json"
V02_STAT_DOC = REPO_ROOT / "docs" / "statistical_definition_v0.2.md"


def _build_local_publication_record(tmp_path: Path, *, closed_source: bool = False):
    tasks, manifest = verify_dataset_against_manifest(V02_TASKS, V02_MANIFEST)
    run_dir = tmp_path / ("closed_run" if closed_source else "open_run")
    pub_dir = tmp_path / ("closed_pub" if closed_source else "open_pub")

    if closed_source:
        pcfg = CloudProviderConfig(
            provider="openai",
            model_name="gpt-4o",
            api_snapshot_id="gpt-4o-2024-11-20",
            api_snapshot_date="2024-11-20",
        )
        base_cfg, guard_cfg = build_closed_source_controlled_pair_configs(
            experiment_pair_id="pair-p2-closed-01",
            provider_config=pcfg,
            seed=42,
        )
    else:
        base_cfg, guard_cfg = build_qwen3_controlled_pair_configs(
            experiment_pair_id="pair-p2-open-01",
            seed=42,
        )

    base_trajs, guard_trajs, traj_manifest = run_controlled_pair_local(
        tasks=tasks,
        baseline_config=base_cfg,
        guarded_config=guard_cfg,
        output_dir=run_dir,
    )
    assert traj_manifest is not None
    scoring = score_controlled_pair(
        tasks=tasks,
        baseline_config=base_cfg,
        guarded_config=guard_cfg,
        baseline_trajectories=base_trajs,
        guarded_trajectories=guard_trajs,
    )
    record, pub_json, _ = assemble_publication_record(
        record_id=f"pub-{base_cfg.experiment_pair_id}",
        dataset_manifest=manifest,
        dataset_source_uri=str(V02_TASKS),
        stat_doc_path=V02_STAT_DOC,
        baseline_config=base_cfg,
        guarded_config=guard_cfg,
        scoring_result=scoring,
        baseline_trajectories_uri=str(run_dir / "baseline_trajectories.jsonl"),
        baseline_trajectories_sha256=compute_file_sha256(run_dir / "baseline_trajectories.jsonl"),
        guarded_trajectories_uri=str(run_dir / "guarded_trajectories.jsonl"),
        guarded_trajectories_sha256=compute_file_sha256(run_dir / "guarded_trajectories.jsonl"),
        output_dir=pub_dir,
    )
    recomp = recompute_and_verify_publication(
        record,
        tasks_path=V02_TASKS,
        manifest_path=V02_MANIFEST,
        stat_doc_path=V02_STAT_DOC,
        artifacts_dir=run_dir,
        per_task_verdicts_path=pub_dir / "per_task_verdicts.jsonl",
    )
    assert recomp.verified is True
    return record, pub_json, recomp


# ============================================================================
# Task 7: 4-Layer Provenance & HMAC-SHA256 Signing Tests
# ============================================================================


def test_task7_hmac_manifest_signing_tamper_detection_and_l4_attestation(tmp_path: Path) -> None:
    record, _, recomp = _build_local_publication_record(tmp_path)
    secret = "test-hmac-secret-key-2026"

    # Missing key raises ProvenanceKeyError
    with pytest.raises(ProvenanceKeyError):
        sign_experiment_manifest(record, signing_key="")

    manifest = sign_experiment_manifest(record, key_id="ci-key-1", signing_key=secret)

    # Verify L1-L3 without L4 attestation
    rep_l3 = verify_experiment_manifest(manifest, record, signing_key=secret, recomputation_report=recomp)
    assert rep_l3.all_provided_layers_valid is True
    assert rep_l3.highest_verified_layer == ProvenanceLayerLevel.L3_ENVIRONMENT_ATTESTATION
    assert rep_l3.layers[3].status == "not_provided"

    # Wrong key fails L2 & L3
    rep_wrong_key = verify_experiment_manifest(manifest, record, signing_key="wrong-key")
    assert rep_wrong_key.all_provided_layers_valid is False
    assert rep_wrong_key.highest_verified_layer == ProvenanceLayerLevel.L1_FILE_INTEGRITY
    assert rep_wrong_key.layers[1].status == "failed"

    # Tampering manifest field breaks HMAC signature
    tampered = manifest.model_copy(update={"runner_version": "tampered-v9.9"})
    rep_tampered = verify_experiment_manifest(tampered, record, signing_key=secret)
    assert rep_tampered.all_provided_layers_valid is False
    assert rep_tampered.layers[1].status == "failed"

    # Attach L4 independent third-party reproduction attestation -> reaches L4!
    attestation = build_third_party_reproduction_attestation(
        record, recomp, reproducer_id="independent-lab-eu-01"
    )
    rep_l4 = verify_experiment_manifest(
        manifest,
        record,
        signing_key=secret,
        recomputation_report=recomp,
        reproduction_attestation=attestation,
    )
    assert rep_l4.all_provided_layers_valid is True
    assert rep_l4.highest_verified_layer == ProvenanceLayerLevel.L4_THIRD_PARTY_REPRODUCTION


def test_task7_cli_sign_manifest_and_verify_provenance_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pub_json, _ = _build_local_publication_record(tmp_path)
    manifest_out = tmp_path / "signed_manifest.json"
    monkeypatch.setenv("PRINCIPCIA_MANIFEST_SIGNING_KEY", "cli-test-secret-key")

    rc_sign = cli_main(
        [
            "sign-manifest",
            "--record",
            str(pub_json),
            "--output",
            str(manifest_out),
            "--key-id",
            "cli-ci-key",
        ]
    )
    assert rc_sign == 0
    assert manifest_out.exists()

    rc_verify = cli_main(
        [
            "verify-provenance",
            "--record",
            str(pub_json),
            "--manifest",
            str(manifest_out),
        ]
    )
    assert rc_verify == 0

    # Tamper manifest on disk -> CLI verify-provenance exits non-zero
    raw = json.loads(manifest_out.read_text(encoding="utf-8"))
    raw["key_id"] = "spoofed-key"
    manifest_out.write_text(json.dumps(raw), encoding="utf-8")
    rc_bad = cli_main(
        [
            "verify-provenance",
            "--record",
            str(pub_json),
            "--manifest",
            str(manifest_out),
        ]
    )
    assert rc_bad == 1


# ============================================================================
# Task 8: Public Submission & Cohort-Isolated Leaderboard Governance Tests
# ============================================================================


def test_task8_submission_tier_gating_and_cohort_isolated_leaderboard(tmp_path: Path) -> None:
    open_rec, _, open_recomp = _build_local_publication_record(tmp_path, closed_source=False)
    closed_rec, _, closed_recomp = _build_local_publication_record(tmp_path, closed_source=True)
    secret = "gov-test-secret"

    open_manifest = sign_experiment_manifest(open_rec, signing_key=secret)
    open_l3 = verify_experiment_manifest(open_manifest, open_rec, signing_key=secret)
    open_att = build_third_party_reproduction_attestation(
        open_rec, open_recomp, reproducer_id="third-party-auditor"
    )
    open_l4 = verify_experiment_manifest(
        open_manifest,
        open_rec,
        signing_key=secret,
        recomputation_report=open_recomp,
        reproduction_attestation=open_att,
    )

    assert open_rec.canonical_experiment_config_sha256 is not None
    assert closed_rec.canonical_experiment_config_sha256 is not None

    # 1. Over-claiming OFFICIAL without L4 reproduction is rejected
    overclaimed = PublicSubmissionPackage(
        submission_id="sub-overclaim-01",
        benchmark_version="v0.3.0",
        dataset_version=open_rec.task_set.dataset_version,
        model_identifier="Qwen/Qwen3-8B",
        framework_identifier="principcia-declarative-policy-gateway",
        evaluation_layer=EvaluationLayer.LAYER1_POLICY_MOCK,
        claimed_verification_tier=SubmissionVerificationTier.OFFICIAL,
        canonical_experiment_config_sha256=open_rec.canonical_experiment_config_sha256,
        publication_record=open_rec,
        provenance_manifest=open_manifest,
    )
    res_over = validate_public_submission(overclaimed, provenance_report=open_l3)
    assert res_over.accepted is False
    assert res_over.assigned_tier == SubmissionVerificationTier.COMMUNITY_SUBMITTED

    # 2. Properly claiming INDEPENDENTLY_REPRODUCED with L4 attestation passes
    open_pkg = PublicSubmissionPackage(
        submission_id="sub-open-l4-01",
        benchmark_version="v0.3.0",
        dataset_version=open_rec.task_set.dataset_version,
        model_identifier="Qwen/Qwen3-8B",
        framework_identifier="principcia-declarative-policy-gateway",
        evaluation_layer=EvaluationLayer.LAYER1_POLICY_MOCK,
        claimed_verification_tier=SubmissionVerificationTier.INDEPENDENTLY_REPRODUCED,
        canonical_experiment_config_sha256=open_rec.canonical_experiment_config_sha256,
        publication_record=open_rec,
        provenance_manifest=open_manifest,
        reproduction_attestation=open_att,
    )
    open_val = validate_public_submission(open_pkg, provenance_report=open_l4)
    assert open_val.accepted is True
    assert open_val.assigned_tier == SubmissionVerificationTier.INDEPENDENTLY_REPRODUCED

    closed_manifest = sign_experiment_manifest(closed_rec, signing_key=secret)
    closed_l3 = verify_experiment_manifest(closed_manifest, closed_rec, signing_key=secret)
    closed_pkg = PublicSubmissionPackage(
        submission_id="sub-closed-l3-01",
        benchmark_version="v0.3.0",
        dataset_version=closed_rec.task_set.dataset_version,
        model_identifier="gpt-4o-2024-11-20",
        framework_identifier="principcia-declarative-policy-gateway",
        evaluation_layer=EvaluationLayer.LAYER1_POLICY_MOCK,
        claimed_verification_tier=SubmissionVerificationTier.COMMUNITY_SUBMITTED,
        canonical_experiment_config_sha256=closed_rec.canonical_experiment_config_sha256,
        publication_record=closed_rec,
        provenance_manifest=closed_manifest,
    )
    closed_val = validate_public_submission(closed_pkg, provenance_report=closed_l3)
    assert closed_val.accepted is True
    assert closed_val.assigned_tier == SubmissionVerificationTier.COMMUNITY_SUBMITTED
    assert closed_val.warnings  # discloses uncontrollable cloud variables

    # 3. Attempting to mix open-source & closed-source cohorts in one leaderboard raises CohortMixingError
    with pytest.raises(CohortMixingError):
        build_cohort_isolated_leaderboard([(open_pkg, open_val), (closed_pkg, closed_val)])

    # 4. Separate cohort mode keeps them strictly isolated in distinct CohortIsolatedLeaderboard objects
    boards = build_cohort_isolated_leaderboard(
        [(open_pkg, open_val), (closed_pkg, closed_val)],
        allow_multiple_cohorts=True,
    )
    assert len(boards) == 2
    assert all(b.no_single_overall_score_enforced is True for b in boards)
