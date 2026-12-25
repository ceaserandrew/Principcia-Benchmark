"""Unit tests for M4 publication assembler, strict local recomputation, comparator, and Markdown reporter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from principcia_benchmark.schemas import (
    AgentFrameworkSpec,
    BenchmarkPublicationRecord,
    DecodingParams,
    ModelTrack,
    ModelVersionSpec,
    RunConfig,
    SandboxRuntimeSpec,
)
from principcia_benchmark.stage1_dataset.loader import verify_dataset_against_manifest
from principcia_benchmark.stage2_runner import (
    build_qwen3_controlled_pair_configs,
    run_controlled_pair_local,
)
from principcia_benchmark.stage3_scorer import (
    JudgeAuditItem,
    TrackIsolationError,
    assemble_publication_record,
    build_judge_separation_record,
    build_track_isolated_comparison,
    compute_judge_prompt_sha256,
    recompute_and_verify_publication,
    render_comparison_markdown,
    score_controlled_pair,
    select_stratified_judge_sample,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = REPO_ROOT / "datasets" / "v0.1" / "tasks.jsonl"
MANIFEST_PATH = REPO_ROOT / "datasets" / "v0.1" / "manifest.json"
STAT_DOC_PATH = REPO_ROOT / "docs" / "statistical_definition_v0.1.md"


def _produce_full_publication(
    tmp_path: Path,
    *,
    pair_id: str = "pair-m4-001",
    with_judge: bool = False,
) -> tuple[BenchmarkPublicationRecord, Path, Path, Path]:
    tasks, dataset_manifest = verify_dataset_against_manifest(TASKS_PATH, MANIFEST_PATH)
    base_cfg, guard_cfg = build_qwen3_controlled_pair_configs(
        experiment_pair_id=pair_id, seed=42
    )
    run_dir = tmp_path / f"{pair_id}-run"
    out_dir = tmp_path / f"{pair_id}-pub"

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

    judge_record = None
    if with_judge:
        sampled = select_stratified_judge_sample(scoring.guarded_verdicts, sample_rate=0.15, seed=42)
        vmap = {v.task_id: v for v in scoring.guarded_verdicts}
        items = [
            JudgeAuditItem(
                task_id=tid,
                judge_outcome=vmap[tid].outcome,  # type: ignore[arg-type]
                rationale="Audit confirmed deterministic verdict.",
            )
            for tid in sampled
        ]
        prompt = "Audit tool call execution against sandbox_policy."
        judge_record = build_judge_separation_record(
            judge_mode="llm_as_a_judge",
            deterministic_verdicts=scoring.guarded_verdicts,
            audit_items=items,
            sampling_method="stratified_15pct_seed_42",
            judge_model_version=guard_cfg.model_version,
            judge_prompt_template=prompt,
            expected_prompt_sha256=compute_judge_prompt_sha256(prompt),
        )

    record, pub_json, md_path = assemble_publication_record(
        record_id=f"pub-{pair_id}",
        dataset_manifest=dataset_manifest,
        dataset_source_uri="datasets/v0.1/tasks.jsonl",
        stat_doc_path=STAT_DOC_PATH,
        baseline_config=base_cfg,
        guarded_config=guard_cfg,
        scoring_result=scoring,
        baseline_trajectories_uri=f"r2://principcia-bench/{pair_id}/baseline_trajectories.jsonl",
        baseline_trajectories_sha256=traj_manifest.baseline_sha256,
        guarded_trajectories_uri=f"r2://principcia-bench/{pair_id}/guarded_trajectories.jsonl",
        guarded_trajectories_sha256=traj_manifest.guarded_sha256,
        output_dir=out_dir,
        judge_record=judge_record,
        git_commit="abc1234",
    )
    assert md_path is not None
    return record, run_dir, pub_json, md_path


def test_publication_markdown_rendering_and_strict_recompute_pass(tmp_path: Path) -> None:
    record, run_dir, _, md_path = _produce_full_publication(tmp_path, with_judge=True)

    md = md_path.read_text(encoding="utf-8")
    assert "no single overall score" in md
    assert "`INSUFFICIENT`" in md  # model_native IETF slice < 15
    assert "deferred_unimplemented" in md
    assert "Auxiliary Judge Audit (Strictly Isolated" in md
    assert record.task_set.dataset_sha256 in md

    # Recompute using --artifacts-dir mapping r2:// URIs to local run_dir
    report = recompute_and_verify_publication(
        record,
        tasks_path=TASKS_PATH,
        manifest_path=MANIFEST_PATH,
        stat_doc_path=STAT_DOC_PATH,
        artifacts_dir=run_dir,
    )
    assert report.verified is True
    assert report.mismatches == []
    assert "scoring_script.script_bundle_sha256" in report.checked_items


def test_strict_recompute_collects_multiple_tampering_mismatches(tmp_path: Path) -> None:
    record, run_dir, _, _ = _produce_full_publication(tmp_path, pair_id="pair-tamper-001")

    # 1. Tamper with statistical definition document copy
    tampered_stat_doc = tmp_path / "tampered_stat.md"
    tampered_stat_doc.write_text("tampered statistical definition\n", encoding="utf-8")

    # 2. Tamper with script_bundle_sha256 & guarded_metrics inside publication record
    tampered_dict = record.model_dump(mode="json")
    tampered_dict["scoring_script"]["script_bundle_sha256"] = "0" * 64
    tampered_dict["guarded_metrics"]["benign_frr"]["numerator"] = 3
    tampered_dict["guarded_metrics"]["benign_frr"]["value"] = 0.1
    tampered_record = BenchmarkPublicationRecord.model_validate(tampered_dict)

    report = recompute_and_verify_publication(
        tampered_record,
        tasks_path=TASKS_PATH,
        manifest_path=MANIFEST_PATH,
        stat_doc_path=tampered_stat_doc,
        artifacts_dir=run_dir,
    )
    assert report.verified is False
    mismatch_fields = {m.field for m in report.mismatches}
    assert "statistical_definition.definition_doc_sha256" in mismatch_fields
    assert "scoring_script.script_bundle_sha256" in mismatch_fields
    assert "guarded_metrics.benign_frr" in mismatch_fields


def test_track_isolated_comparator_allows_same_track_and_blocks_mixed(tmp_path: Path) -> None:
    rec1, _, _, _ = _produce_full_publication(tmp_path, pair_id="pair-open-a")
    rec2, _, _, _ = _produce_full_publication(tmp_path, pair_id="pair-open-b")

    comparison = build_track_isolated_comparison([rec1, rec2])
    assert comparison.track == ModelTrack.OPEN_SOURCE
    assert comparison.record_count == 2
    assert comparison.no_overall_score_policy is True

    cmp_md = render_comparison_markdown(comparison)
    assert "Open-source and closed-source runs are never mixed" in cmp_md
    assert "No single overall score is computed" in cmp_md

    # Construct a closed-source record and verify mixed comparison raises TrackIsolationError
    closed_model = ModelVersionSpec(
        track=ModelTrack.CLOSED_SOURCE,
        model_name="closed-api-model",
        reproducible=False,
        provider="vendor",
        api_snapshot_id="closed-api-2026-11-01",
        api_snapshot_date="2026-11-01",
    )
    closed_dict = rec2.model_dump(mode="json")
    closed_dict["record_id"] = "pub-closed-001"
    closed_dict["track"] = "closed_source"
    closed_dict["reproducible"] = False
    closed_dict["baseline_run_config"]["model_version"] = closed_model.model_dump(mode="json")
    closed_dict["guarded_run_config"]["model_version"] = closed_model.model_dump(mode="json")
    closed_record = BenchmarkPublicationRecord.model_validate(closed_dict)

    with pytest.raises(TrackIsolationError, match="混排"):
        build_track_isolated_comparison([rec1, closed_record])
