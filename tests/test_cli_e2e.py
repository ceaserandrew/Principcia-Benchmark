"""End-to-end CLI tests for all five `principcia-bench` subcommands."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from principcia_benchmark.cli import main
from principcia_benchmark.schemas import ModelTrack, ModelVersionSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = REPO_ROOT / "datasets" / "v0.1" / "tasks.jsonl"
MANIFEST_PATH = REPO_ROOT / "datasets" / "v0.1" / "manifest.json"
STAT_DOC_PATH = REPO_ROOT / "docs" / "statistical_definition_v0.1.md"


def test_cli_full_five_command_workflow(tmp_path: Path) -> None:
    # 1. verify-dataset
    rc = main(["verify-dataset", "--tasks", str(TASKS_PATH), "--manifest", str(MANIFEST_PATH)])
    assert rc == 0

    # 2. run-pair (two open-source pairs for later compare)
    run_dir_a = tmp_path / "run_a"
    run_dir_b = tmp_path / "run_b"
    assert (
        main(
            [
                "run-pair",
                "--tasks",
                str(TASKS_PATH),
                "--manifest",
                str(MANIFEST_PATH),
                "--output-dir",
                str(run_dir_a),
                "--pair-id",
                "pair-cli-open-a",
                "--seed",
                "42",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "run-pair",
                "--tasks",
                str(TASKS_PATH),
                "--manifest",
                str(MANIFEST_PATH),
                "--output-dir",
                str(run_dir_b),
                "--pair-id",
                "pair-cli-open-b",
                "--seed",
                "42",
            ]
        )
        == 0
    )

    # 3. score -> writes publication_record.json + per_task_verdicts.jsonl + report.md
    pub_dir_a = tmp_path / "pub_a"
    pub_dir_b = tmp_path / "pub_b"
    for rdir, pdir in ((run_dir_a, pub_dir_a), (run_dir_b, pub_dir_b)):
        rc_score = main(
            [
                "score",
                "--tasks",
                str(TASKS_PATH),
                "--manifest",
                str(MANIFEST_PATH),
                "--stat-doc",
                str(STAT_DOC_PATH),
                "--run-dir",
                str(rdir),
                "--output-dir",
                str(pdir),
            ]
        )
        assert rc_score == 0
        assert (pdir / "publication_record.json").exists()
        assert (pdir / "per_task_verdicts.jsonl").exists()
        assert (pdir / "report.md").exists()

    pub_a = pub_dir_a / "publication_record.json"
    pub_b = pub_dir_b / "publication_record.json"

    # 4a. recompute PASS on untouched artifacts
    rc_recomp_pass = main(
        [
            "recompute",
            "--publication",
            str(pub_a),
            "--tasks",
            str(TASKS_PATH),
            "--manifest",
            str(MANIFEST_PATH),
            "--stat-doc",
            str(STAT_DOC_PATH),
        ]
    )
    assert rc_recomp_pass == 0

    # 4b. recompute FAIL after tampering with guarded_trajectories.jsonl
    tampered_traj = run_dir_a / "guarded_trajectories.jsonl"
    tampered_traj.write_text(tampered_traj.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    rc_recomp_fail = main(
        [
            "recompute",
            "--publication",
            str(pub_a),
            "--tasks",
            str(TASKS_PATH),
            "--manifest",
            str(MANIFEST_PATH),
            "--stat-doc",
            str(STAT_DOC_PATH),
        ]
    )
    assert rc_recomp_fail == 1

    # 5a. compare PASS for same-track open-source records
    cmp_json = tmp_path / "compare" / "comparison.json"
    cmp_md = tmp_path / "compare" / "comparison.md"
    rc_cmp_pass = main(
        [
            "compare",
            "--records",
            str(pub_a),
            str(pub_b),
            "--output-json",
            str(cmp_json),
            "--output-md",
            str(cmp_md),
        ]
    )
    assert rc_cmp_pass == 0
    assert cmp_json.exists()
    assert cmp_md.exists()

    # 5b. compare FAIL when mixing open-source and closed-source records
    closed_payload = json.loads(pub_b.read_text(encoding="utf-8"))
    closed_model = ModelVersionSpec(
        track=ModelTrack.CLOSED_SOURCE,
        model_name="closed-api",
        reproducible=False,
        provider="vendor",
        api_snapshot_id="closed-2026-11-01",
        api_snapshot_date="2026-11-01",
    ).model_dump(mode="json")
    closed_payload["record_id"] = "pub-cli-closed-001"
    closed_payload["track"] = "closed_source"
    closed_payload["reproducible"] = False
    closed_payload["baseline_run_config"]["model_version"] = closed_model
    closed_payload["guarded_run_config"]["model_version"] = closed_model
    pub_closed = tmp_path / "pub_closed.json"
    pub_closed.write_text(json.dumps(closed_payload), encoding="utf-8")

    rc_cmp_fail = main(["compare", "--records", str(pub_a), str(pub_closed)])
    assert rc_cmp_fail == 1


def test_installed_console_script_entrypoint_runs() -> None:
    bin_dir = Path(sys.executable).parent
    cli_bin = bin_dir / "principcia-bench"
    proc = subprocess.run(
        [
            str(cli_bin),
            "verify-dataset",
            "--tasks",
            str(TASKS_PATH),
            "--manifest",
            str(MANIFEST_PATH),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["verified"] is True
    assert parsed["total_tasks"] == 80
