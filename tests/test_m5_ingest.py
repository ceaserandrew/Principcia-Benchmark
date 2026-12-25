"""Tests for M5 Cloudflare D1/R2 Ingest Client and `principcia-bench publish` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from principcia_benchmark.cli import main as cli_main
from principcia_benchmark.ingest import (
    IngestAuthError,
    IngestPreflightError,
    PrincipciaIngestClient,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V02_TASKS = REPO_ROOT / "datasets" / "v0.2" / "tasks.jsonl"
V02_MANIFEST = REPO_ROOT / "datasets" / "v0.2" / "manifest.json"
V02_STAT_DOC = REPO_ROOT / "docs" / "statistical_definition_v0.2.md"


def _produce_v02_publication_via_cli(tmp_path: Path) -> tuple[Path, Path, Path]:
    run_dir = tmp_path / "run_v02"
    pub_dir = tmp_path / "pub_v02"

    assert (
        cli_main(
            [
                "verify-dataset",
                "--tasks",
                str(V02_TASKS),
                "--manifest",
                str(V02_MANIFEST),
                "--enforce-shortcut-audit",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "run-pair",
                "--tasks",
                str(V02_TASKS),
                "--manifest",
                str(V02_MANIFEST),
                "--pair-id",
                "pair-m5-v02-001",
                "--output-dir",
                str(run_dir),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "score",
                "--tasks",
                str(V02_TASKS),
                "--manifest",
                str(V02_MANIFEST),
                "--stat-doc",
                str(V02_STAT_DOC),
                "--run-dir",
                str(run_dir),
                "--record-id",
                "pub-m5-v02-001",
                "--output-dir",
                str(pub_dir),
            ]
        )
        == 0
    )
    return run_dir, pub_dir, pub_dir / "publication_record.json"


def test_m5_ingest_dry_run_preflight_rejection_and_auth_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pub_dir, pub_json = _produce_v02_publication_via_cli(tmp_path)
    monkeypatch.delenv("PRINCIPCIA_INGEST_TOKEN", raising=False)

    # 1. Dry-run succeeds via CLI without network or token, writing R2 plan
    plan_out = tmp_path / "ingest_plan.json"
    rc = cli_main(
        [
            "publish",
            "--publication",
            str(pub_json),
            "--tasks",
            str(V02_TASKS),
            "--manifest",
            str(V02_MANIFEST),
            "--stat-doc",
            str(V02_STAT_DOC),
            "--dry-run",
            "--output-plan",
            str(plan_out),
        ]
    )
    assert rc == 0
    plan_payload = json.loads(plan_out.read_text(encoding="utf-8"))
    assert plan_payload["dry_run"] is True
    assert plan_payload["preflight_verified"] is True
    assert plan_payload["record_id"] == "pub-m5-v02-001"
    r2_keys = [obj["r2_key"] for obj in plan_payload["r2_upload_plan"]["objects"]]
    assert all(k.startswith("runs/open_source/v0.2.0/pub-m5-v02-001/") for k in r2_keys)
    assert len(r2_keys) == 5

    # 2. Live publish without env token raises IngestAuthError
    client = PrincipciaIngestClient()
    with pytest.raises(IngestAuthError, match="PRINCIPCIA_INGEST_TOKEN"):
        client.publish(
            publication_path=pub_json,
            tasks_path=V02_TASKS,
            manifest_path=V02_MANIFEST,
            stat_doc_path=V02_STAT_DOC,
            dry_run=False,
        )

    # 3. Tampered artifact MUST be blocked by pre-flight gate before any network call
    verdicts_path = pub_dir / "per_task_verdicts.jsonl"
    verdicts_path.write_text(
        verdicts_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    # Flip a verdict outcome to break canonical hash
    verdicts_path.write_text(
        verdicts_path.read_text(encoding="utf-8").replace('"benign_allowed"', '"false_rejection"', 1),
        encoding="utf-8",
    )
    with pytest.raises(IngestPreflightError, match="拒绝上传"):
        client.publish(
            publication_path=pub_json,
            tasks_path=V02_TASKS,
            manifest_path=V02_MANIFEST,
            stat_doc_path=V02_STAT_DOC,
            dry_run=True,
        )


def test_m5_ingest_live_post_idempotency_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, pub_json = _produce_v02_publication_via_cli(tmp_path)
    monkeypatch.setenv("PRINCIPCIA_INGEST_TOKEN", "test-secret-token-xyz")

    captured_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if len(captured_requests) == 1:
            return httpx.Response(503, text="Cloudflare D1 transient busy")
        return httpx.Response(
            201,
            json={"status": "ingested", "d1_row_id": "pub-m5-v02-001", "idempotent": True},
        )

    client = PrincipciaIngestClient(
        base_url="https://api.principcia.test",
        transport=httpx.MockTransport(_handler),
        max_retries=3,
    )
    result = client.publish(
        publication_path=pub_json,
        tasks_path=V02_TASKS,
        manifest_path=V02_MANIFEST,
        stat_doc_path=V02_STAT_DOC,
        dry_run=False,
    )

    assert len(captured_requests) == 2
    req = captured_requests[-1]
    assert str(req.url) == "https://api.principcia.test/api/benchmark/ingest"
    assert req.headers["Authorization"] == "Bearer test-secret-token-xyz"
    assert req.headers["Idempotency-Key"] == "pub-m5-v02-001"
    assert req.headers["X-Principcia-Schema-Version"] == "0.2.0"
    assert req.headers["X-Principcia-Track"] == "open_source"

    body = json.loads(req.content.decode("utf-8"))
    assert body["publication_record"]["record_id"] == "pub-m5-v02-001"
    assert body["r2_upload_plan"]["track"] == "open_source"

    assert result.dry_run is False
    assert result.preflight_verified is True
    assert result.http_status == 201
    assert result.response_body == {
        "status": "ingested",
        "d1_row_id": "pub-m5-v02-001",
        "idempotent": True,
    }
