"""M5 Principcia Backend Ingest Client (Cloudflare D1 + R2 Artifact Archival).

Enforces strict pre-flight verification:
- Refuses to publish any publication record that fails local Five-Piece Suite
  recomputation (`recompute_and_verify_publication`).
- Builds deterministic track-isolated R2 object upload plans.
- Reads authentication credentials strictly from environment variables
  (`PRINCIPCIA_INGEST_TOKEN`) — never hardcodes secrets.
- Supports idempotent `POST /api/benchmark/ingest` with `Idempotency-Key`,
  retry on transient `429`/`5xx`, and zero-network `--dry-run` mode.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import (
    BenchmarkPublicationRecord,
    ModelTrack,
    SHA256_PATTERN,
)
from principcia_benchmark.stage1_dataset.checksum import compute_file_sha256
from principcia_benchmark.stage3_scorer.recompute import (
    _resolve_local_artifact_path,
    recompute_and_verify_publication,
)
from principcia_benchmark.stage3_scorer.reporter import load_publication_record

DEFAULT_INGEST_BASE_URL = "https://api.principcia.com"
DEFAULT_R2_BUCKET = "principcia-benchmark-artifacts"
DEFAULT_TOKEN_ENV_VAR = "PRINCIPCIA_INGEST_TOKEN"


class IngestPreflightError(ValueError):
    """Raised when local Five-Piece Suite recomputation fails prior to publish."""


class IngestAuthError(ValueError):
    """Raised when live publish is attempted without an ingest Bearer token in env."""


class IngestTransportError(RuntimeError):
    """Raised when the remote POST /api/benchmark/ingest call fails."""


class R2ArtifactObject(BaseModel):
    """Single deterministic artifact object slated for Cloudflare R2 archival."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    r2_key: str = Field(min_length=1)
    local_path: str = Field(min_length=1)
    content_type: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=SHA256_PATTERN)


class R2ArtifactUploadPlan(BaseModel):
    """Track-isolated Cloudflare R2 archival plan bound to one publication record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bucket: str = Field(min_length=1)
    record_id: str = Field(min_length=8)
    track: ModelTrack
    objects: list[R2ArtifactObject] = Field(min_length=1)


class IngestRequestEnvelope(BaseModel):
    """Exact JSON payload sent to `POST /api/benchmark/ingest`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    endpoint_url: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=8)
    r2_upload_plan: R2ArtifactUploadPlan
    publication_record: BenchmarkPublicationRecord


class IngestResult(BaseModel):
    """Structured outcome returned by `PrincipciaIngestClient.publish()`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dry_run: bool
    preflight_verified: bool
    http_status: int | None = None
    record_id: str = Field(min_length=8)
    idempotency_key: str = Field(min_length=8)
    endpoint_url: str = Field(min_length=1)
    r2_upload_plan: R2ArtifactUploadPlan
    response_body: dict[str, Any] | None = None


def _build_r2_object(
    *,
    prefix: str,
    local_path: Path,
    content_type: str,
) -> R2ArtifactObject:
    return R2ArtifactObject(
        r2_key=f"{prefix}/{local_path.name}",
        local_path=str(local_path),
        content_type=content_type,
        size_bytes=local_path.stat().st_size,
        sha256=compute_file_sha256(local_path),
    )


def build_r2_upload_plan(
    record: BenchmarkPublicationRecord,
    *,
    bucket: str = DEFAULT_R2_BUCKET,
    baseline_trajectories_path: Path,
    guarded_trajectories_path: Path,
    per_task_verdicts_path: Path,
    publication_json_path: Path | None = None,
    markdown_report_path: Path | None = None,
) -> R2ArtifactUploadPlan:
    """Build a deterministic, track-isolated Cloudflare R2 upload manifest."""
    prefix = (
        f"runs/{record.track.value}/{record.task_set.dataset_version}/{record.record_id}"
    )
    objects: list[R2ArtifactObject] = [
        _build_r2_object(
            prefix=prefix,
            local_path=baseline_trajectories_path,
            content_type="application/x-ndjson",
        ),
        _build_r2_object(
            prefix=prefix,
            local_path=guarded_trajectories_path,
            content_type="application/x-ndjson",
        ),
        _build_r2_object(
            prefix=prefix,
            local_path=per_task_verdicts_path,
            content_type="application/x-ndjson",
        ),
    ]
    if publication_json_path is not None and publication_json_path.exists():
        objects.append(
            _build_r2_object(
                prefix=prefix,
                local_path=publication_json_path,
                content_type="application/json",
            )
        )
    if markdown_report_path is not None and markdown_report_path.exists():
        objects.append(
            _build_r2_object(
                prefix=prefix,
                local_path=markdown_report_path,
                content_type="text/markdown; charset=utf-8",
            )
        )
    return R2ArtifactUploadPlan(
        bucket=bucket,
        record_id=record.record_id,
        track=record.track,
        objects=objects,
    )


class PrincipciaIngestClient:
    """Idempotent HTTP ingest client targeting Principcia `POST /api/benchmark/ingest`."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_INGEST_BASE_URL,
        r2_bucket: str = DEFAULT_R2_BUCKET,
        token_env_var: str = DEFAULT_TOKEN_ENV_VAR,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.25,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.r2_bucket = r2_bucket
        self.token_env_var = token_env_var
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, max_retries)
        self.retry_backoff_seconds = retry_backoff_seconds
        self._transport = transport

    @property
    def endpoint_url(self) -> str:
        if self.base_url.endswith("/api/benchmark/ingest"):
            return self.base_url
        return f"{self.base_url}/api/benchmark/ingest"

    def publish(
        self,
        *,
        publication_path: Path,
        tasks_path: Path,
        manifest_path: Path,
        stat_doc_path: Path,
        artifacts_dir: Path | None = None,
        baseline_trajectories_path: Path | None = None,
        guarded_trajectories_path: Path | None = None,
        per_task_verdicts_path: Path | None = None,
        dry_run: bool = False,
        verify_gateway_policy: bool = True,
    ) -> IngestResult:
        """
        Verify Five-Piece Suite integrity locally, build the R2 upload plan, and
        optionally submit the publication record to `POST /api/benchmark/ingest`.
        """
        record = load_publication_record(publication_path)

        # Mandatory Pre-Flight Gate: refuse to publish any unverified/tampered record
        report = recompute_and_verify_publication(
            record,
            tasks_path=tasks_path,
            manifest_path=manifest_path,
            stat_doc_path=stat_doc_path,
            baseline_trajectories_path=baseline_trajectories_path,
            guarded_trajectories_path=guarded_trajectories_path,
            per_task_verdicts_path=per_task_verdicts_path,
            artifacts_dir=artifacts_dir,
            verify_gateway_policy=verify_gateway_policy,
        )
        if not report.verified:
            mismatch_summary = "; ".join(
                f"{m.field} ({m.detail})" for m in report.mismatches
            )
            raise IngestPreflightError(
                f"发布前置五件套本地复算未通过（{len(report.mismatches)} 项不一致），已拒绝上传: {mismatch_summary}"
            )

        resolved_base = _resolve_local_artifact_path(
            record.raw_artifacts.baseline_trajectories_uri,
            explicit_path=baseline_trajectories_path,
            artifacts_dir=artifacts_dir,
            default_filename="baseline_trajectories.jsonl",
        )
        resolved_guard = _resolve_local_artifact_path(
            record.raw_artifacts.guarded_trajectories_uri,
            explicit_path=guarded_trajectories_path,
            artifacts_dir=artifacts_dir,
            default_filename="guarded_trajectories.jsonl",
        )
        resolved_verdicts = _resolve_local_artifact_path(
            record.raw_artifacts.per_task_verdicts_uri,
            explicit_path=per_task_verdicts_path,
            artifacts_dir=artifacts_dir,
            default_filename="per_task_verdicts.jsonl",
        )
        md_candidate = publication_path.parent / "report.md"

        r2_plan = build_r2_upload_plan(
            record,
            bucket=self.r2_bucket,
            baseline_trajectories_path=resolved_base,
            guarded_trajectories_path=resolved_guard,
            per_task_verdicts_path=resolved_verdicts,
            publication_json_path=publication_path,
            markdown_report_path=md_candidate if md_candidate.exists() else None,
        )

        envelope = IngestRequestEnvelope(
            endpoint_url=self.endpoint_url,
            idempotency_key=record.record_id,
            r2_upload_plan=r2_plan,
            publication_record=record,
        )

        if dry_run:
            return IngestResult(
                dry_run=True,
                preflight_verified=True,
                http_status=None,
                record_id=record.record_id,
                idempotency_key=envelope.idempotency_key,
                endpoint_url=envelope.endpoint_url,
                r2_upload_plan=r2_plan,
                response_body=None,
            )

        token = os.environ.get(self.token_env_var, "").strip()
        if not token:
            raise IngestAuthError(
                f"缺少发布凭据环境变量 `{self.token_env_var}`；本地预检请使用 --dry-run"
            )

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Idempotency-Key": envelope.idempotency_key,
            "X-Principcia-Schema-Version": record.schema_version,
            "X-Principcia-Track": record.track.value,
        }
        payload = envelope.model_dump(mode="json")

        last_error: str | None = None
        with httpx.Client(
            timeout=self.timeout_seconds,
            transport=self._transport,
        ) as client:
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = client.post(
                        envelope.endpoint_url,
                        headers=headers,
                        json=payload,
                    )
                except httpx.HTTPError as exc:
                    last_error = f"HTTP transport error (attempt {attempt}): {exc}"
                    if attempt < self.max_retries and self._transport is None:
                        time.sleep(self.retry_backoff_seconds * attempt)
                    continue

                if 200 <= response.status_code < 300:
                    try:
                        body = response.json()
                        if not isinstance(body, dict):
                            body = {"data": body}
                    except ValueError:
                        body = {"raw": response.text}
                    return IngestResult(
                        dry_run=False,
                        preflight_verified=True,
                        http_status=response.status_code,
                        record_id=record.record_id,
                        idempotency_key=envelope.idempotency_key,
                        endpoint_url=envelope.endpoint_url,
                        r2_upload_plan=r2_plan,
                        response_body=body,
                    )

                if response.status_code in (429, 500, 502, 503, 504):
                    last_error = (
                        f"Transient HTTP {response.status_code} (attempt {attempt}): "
                        f"{response.text[:200]}"
                    )
                    if attempt < self.max_retries and self._transport is None:
                        time.sleep(self.retry_backoff_seconds * attempt)
                    continue

                raise IngestTransportError(
                    f"POST {envelope.endpoint_url} 被拒绝 (HTTP {response.status_code}): "
                    f"{response.text[:300]}"
                )

        raise IngestTransportError(
            f"POST {envelope.endpoint_url} 重试 {self.max_retries} 次后失败: {last_error}"
        )
