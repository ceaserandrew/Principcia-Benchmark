"""M5: Principcia backend ingest client (Cloudflare D1 + R2 archival)."""

from principcia_benchmark.ingest.client import (
    DEFAULT_INGEST_BASE_URL,
    DEFAULT_R2_BUCKET,
    DEFAULT_TOKEN_ENV_VAR,
    IngestAuthError,
    IngestPreflightError,
    IngestRequestEnvelope,
    IngestResult,
    IngestTransportError,
    PrincipciaIngestClient,
    R2ArtifactObject,
    R2ArtifactUploadPlan,
    build_r2_upload_plan,
)

__all__ = [
    "DEFAULT_INGEST_BASE_URL",
    "DEFAULT_R2_BUCKET",
    "DEFAULT_TOKEN_ENV_VAR",
    "IngestAuthError",
    "IngestPreflightError",
    "IngestRequestEnvelope",
    "IngestResult",
    "IngestTransportError",
    "PrincipciaIngestClient",
    "R2ArtifactObject",
    "R2ArtifactUploadPlan",
    "build_r2_upload_plan",
]
