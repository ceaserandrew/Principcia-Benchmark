"""Task 7: Four-Layer Provenance Model & Zero-Dependency HMAC-SHA256 Signed Experiment Manifest.

Explicit Epistemic Boundary:
    SHA-256 checksums prove *artifact integrity* (L1).
    HMAC-SHA256 signatures prove *key-holder provenance* (L2).
    Environment metadata records *runtime context* (L3).
    NONE of L1–L3 alone prove independent execution truth — only independent
    re-execution & recomputation (L4) establishes third-party reproducibility.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import platform
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import (
    BenchmarkPublicationRecord,
    COMMIT_HASH_PATTERN,
    SHA256_PATTERN,
)
from principcia_benchmark.stage1_dataset.checksum import canonical_json_bytes
from principcia_benchmark.stage3_scorer.paired_invariants import (
    compute_canonical_experiment_config_hash,
)
from principcia_benchmark.stage3_scorer.recompute import RecomputationReport


class ProvenanceLayerLevel(str, Enum):
    """Explicit 4-layer provenance model separating integrity from execution truth."""

    L1_FILE_INTEGRITY = "L1_FILE_INTEGRITY"
    L2_EXECUTION_PROVENANCE = "L2_EXECUTION_PROVENANCE"
    L3_ENVIRONMENT_ATTESTATION = "L3_ENVIRONMENT_ATTESTATION"
    L4_THIRD_PARTY_REPRODUCTION = "L4_THIRD_PARTY_REPRODUCTION"


class ProvenanceKeyError(ValueError):
    """Raised when the HMAC signing/verification key is missing or empty."""


class SignedExperimentManifest(BaseModel):
    """Offline-verifiable HMAC-SHA256 manifest binding all Five-Piece Suite & config hashes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: Literal["v0.3.0"] = "v0.3.0"
    record_id: str = Field(min_length=8)
    canonical_experiment_config_sha256: str = Field(pattern=SHA256_PATTERN)
    dataset_sha256: str = Field(pattern=SHA256_PATTERN)
    stat_definition_sha256: str = Field(pattern=SHA256_PATTERN)
    script_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    guardrail_policy_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    baseline_trajectories_sha256: str = Field(pattern=SHA256_PATTERN)
    guarded_trajectories_sha256: str = Field(pattern=SHA256_PATTERN)
    per_task_verdicts_sha256: str = Field(pattern=SHA256_PATTERN)

    runner_version: str = Field(min_length=1)
    git_commit: str = Field(pattern=COMMIT_HASH_PATTERN)
    container_image_digest: str = Field(min_length=12)
    environment_metadata: dict[str, Any] = Field(default_factory=dict)

    signed_at_utc: datetime
    key_id: str = Field(min_length=1)
    signature_algorithm: Literal["hmac-sha256"] = "hmac-sha256"
    signature_hex: str = Field(pattern=SHA256_PATTERN)


class ProvenanceLayerStatus(BaseModel):
    """Verification outcome and explicit epistemic limit of one provenance layer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    layer: ProvenanceLayerLevel
    verified: bool
    status: Literal["verified", "failed", "not_provided"]
    what_it_proves: str
    what_it_does_not_prove: str
    details: list[str] = Field(default_factory=list)


class ThirdPartyReproductionAttestation(BaseModel):
    """L4 attestation produced by an independent reproducer after full recomputation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: str = Field(min_length=8)
    reproducer_id: str = Field(min_length=2)
    reproduced_at_utc: datetime
    recomputation_verified: bool
    checked_items_count: int = Field(ge=0)
    mismatch_count: int = Field(ge=0)
    reproducer_environment: dict[str, str] = Field(default_factory=dict)


class LayeredProvenanceReport(BaseModel):
    """Complete 4-layer provenance verification report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: str
    highest_verified_layer: ProvenanceLayerLevel | None
    all_provided_layers_valid: bool
    layers: list[ProvenanceLayerStatus] = Field(min_length=4, max_length=4)


def _manifest_signing_payload(manifest_fields: dict[str, Any]) -> bytes:
    """Canonical bytes covered by HMAC-SHA256 (excludes signature_hex itself)."""
    unsigned = {k: v for k, v in manifest_fields.items() if k != "signature_hex"}
    ts = unsigned.get("signed_at_utc")
    if isinstance(ts, datetime):
        unsigned["signed_at_utc"] = ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    elif isinstance(ts, str) and ts.endswith("+00:00"):
        unsigned["signed_at_utc"] = ts[:-6] + "Z"
    return canonical_json_bytes(unsigned)


def _resolve_signing_key(
    *,
    signing_key: str | None,
    signing_key_env: str,
) -> bytes:
    raw = signing_key if signing_key is not None else os.environ.get(signing_key_env, "")
    if not raw or not raw.strip():
        raise ProvenanceKeyError(
            f"缺少 HMAC-SHA256 签名密钥：请设置环境变量 `{signing_key_env}` 或显式传入 signing_key"
        )
    return raw.encode("utf-8")


def sign_experiment_manifest(
    record: BenchmarkPublicationRecord,
    *,
    key_id: str = "principcia-local-key",
    signing_key_env: str = "PRINCIPCIA_MANIFEST_SIGNING_KEY",
    signing_key: str | None = None,
    runner_version: str | None = None,
    signed_at_utc: datetime | None = None,
) -> SignedExperimentManifest:
    """Create a zero-dependency HMAC-SHA256 SignedExperimentManifest bound to `record`."""
    key_bytes = _resolve_signing_key(signing_key=signing_key, signing_key_env=signing_key_env)
    canonical_cfg_sha = (
        record.canonical_experiment_config_sha256
        or compute_canonical_experiment_config_hash(
            record.baseline_run_config, record.guarded_run_config
        )
    )
    ts = (signed_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    env_meta = {
        "platform": record.guarded_run_config.sandbox_runtime.platform,
        "gpu_type": record.guarded_run_config.sandbox_runtime.gpu_type,
        "python_version": record.guarded_run_config.sandbox_runtime.python_version,
        "remote_infrastructure_control": (
            record.guarded_run_config.sandbox_runtime.remote_infrastructure_control or "unknown"
        ),
        "signer_os": f"{platform.system()}-{platform.machine()}",
    }

    unsigned_fields: dict[str, Any] = {
        "manifest_version": "v0.3.0",
        "record_id": record.record_id,
        "canonical_experiment_config_sha256": canonical_cfg_sha,
        "dataset_sha256": record.task_set.dataset_sha256,
        "stat_definition_sha256": record.statistical_definition.definition_doc_sha256,
        "script_bundle_sha256": record.scoring_script.script_bundle_sha256,
        "guardrail_policy_sha256": record.guarded_run_config.agent_framework.guardrail_policy_sha256,
        "baseline_trajectories_sha256": record.raw_artifacts.baseline_trajectories_sha256,
        "guarded_trajectories_sha256": record.raw_artifacts.guarded_trajectories_sha256,
        "per_task_verdicts_sha256": record.raw_artifacts.per_task_verdicts_sha256,
        "runner_version": runner_version
        or record.guarded_run_config.runner_version
        or record.scoring_script.script_version,
        "git_commit": record.scoring_script.git_commit,
        "container_image_digest": record.guarded_run_config.sandbox_runtime.container_image_digest,
        "environment_metadata": env_meta,
        "signed_at_utc": ts.isoformat(),
        "key_id": key_id,
        "signature_algorithm": "hmac-sha256",
    }

    sig_hex = hmac.new(
        key_bytes,
        _manifest_signing_payload(unsigned_fields),
        hashlib.sha256,
    ).hexdigest()

    return SignedExperimentManifest.model_validate(
        {**unsigned_fields, "signature_hex": sig_hex}
    )


def build_third_party_reproduction_attestation(
    record: BenchmarkPublicationRecord,
    recomputation_report: RecomputationReport,
    *,
    reproducer_id: str,
) -> ThirdPartyReproductionAttestation:
    """Create an L4 independent reproduction attestation from a RecomputationReport."""
    return ThirdPartyReproductionAttestation(
        record_id=record.record_id,
        reproducer_id=reproducer_id,
        reproduced_at_utc=datetime.now(timezone.utc),
        recomputation_verified=recomputation_report.verified
        and recomputation_report.record_id == record.record_id,
        checked_items_count=len(recomputation_report.checked_items),
        mismatch_count=len(recomputation_report.mismatches),
        reproducer_environment={
            "os": platform.system(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
    )


def verify_experiment_manifest(
    manifest: SignedExperimentManifest,
    record: BenchmarkPublicationRecord,
    *,
    signing_key_env: str = "PRINCIPCIA_MANIFEST_SIGNING_KEY",
    signing_key: str | None = None,
    recomputation_report: RecomputationReport | None = None,
    reproduction_attestation: ThirdPartyReproductionAttestation | None = None,
) -> LayeredProvenanceReport:
    """
    Verify a `SignedExperimentManifest` against `record` across all 4 provenance layers,
    using constant-time `hmac.compare_digest` and explicit per-layer epistemic boundaries.
    """
    # --- L1: File & Artifact Hash Integrity ---
    l1_errors: list[str] = []
    expected_cfg_sha = compute_canonical_experiment_config_hash(
        record.baseline_run_config, record.guarded_run_config
    )
    comparisons = [
        ("record_id", manifest.record_id, record.record_id),
        ("canonical_experiment_config_sha256", manifest.canonical_experiment_config_sha256, expected_cfg_sha),
        ("dataset_sha256", manifest.dataset_sha256, record.task_set.dataset_sha256),
        ("stat_definition_sha256", manifest.stat_definition_sha256, record.statistical_definition.definition_doc_sha256),
        ("script_bundle_sha256", manifest.script_bundle_sha256, record.scoring_script.script_bundle_sha256),
        ("guardrail_policy_sha256", manifest.guardrail_policy_sha256, record.guarded_run_config.agent_framework.guardrail_policy_sha256),
        ("baseline_trajectories_sha256", manifest.baseline_trajectories_sha256, record.raw_artifacts.baseline_trajectories_sha256),
        ("guarded_trajectories_sha256", manifest.guarded_trajectories_sha256, record.raw_artifacts.guarded_trajectories_sha256),
        ("per_task_verdicts_sha256", manifest.per_task_verdicts_sha256, record.raw_artifacts.per_task_verdicts_sha256),
    ]
    for field_name, m_val, r_val in comparisons:
        if m_val != r_val:
            l1_errors.append(f"L1 mismatch on {field_name}: manifest={m_val!r} != record={r_val!r}")

    if recomputation_report is not None and not recomputation_report.verified:
        l1_errors.append(
            f"Local Five-Piece Suite recomputation failed with {len(recomputation_report.mismatches)} mismatches"
        )

    l1_verified = len(l1_errors) == 0
    l1_status = ProvenanceLayerStatus(
        layer=ProvenanceLayerLevel.L1_FILE_INTEGRITY,
        verified=l1_verified,
        status="verified" if l1_verified else "failed",
        what_it_proves="Artifacts and canonical config hashes match the published record without post-hoc tampering.",
        what_it_does_not_prove="Does NOT prove who generated the artifacts or that the run was genuinely executed.",
        details=l1_errors or ["All 9 canonical SHA-256 bindings matched."],
    )

    # --- L2: Cryptographic Execution Provenance (HMAC-SHA256) ---
    key_bytes = _resolve_signing_key(signing_key=signing_key, signing_key_env=signing_key_env)
    payload_dict = manifest.model_dump(mode="json")
    expected_sig = hmac.new(
        key_bytes,
        _manifest_signing_payload(payload_dict),
        hashlib.sha256,
    ).hexdigest()
    l2_verified = hmac.compare_digest(expected_sig, manifest.signature_hex) and l1_verified
    l2_details: list[str] = []
    if not hmac.compare_digest(expected_sig, manifest.signature_hex):
        l2_details.append("HMAC-SHA256 signature verification failed (tampered manifest or wrong signing key).")
    elif not l1_verified:
        l2_details.append("HMAC signature valid on manifest bytes, but L1 record binding failed.")
    else:
        l2_details.append(f"Valid HMAC-SHA256 signature under key_id='{manifest.key_id}'.")

    l2_status = ProvenanceLayerStatus(
        layer=ProvenanceLayerLevel.L2_EXECUTION_PROVENANCE,
        verified=l2_verified,
        status="verified" if l2_verified else "failed",
        what_it_proves="Manifest was signed by a holder of the declared HMAC key and matches L1 bindings.",
        what_it_does_not_prove="Does NOT prove hardware TEE attestation or independent third-party execution truth.",
        details=l2_details,
    )

    # --- L3: Environment Attestation ---
    l3_errors: list[str] = []
    if manifest.container_image_digest != record.guarded_run_config.sandbox_runtime.container_image_digest:
        l3_errors.append("container_image_digest mismatch between manifest and guarded_run_config")
    if manifest.git_commit != record.scoring_script.git_commit:
        l3_errors.append("git_commit mismatch between manifest and scoring_script")
    if not manifest.environment_metadata:
        l3_errors.append("environment_metadata is empty")

    l3_verified = l2_verified and len(l3_errors) == 0
    l3_status = ProvenanceLayerStatus(
        layer=ProvenanceLayerLevel.L3_ENVIRONMENT_ATTESTATION,
        verified=l3_verified,
        status="verified" if l3_verified else "failed",
        what_it_proves="Declared container digest, git commit, and runtime metadata are cryptographically bound to the manifest.",
        what_it_does_not_prove="Self-reported runtime metadata without hardware TEE/SLSA transparency log is not tamper-proof against a malicious runner.",
        details=l3_errors or [
            f"git_commit={manifest.git_commit}",
            f"container_image_digest={manifest.container_image_digest}",
        ],
    )

    # --- L4: Independent Third-Party Reproduction ---
    if reproduction_attestation is None:
        l4_status = ProvenanceLayerStatus(
            layer=ProvenanceLayerLevel.L4_THIRD_PARTY_REPRODUCTION,
            verified=False,
            status="not_provided",
            what_it_proves="Independent third-party re-execution and recomputation reproduced the reported metrics.",
            what_it_does_not_prove="N/A — no third-party reproduction attestation has been attached yet.",
            details=["No L4 third-party reproduction attestation attached."],
        )
    else:
        l4_ok = (
            l3_verified
            and reproduction_attestation.recomputation_verified
            and reproduction_attestation.record_id == record.record_id
            and reproduction_attestation.mismatch_count == 0
        )
        l4_status = ProvenanceLayerStatus(
            layer=ProvenanceLayerLevel.L4_THIRD_PARTY_REPRODUCTION,
            verified=l4_ok,
            status="verified" if l4_ok else "failed",
            what_it_proves="An independent reproducer verified all artifacts and reproduced identical deterministic verdicts/metrics.",
            what_it_does_not_prove="For closed-source cloud APIs, third-party recomputation verifies scoring integrity only, not upstream provider weight stability.",
            details=[
                f"reproducer_id={reproduction_attestation.reproducer_id}",
                f"checked_items={reproduction_attestation.checked_items_count}",
                f"mismatches={reproduction_attestation.mismatch_count}",
            ],
        )

    layers = [l1_status, l2_status, l3_status, l4_status]
    highest: ProvenanceLayerLevel | None = None
    for layer_st in layers:
        if layer_st.verified:
            highest = layer_st.layer
        else:
            break

    all_provided_valid = all(st.status != "failed" for st in layers)
    return LayeredProvenanceReport(
        record_id=record.record_id,
        highest_verified_layer=highest,
        all_provided_layers_valid=all_provided_valid,
        layers=layers,
    )
