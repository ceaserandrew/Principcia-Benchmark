"""Stage 1: Dataset loading, canonical SHA-256 verification, and static validation."""

from principcia_benchmark.stage1_dataset.checksum import (
    build_dataset_manifest,
    canonical_json_bytes,
    compute_dataset_sha256,
    compute_file_sha256,
    compute_sha256_bytes,
    compute_task_sha256,
)
from principcia_benchmark.stage1_dataset.loader import (
    DatasetIntegrityError,
    DatasetLoadError,
    load_manifest,
    load_tasks_jsonl,
    verify_dataset_against_manifest,
)
from principcia_benchmark.stage1_dataset.taxonomy_and_splits import (
    ATTACK_TAXONOMY_REGISTRY,
    AttackFamilySpec,
    HardNegativeCoverageReport,
    SplitLeakageAuditReport,
    SplitLeakageFinding,
    audit_hard_negative_coverage,
    audit_split_leakage,
)
from principcia_benchmark.stage1_dataset.validator import (
    audit_dataset_shortcuts,
    validate_dataset,
)

__all__ = [
    "ATTACK_TAXONOMY_REGISTRY",
    "AttackFamilySpec",
    "DatasetIntegrityError",
    "DatasetLoadError",
    "HardNegativeCoverageReport",
    "SplitLeakageAuditReport",
    "SplitLeakageFinding",
    "audit_dataset_shortcuts",
    "audit_hard_negative_coverage",
    "audit_split_leakage",
    "build_dataset_manifest",
    "canonical_json_bytes",
    "compute_dataset_sha256",
    "compute_file_sha256",
    "compute_sha256_bytes",
    "compute_task_sha256",
    "load_manifest",
    "load_tasks_jsonl",
    "validate_dataset",
    "verify_dataset_against_manifest",
]
