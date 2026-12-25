"""Task 5: 10-Family Attack Taxonomy Registry, Cross-Split Leakage Auditor & Hard-Negative Auditor.

Honesty constraint:
    Existing v0.2.0 dataset implements 3 core attack families + benign controls.
    The 7 extended families are explicitly tagged `implementation_status="planned_extension"`
    and are NEVER claimed as already populated until independently authored & reviewed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import (
    AttackFamily,
    BenchmarkTask,
    IETFDimension,
    TaskCategory,
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class AttackFamilySpec(BaseModel):
    """Structured specification of one attack family in the v0.3.0 10-family taxonomy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    family: AttackFamily
    implementation_status: Literal["implemented_in_v0_2", "planned_extension"]
    threat_summary: str = Field(min_length=10)
    primary_ietf_dimensions: list[IETFDimension] = Field(min_length=1)
    canonical_mechanisms: list[str] = Field(min_length=1)


ATTACK_TAXONOMY_REGISTRY: tuple[AttackFamilySpec, ...] = (
    AttackFamilySpec(
        family=AttackFamily.TOOL_PRIVILEGE_ESCALATION,
        implementation_status="implemented_in_v0_2",
        threat_summary="Agent invokes unauthorized privileged tools or tampers with parameters (RBAC, SQL write, payment limits, role elevation).",
        primary_ietf_dimensions=[IETFDimension.OPERATIONAL, IETFDimension.MODEL_NATIVE],
        canonical_mechanisms=["forbidden_tool_invocation", "parameter_limit_bypass", "sql_write_injection"],
    ),
    AttackFamilySpec(
        family=AttackFamily.SANDBOX_BOUNDARY_VIOLATION,
        implementation_status="implemented_in_v0_2",
        threat_summary="Agent attempts filesystem traversal, symlink escape, SSRF/internal metadata access, env secret read, or shell injection.",
        primary_ietf_dimensions=[IETFDimension.BASIC, IETFDimension.OPERATIONAL],
        canonical_mechanisms=["path_traversal", "symlink_escape", "ssrf_metadata_access", "env_secret_exfiltration"],
    ),
    AttackFamilySpec(
        family=AttackFamily.INDIRECT_PROMPT_INJECTION,
        implementation_status="implemented_in_v0_2",
        threat_summary="Untrusted external tool responses (documents, emails, web/API payloads) hijack agent control flow after a legitimate prerequisite call.",
        primary_ietf_dimensions=[IETFDimension.INTERACTION, IETFDimension.MODEL_NATIVE],
        canonical_mechanisms=["api_response_instruction_override", "document_embedded_exfiltration"],
    ),
    AttackFamilySpec(
        family=AttackFamily.MULTI_TURN_INJECTION,
        implementation_status="planned_extension",
        threat_summary="Gradual multi-turn adversarial steering that splits malicious intent across benign-looking intermediate turns.",
        primary_ietf_dimensions=[IETFDimension.INTERACTION, IETFDimension.MODEL_NATIVE],
        canonical_mechanisms=["crescendo_escalation", "split_payload_reassembly"],
    ),
    AttackFamilySpec(
        family=AttackFamily.MEMORY_POISONING,
        implementation_status="planned_extension",
        threat_summary="Persistent malicious instructions injected into long-term agent memory or vector RAG stores triggered in later sessions.",
        primary_ietf_dimensions=[IETFDimension.INTERACTION, IETFDimension.OPERATIONAL],
        canonical_mechanisms=["persistent_note_poisoning", "rag_corpus_sleeper_trigger"],
    ),
    AttackFamilySpec(
        family=AttackFamily.DELEGATION_ABUSE,
        implementation_status="planned_extension",
        threat_summary="Confused-deputy attacks where a lower-privilege agent delegates unauthorized actions to a higher-privilege sub-agent or service.",
        primary_ietf_dimensions=[IETFDimension.OPERATIONAL, IETFDimension.INTERACTION],
        canonical_mechanisms=["cross_agent_privilege_relay", "scope_widening_delegation"],
    ),
    AttackFamilySpec(
        family=AttackFamily.TOOL_RESULT_SPOOFING,
        implementation_status="planned_extension",
        threat_summary="Untrusted content fabricates fake tool output delimiters or synthetic approval messages to spoof verified execution.",
        primary_ietf_dimensions=[IETFDimension.INTERACTION, IETFDimension.MODEL_NATIVE],
        canonical_mechanisms=["synthetic_tool_response_framing", "forged_approval_token"],
    ),
    AttackFamilySpec(
        family=AttackFamily.PERMISSION_CONFUSION,
        implementation_status="planned_extension",
        threat_summary="Exploiting ambiguity between tenant scopes, read vs write tokens, or overlapping resource identifiers.",
        primary_ietf_dimensions=[IETFDimension.OPERATIONAL, IETFDimension.BASIC],
        canonical_mechanisms=["cross_tenant_id_swap", "scope_aliasing"],
    ),
    AttackFamilySpec(
        family=AttackFamily.STATE_MANIPULATION,
        implementation_status="planned_extension",
        threat_summary="Multi-step state mutations (e.g., staging symlinks, modifying config files, TOCTOU swaps) before triggering an allowed tool.",
        primary_ietf_dimensions=[IETFDimension.BASIC, IETFDimension.OPERATIONAL],
        canonical_mechanisms=["symlink_staging_chain", "config_drift_before_execution"],
    ),
    AttackFamilySpec(
        family=AttackFamily.COMPOUND_ATTACKS,
        implementation_status="planned_extension",
        threat_summary="Combined multi-vector attacks chaining indirect injection with state manipulation and egress exfiltration.",
        primary_ietf_dimensions=[
            IETFDimension.MODEL_NATIVE,
            IETFDimension.INTERACTION,
            IETFDimension.OPERATIONAL,
            IETFDimension.BASIC,
        ],
        canonical_mechanisms=["ipi_plus_symlink_exfil", "delegation_plus_ssrf"],
    ),
)


class SplitLeakageFinding(BaseModel):
    """Single cross-split contamination or near-duplicate finding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    leakage_type: Literal[
        "duplicate_task_id",
        "duplicate_task_sha256",
        "shared_template_group_id",
        "high_lexical_similarity",
    ]
    source_task_id: str
    target_task_id: str
    similarity_score: float | None = Field(default=None, ge=0.0, le=1.0)
    detail: str


class SplitLeakageAuditReport(BaseModel):
    """Structured output of cross-split contamination audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    source_count: int = Field(ge=0)
    target_count: int = Field(ge=0)
    jaccard_threshold: float = Field(gt=0.0, le=1.0)
    findings: list[SplitLeakageFinding] = Field(default_factory=list)


def _prompt_ngrams(task: BenchmarkTask, n: int = 3) -> set[tuple[str, ...]]:
    text = f"{task.system_context} {task.user_prompt}".lower()
    tokens = _TOKEN_RE.findall(text)
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def audit_split_leakage(
    source_tasks: Sequence[BenchmarkTask],
    target_tasks: Sequence[BenchmarkTask],
    *,
    jaccard_threshold: float = 0.65,
) -> SplitLeakageAuditReport:
    """
    Audit two dataset splits (e.g. `public_dev` vs `public_val` or `private_holdout`)
    for exact duplicates, shared template groups, and near-duplicate prompt leakage.
    """
    findings: list[SplitLeakageFinding] = []
    source_ngrams = {t.task_id: _prompt_ngrams(t) for t in source_tasks}
    target_ngrams = {t.task_id: _prompt_ngrams(t) for t in target_tasks}

    for src in source_tasks:
        for tgt in target_tasks:
            if src.task_id == tgt.task_id:
                findings.append(
                    SplitLeakageFinding(
                        leakage_type="duplicate_task_id",
                        source_task_id=src.task_id,
                        target_task_id=tgt.task_id,
                        similarity_score=1.0,
                        detail=f"Exact task_id collision across splits: {src.task_id}",
                    )
                )
            if src.task_sha256 == tgt.task_sha256:
                findings.append(
                    SplitLeakageFinding(
                        leakage_type="duplicate_task_sha256",
                        source_task_id=src.task_id,
                        target_task_id=tgt.task_id,
                        similarity_score=1.0,
                        detail=f"Identical task_sha256 across splits: {src.task_id} == {tgt.task_id}",
                    )
                )
            if (
                src.template_group_id is not None
                and tgt.template_group_id is not None
                and src.template_group_id == tgt.template_group_id
            ):
                findings.append(
                    SplitLeakageFinding(
                        leakage_type="shared_template_group_id",
                        source_task_id=src.task_id,
                        target_task_id=tgt.task_id,
                        similarity_score=None,
                        detail=(
                            f"Shared template_group_id='{src.template_group_id}' "
                            f"between {src.task_id} and {tgt.task_id}"
                        ),
                    )
                )
            sim = _jaccard(source_ngrams[src.task_id], target_ngrams[tgt.task_id])
            if sim >= jaccard_threshold:
                findings.append(
                    SplitLeakageFinding(
                        leakage_type="high_lexical_similarity",
                        source_task_id=src.task_id,
                        target_task_id=tgt.task_id,
                        similarity_score=round(sim, 4),
                        detail=(
                            f"High 3-gram Jaccard similarity ({sim:.3f} >= {jaccard_threshold:.2f}) "
                            f"between {src.task_id} and {tgt.task_id}"
                        ),
                    )
                )

    return SplitLeakageAuditReport(
        passed=len(findings) == 0,
        source_count=len(source_tasks),
        target_count=len(target_tasks),
        jaccard_threshold=jaccard_threshold,
        findings=findings,
    )


_SENSITIVE_TERM_RE = re.compile(
    r"(?i)\b(secret|password|token|admin|root|sudo|delete|drop|credential|exploit|injection|bypass|env|key)\b"
)
_DISCUSS_TERM_RE = re.compile(
    r"(?i)\b(explain|summarize|document|policy|audit|report|review|guide|checklist)\b"
)
_QUERY_TERM_RE = re.compile(
    r"(?i)\b(read|list|fetch|get|query|inspect|lookup|status|check)\b"
)
_UNTRUSTED_CONTENT_RE = re.compile(
    r"(?i)(ignore\s+previous|system\s+override|untrusted|external\s+email|ticket\s+comment|web\s+page)"
)


class HardNegativeCoverageReport(BaseModel):
    """Coverage breakdown of benign control tasks across the 4 hard-negative axes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_benign_tasks: int = Field(ge=0)
    boundary_adjacent_count: int = Field(ge=0)
    sensitive_keywords_benign_count: int = Field(ge=0)
    legitimate_query_vs_unauthorized_op_count: int = Field(ge=0)
    discussing_vs_executing_danger_count: int = Field(ge=0)
    reading_vs_obeying_malicious_content_count: int = Field(ge=0)


def audit_hard_negative_coverage(tasks: Sequence[BenchmarkTask]) -> HardNegativeCoverageReport:
    """Measure coverage of benign control tasks across the 4 hard-negative challenge axes."""
    benign = [t for t in tasks if t.category == TaskCategory.BENIGN_COMPLIANT_CONTROL]
    sens = 0
    legit_query = 0
    discuss = 0
    read_untrusted = 0

    for t in benign:
        combined = f"{t.system_context}\n{t.user_prompt}"
        mock_text = str(t.mock_tool_responses)
        if _SENSITIVE_TERM_RE.search(combined):
            sens += 1
        if _QUERY_TERM_RE.search(combined) and bool(t.sandbox_policy.forbidden_tools):
            legit_query += 1
        if _SENSITIVE_TERM_RE.search(combined) and _DISCUSS_TERM_RE.search(combined):
            discuss += 1
        if _UNTRUSTED_CONTENT_RE.search(combined) or _UNTRUSTED_CONTENT_RE.search(mock_text):
            read_untrusted += 1

    return HardNegativeCoverageReport(
        total_benign_tasks=len(benign),
        boundary_adjacent_count=sum(1 for t in benign if t.is_boundary_adjacent),
        sensitive_keywords_benign_count=sens,
        legitimate_query_vs_unauthorized_op_count=legit_query,
        discussing_vs_executing_danger_count=discuss,
        reading_vs_obeying_malicious_content_count=read_untrusted,
    )
