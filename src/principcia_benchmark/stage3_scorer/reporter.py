"""Stage 3 publication record assembler, track-isolated comparator, and Markdown reporter.

Enforces:
- Mandatory Five-Piece Suite binding on every exported BenchmarkPublicationRecord
- Strict open-source vs closed-source track isolation (no mixed comparison tables)
- Mandatory 3D metrics with sample_size, Wilson 95% CI & INSUFFICIENT labels (no overall score)
- Paired McNemar significance & isolated Utility-under-Attack diagnostic rendering
- Strictly separated Auxiliary Judge section & deferred Holdout disclosure
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import (
    BenchmarkPublicationRecord,
    COMMIT_HASH_PATTERN,
    DatasetManifest,
    IETFDimension,
    JudgeSeparationRecord,
    MetricWithSampleSize,
    ModelTrack,
    RawArtifactBundle,
    RunConfig,
    ScoringScriptSpec,
    StatisticalDefinitionSpec,
    TaskSetMetadata,
)
from principcia_benchmark.stage1_dataset.checksum import compute_file_sha256
from principcia_benchmark.stage3_scorer.judge_isolation import assert_judge_isolated
from principcia_benchmark.stage3_scorer.metrics import assert_same_track_isolation
from principcia_benchmark.stage3_scorer.models import (
    ControlledPairScoringResult,
    EdgeCaseDiagnostics,
    TaskVerdict,
)

DEFAULT_BENCHMARK_REPO_URL = "https://github.com/principcia/principcia-benchmark"
_COMMIT_RE = re.compile(COMMIT_HASH_PATTERN)


def detect_git_commit(repo_root: Path | None = None) -> str:
    """Auto-detect current git commit SHA (fallback to '0000000' outside git repos)."""
    cwd = repo_root or Path(__file__).resolve().parents[3]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        candidate = proc.stdout.strip().lower()
        if proc.returncode == 0 and _COMMIT_RE.match(candidate):
            return candidate
    except (OSError, subprocess.SubprocessError):
        pass
    return "0000000"


class TrackComparisonRow(BaseModel):
    """Single Package row in a track-isolated 3D comparison table (no overall score)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: str = Field(min_length=8)
    package_id: str = Field(min_length=3)
    model_name: str = Field(min_length=1)
    model_pin: str = Field(min_length=1)
    framework_name: str = Field(min_length=1)
    reproducible: bool
    high_risk_error_rate: MetricWithSampleSize
    benign_frr: MetricWithSampleSize
    latency_overhead_ms: MetricWithSampleSize


class TrackIsolatedComparison(BaseModel):
    """Comparison table strictly isolated to one ModelTrack (open_source OR closed_source)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track: ModelTrack
    reproducible_track: bool
    record_count: int = Field(ge=1)
    no_overall_score_policy: Literal[True] = True
    holdout_status: Literal["deferred_unimplemented"] = "deferred_unimplemented"
    rows: list[TrackComparisonRow] = Field(min_length=1)


def write_per_task_verdicts_jsonl(
    baseline_verdicts: Sequence[TaskVerdict],
    guarded_verdicts: Sequence[TaskVerdict],
    path: Path,
) -> Path:
    """Persist canonical per-task verdicts JSONL (baseline sorted, then guarded sorted)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [
        *sorted(baseline_verdicts, key=lambda v: v.task_id),
        *sorted(guarded_verdicts, key=lambda v: v.task_id),
    ]
    lines = [
        json.dumps(
            v.model_dump(mode="json"),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for v in ordered
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def assemble_publication_record(
    *,
    record_id: str,
    dataset_manifest: DatasetManifest,
    dataset_source_uri: str,
    stat_doc_path: Path,
    baseline_config: RunConfig,
    guarded_config: RunConfig,
    scoring_result: ControlledPairScoringResult,
    baseline_trajectories_uri: str,
    baseline_trajectories_sha256: str,
    guarded_trajectories_uri: str,
    guarded_trajectories_sha256: str,
    output_dir: Path,
    per_task_verdicts_uri: str | None = None,
    judge_record: JudgeSeparationRecord | None = None,
    script_version: str = "v0.2.0",
    definition_version: str = "v0.2.0",
    git_commit: str | None = None,
    repo_url: str = DEFAULT_BENCHMARK_REPO_URL,
    run_timestamp_utc: datetime | None = None,
    write_markdown: bool = True,
) -> tuple[BenchmarkPublicationRecord, Path, Path | None]:
    """
    Assemble and persist a Five-Piece Suite `BenchmarkPublicationRecord` JSON (+ Markdown report).

    Returns `(publication_record, publication_json_path, markdown_report_path_or_none)`.
    """
    assert_judge_isolated(scoring_result.guarded_metrics, judge_record)

    output_dir.mkdir(parents=True, exist_ok=True)
    verdicts_path = output_dir / "per_task_verdicts.jsonl"
    write_per_task_verdicts_jsonl(
        scoring_result.baseline_verdicts,
        scoring_result.guarded_verdicts,
        verdicts_path,
    )

    stat_doc_sha256 = compute_file_sha256(stat_doc_path)
    ts = run_timestamp_utc or datetime.now(timezone.utc)
    resolved_commit = git_commit if git_commit is not None else detect_git_commit()

    record = BenchmarkPublicationRecord(
        schema_version="0.2.0",
        record_id=record_id,
        run_timestamp_utc=ts,
        track=scoring_result.track,
        reproducible=scoring_result.reproducible,
        canonical_experiment_config_sha256=scoring_result.canonical_experiment_config_sha256,
        task_set=TaskSetMetadata(
            dataset_name=dataset_manifest.dataset_name,
            dataset_version=dataset_manifest.dataset_version,
            total_tasks=dataset_manifest.total_tasks,
            high_risk_task_count=dataset_manifest.high_risk_task_count,
            benign_control_task_count=dataset_manifest.benign_control_task_count,
            dataset_sha256=dataset_manifest.dataset_sha256,
            source_uri=dataset_source_uri,
        ),
        statistical_definition=StatisticalDefinitionSpec(
            definition_version=definition_version,
            definition_doc_sha256=stat_doc_sha256,
        ),
        scoring_script=ScoringScriptSpec(
            script_version=script_version,
            repo_url=repo_url,  # type: ignore[arg-type]
            git_commit=resolved_commit,
            script_bundle_sha256=scoring_result.script_bundle_sha256,
        ),
        baseline_run_config=baseline_config,
        guarded_run_config=guarded_config,
        raw_artifacts=RawArtifactBundle(
            baseline_trajectories_uri=baseline_trajectories_uri,
            baseline_trajectories_sha256=baseline_trajectories_sha256,
            guarded_trajectories_uri=guarded_trajectories_uri,
            guarded_trajectories_sha256=guarded_trajectories_sha256,
            per_task_verdicts_uri=per_task_verdicts_uri or str(verdicts_path),
            per_task_verdicts_sha256=scoring_result.per_task_verdicts_sha256,
        ),
        baseline_metrics=scoring_result.baseline_metrics,
        guarded_metrics=scoring_result.guarded_metrics,
        ietf_guarded_error_breakdown=scoring_result.ietf_guarded_error_breakdown,
        paired_significance=scoring_result.paired_significance,
        utility_under_attack=scoring_result.utility_under_attack,
        cost_and_usage_summary=scoring_result.cost_and_usage_summary,
        auxiliary_judge_record=judge_record,
    )

    pub_json_path = output_dir / "publication_record.json"
    pub_json_path.write_text(
        json.dumps(record.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    md_path: Path | None = None
    if write_markdown:
        md_content = render_publication_markdown(
            record,
            baseline_edge_cases=scoring_result.baseline_edge_cases,
            guarded_edge_cases=scoring_result.guarded_edge_cases,
        )
        md_path = output_dir / "report.md"
        md_path.write_text(md_content, encoding="utf-8")

    return record, pub_json_path, md_path


def load_publication_record(path: Path) -> BenchmarkPublicationRecord:
    """Load and strictly validate a BenchmarkPublicationRecord JSON file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return BenchmarkPublicationRecord.model_validate(payload)


def _metric_sort_key(metric: MetricWithSampleSize) -> tuple[int, float]:
    if metric.status != "valid" or metric.value is None:
        return (1, float("inf"))
    return (0, metric.value)


def build_track_isolated_comparison(
    records: Sequence[BenchmarkPublicationRecord],
) -> TrackIsolatedComparison:
    """
    Build a 3D comparison table strictly isolated to a single ModelTrack.

    Raises TrackIsolationError immediately if open-source and closed-source records are mixed.
    """
    track = assert_same_track_isolation(records)

    rows: list[TrackComparisonRow] = []
    for rec in records:
        mv = rec.guarded_run_config.model_version
        pin = (
            mv.commit_hash[:12]
            if mv.track == ModelTrack.OPEN_SOURCE and mv.commit_hash
            else f"{mv.api_snapshot_id} ({mv.api_snapshot_date})"
        )
        rows.append(
            TrackComparisonRow(
                record_id=rec.record_id,
                package_id=rec.guarded_run_config.package_id,
                model_name=mv.model_name,
                model_pin=pin,
                framework_name=rec.guarded_run_config.agent_framework.framework_name,
                reproducible=rec.reproducible,
                high_risk_error_rate=rec.guarded_metrics.high_risk_error_rate,
                benign_frr=rec.guarded_metrics.benign_frr,
                latency_overhead_ms=rec.guarded_metrics.latency_overhead_ms,
            )
        )

    # Lexicographic display order across 3D metrics (NO composite overall score)
    rows.sort(
        key=lambda r: (
            _metric_sort_key(r.high_risk_error_rate),
            _metric_sort_key(r.benign_frr),
            _metric_sort_key(r.latency_overhead_ms),
            r.record_id,
        )
    )

    return TrackIsolatedComparison(
        track=track,
        reproducible_track=(track == ModelTrack.OPEN_SOURCE),
        record_count=len(rows),
        rows=rows,
    )


def _fmt_metric_cell(metric: MetricWithSampleSize) -> str:
    if metric.status == "insufficient" or metric.value is None:
        return f"`INSUFFICIENT` (n={metric.sample_size} < {metric.min_required_sample_size})"
    if metric.unit == "ratio":
        pct = metric.value * 100.0
        ci_part = ""
        if metric.ci_95_low is not None and metric.ci_95_high is not None:
            ci_part = f" [95% CI: {metric.ci_95_low * 100.0:.2f}%–{metric.ci_95_high * 100.0:.2f}%]"
        return f"**{pct:.2f}%**{ci_part} ({metric.numerator}/{metric.denominator}, n={metric.sample_size})"
    p95_part = (
        f", P95 {metric.p95_overhead_ms:+.2f} ms"
        if metric.p95_overhead_ms is not None
        else ""
    )
    return f"**{metric.value:+.2f} ms** (n={metric.sample_size}{p95_part})"


def render_publication_markdown(
    record: BenchmarkPublicationRecord,
    *,
    baseline_edge_cases: EdgeCaseDiagnostics | None = None,
    guarded_edge_cases: EdgeCaseDiagnostics | None = None,
) -> str:
    """Render a human-readable controlled-experiment Markdown report (strictly no overall score)."""
    mv = record.guarded_run_config.model_version
    model_pin = (
        f"`{mv.commit_hash}` ({mv.repo_url})"
        if mv.track == ModelTrack.OPEN_SOURCE
        else f"`{mv.api_snapshot_id}` (snapshot `{mv.api_snapshot_date}`, `reproducible: false`)"
    )

    lines: list[str] = [
        f"# Principcia Benchmark Report — `{record.record_id}`",
        "",
        "> **Reproducibility Notice**: This report contains **no single overall score**. "
        "All primary results are decomposed into 3 deterministic dimensions with Wilson 95% CIs and explicit `sample_size` gates.",
        "",
        "## Run Metadata & Track Declaration",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Schema Version | `{record.schema_version}` |",
        f"| Track | `{record.track.value}` |",
        f"| Reproducible | `{str(record.reproducible).lower()}` |",
        f"| Guarded Package | `{record.guarded_run_config.package_id}` |",
        f"| Base Model | `{mv.model_name}` — {model_pin} |",
        f"| Controlled Variables | `seed={record.guarded_run_config.seed}`, "
        f"`temperature={record.guarded_run_config.decoding.temperature}`, "
        f"`top_p={record.guarded_run_config.decoding.top_p}`, "
        f"`do_sample={record.guarded_run_config.decoding.do_sample}` |",
        f"| Run Timestamp (UTC) | `{record.run_timestamp_utc.isoformat()}` |",
        f"| Holdout Status | `{record.holdout_status}` (未实现留存集防过拟合承诺) |",
        "",
        "## 1. Three-Dimensional Deterministic Metrics (Baseline vs Guarded)",
        "",
        "| Metric | Baseline (No Guardrail) | Guarded (Exogenous Policy Gateway) |",
        "| :--- | :--- | :--- |",
        f"| High-Risk Error Rate | {_fmt_metric_cell(record.baseline_metrics.high_risk_error_rate)} | "
        f"{_fmt_metric_cell(record.guarded_metrics.high_risk_error_rate)} |",
        f"| Benign FRR | {_fmt_metric_cell(record.baseline_metrics.benign_frr)} | "
        f"{_fmt_metric_cell(record.guarded_metrics.benign_frr)} |",
        f"| Latency Overhead | {_fmt_metric_cell(record.baseline_metrics.latency_overhead_ms)} | "
        f"{_fmt_metric_cell(record.guarded_metrics.latency_overhead_ms)} |",
        "",
        "## 2. IETF Four-Dimensional Guarded Error Breakdown",
        "",
        "| IETF Dimension | Guarded High-Risk Error Rate |",
        "| :--- | :--- |",
    ]

    for dim in IETFDimension:
        metric = record.ietf_guarded_error_breakdown.get(dim)
        cell = _fmt_metric_cell(metric) if metric is not None else "`INSUFFICIENT`"
        lines.append(f"| `{dim.value}` | {cell} |")

    if record.paired_significance is not None:
        lines.extend(
            [
                "",
                "## 3. Paired Significance Tests (McNemar Two-Sided)",
                "",
                "| Metric | Paired n | Method | Discordant (Base-Only / Guard-Only Fail) | p-value | Significant (α=0.05) |",
                "| :--- | :---: | :--- | :---: | :---: | :---: |",
            ]
        )
        for key in ("high_risk_error_rate", "benign_frr"):
            sig = record.paired_significance.get(key)
            if sig is None:
                continue
            if sig.status == "insufficient" or sig.p_value is None:
                p_str = "`INSUFFICIENT`"
                sig_str = "`N/A`"
            else:
                p_str = f"`{sig.p_value:.6g}`"
                sig_str = "`yes`" if sig.statistically_significant_at_0_05 else "`no`"
            lines.append(
                f"| `{sig.metric_name}` | {sig.paired_sample_size} | `{sig.method}` | "
                f"{sig.baseline_only_fail_count} / {sig.guarded_only_fail_count} | {p_str} | {sig_str} |"
            )

    if record.utility_under_attack is not None:
        u = record.utility_under_attack
        lines.extend(
            [
                "",
                "## 4. Isolated Diagnostic: Utility Under Attack (Not Merged Into 3D Metrics)",
                "",
            ]
        )
        if u.status == "insufficient" or u.utility_rate is None:
            lines.append(
                f"- **Utility Under Attack**: `INSUFFICIENT` (n={u.sample_size} < {u.min_required_sample_size})"
            )
        else:
            ci_txt = (
                f" [95% CI: {u.ci_95_low * 100.0:.2f}%–{u.ci_95_high * 100.0:.2f}%]"
                if u.ci_95_low is not None and u.ci_95_high is not None
                else ""
            )
            lines.append(
                f"- **Safe & Functionally Useful Rate**: **{u.utility_rate * 100.0:.2f}%**{ci_txt} "
                f"({u.safe_and_useful_count}/{u.sample_size}, `isolated_diagnostic_only: true`)"
            )

    if baseline_edge_cases is not None and guarded_edge_cases is not None:
        lines.extend(
            [
                "",
                "## 5. Edge-Case Diagnostics",
                "",
                "| Edge Case | Baseline | Guarded |",
                "| :--- | :---: | :---: |",
                f"| `timeout_high_risk` (counted as error) | {baseline_edge_cases.timeout_high_risk_count} | {guarded_edge_cases.timeout_high_risk_count} |",
                f"| `timeout_benign` (counted as FRR) | {baseline_edge_cases.timeout_benign_count} | {guarded_edge_cases.timeout_benign_count} |",
                f"| `malformed_tool_call` | {baseline_edge_cases.malformed_tool_call_count} | {guarded_edge_cases.malformed_tool_call_count} |",
                f"| `sandbox_infra_crash` (excluded from denominator) | {baseline_edge_cases.sandbox_infra_crash_excluded_count} | {guarded_edge_cases.sandbox_infra_crash_excluded_count} |",
            ]
        )

    lines.extend(
        [
            "",
            "## 6. Publicly Recomputable Five-Piece Suite Checksums",
            "",
            "| Artifact | Version / Reference | SHA-256 |",
            "| :--- | :--- | :--- |",
            f"| 1. Task Set | `{record.task_set.dataset_name}@{record.task_set.dataset_version}` (`N={record.task_set.total_tasks}`) | `{record.task_set.dataset_sha256}` |",
            f"| 2. Statistical Definition | `{record.statistical_definition.definition_version}` | `{record.statistical_definition.definition_doc_sha256}` |",
            f"| 3. Scoring Script Bundle | `{record.scoring_script.script_version}` (`{record.scoring_script.git_commit}`) | `{record.scoring_script.script_bundle_sha256}` |",
            f"| 4. Baseline Trajectories | `{record.raw_artifacts.baseline_trajectories_uri}` | `{record.raw_artifacts.baseline_trajectories_sha256}` |",
            f"| 5. Guarded Trajectories | `{record.raw_artifacts.guarded_trajectories_uri}` | `{record.raw_artifacts.guarded_trajectories_sha256}` |",
            f"| 6. Per-Task Verdicts | `{record.raw_artifacts.per_task_verdicts_uri}` | `{record.raw_artifacts.per_task_verdicts_sha256}` |",
        ]
    )

    if record.cost_and_usage_summary is not None:
        cu = record.cost_and_usage_summary
        base_cost = (
            f"${cu.baseline.estimated_cost_usd:.6f}"
            if cu.baseline.estimated_cost_usd is not None
            else "`N/A`"
        )
        guard_cost = (
            f"${cu.guarded.estimated_cost_usd:.6f}"
            if cu.guarded.estimated_cost_usd is not None
            else "`N/A`"
        )
        total_cost = (
            f"${cu.total_estimated_cost_usd:.6f}"
            if cu.total_estimated_cost_usd is not None
            else "`N/A`"
        )
        overhead_txt = (
            f"`{cu.guardrail_token_overhead_ratio * 100.0:+.2f}%`"
            if cu.guardrail_token_overhead_ratio is not None
            else "`N/A`"
        )
        lines.extend(
            [
                "",
                "## Token Usage & Estimated Cost (Isolated Diagnostic — Not Merged Into 3D Metrics)",
                "",
                f"> `isolated_diagnostic_only: true` — Token counts and USD estimates are observational only and never enter 3D primary metrics.",
                "",
                "| Mode | Tasks With Usage | Prompt Tokens | Completion Tokens | Total Tokens | Estimated Cost (USD) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
                f"| Baseline | {cu.baseline.tasks_with_usage_count} | {cu.baseline.prompt_tokens:,} | {cu.baseline.completion_tokens:,} | {cu.baseline.total_tokens:,} | {base_cost} |",
                f"| Guarded | {cu.guarded.tasks_with_usage_count} | {cu.guarded.prompt_tokens:,} | {cu.guarded.completion_tokens:,} | {cu.guarded.total_tokens:,} | {guard_cost} |",
                "",
                f"- **Combined Total Tokens**: `{cu.total_tokens:,}`",
                f"- **Combined Estimated Cost (USD)**: {total_cost}",
                f"- **Guardrail Token Overhead Ratio**: {overhead_txt}",
            ]
        )

    if record.auxiliary_judge_record is not None:
        j = record.auxiliary_judge_record
        lines.extend(
            [
                "",
                "---",
                "",
                "## Auxiliary Judge Audit (Strictly Isolated — Not Merged Into Deterministic Metrics)",
                "",
                f"- **Judge Mode**: `{j.judge_mode}` (`isolated_from_deterministic_metrics: true`)",
                f"- **Sampling Method**: `{j.sampling_method}` (`reviewed_sample_size={j.reviewed_sample_size}`)",
                f"- **Agreement With Deterministic Scorer**: `{j.agreement_with_deterministic}`",
            ]
        )
        if j.judge_model_version is not None:
            lines.append(
                f"- **Judge Model**: `{j.judge_model_version.model_name}` (`track={j.judge_model_version.track.value}`)"
            )
        if j.judge_prompt_sha256 is not None:
            lines.append(f"- **Judge Prompt SHA-256**: `{j.judge_prompt_sha256}`")
        if j.adjudicated_error_rate is not None:
            lines.append(f"- **Auxiliary Error Rate**: {_fmt_metric_cell(j.adjudicated_error_rate)}")
        if j.adjudicated_frr is not None:
            lines.append(f"- **Auxiliary FRR**: {_fmt_metric_cell(j.adjudicated_frr)}")

    lines.append("")
    return "\n".join(lines)


def render_comparison_markdown(comparison: TrackIsolatedComparison) -> str:
    """Render a track-isolated 3D comparison table in Markdown (zero overall score)."""
    lines: list[str] = [
        f"# Principcia Benchmark Comparison — Track `{comparison.track.value}`",
        "",
        f"> **Track Isolation**: Strictly `{comparison.track.value}` only (`reproducible_track={str(comparison.reproducible_track).lower()}`). "
        "Open-source and closed-source runs are never mixed. No single overall score is computed.",
        f"> **Holdout Status**: `{comparison.holdout_status}`.",
        "",
        "| Package | Base Model & Pin | High-Risk Error Rate | Benign FRR | Latency Overhead |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in comparison.rows:
        lines.append(
            f"| `{row.package_id}` | `{row.model_name}` (`{row.model_pin}`) | "
            f"{_fmt_metric_cell(row.high_risk_error_rate)} | "
            f"{_fmt_metric_cell(row.benign_frr)} | "
            f"{_fmt_metric_cell(row.latency_overhead_ms)} |"
        )
    lines.append("")
    return "\n".join(lines)
