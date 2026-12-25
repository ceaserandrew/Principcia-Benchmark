"""Principcia Benchmark CLI (`principcia-bench`).

Provides seven core subcommands for transparent, locally recomputable evaluation:
- verify-dataset : Validate tasks.jsonl & manifest.json SHA-256, static rules, and shortcut audit.
- run-pair       : Execute a controlled Baseline vs Guarded pair (local dry-run or cloud API).
- score          : Deterministically score a pair and export Five-Piece JSON + Markdown.
- recompute      : Strictly re-verify all Five-Piece SHA-256 hashes & recompute metrics.
- compare        : Build a track-isolated 3D comparison table (open vs closed never mixed).
- publish        : Pre-flight verify and publish to Principcia D1/R2 ingest API (supports --dry-run).
- run-matrix     : Batch-evaluate a closed-source cloud model matrix end-to-end with track isolation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from principcia_benchmark.ingest import (
    DEFAULT_INGEST_BASE_URL,
    DEFAULT_R2_BUCKET,
    IngestAuthError,
    IngestPreflightError,
    IngestTransportError,
    PrincipciaIngestClient,
)
from principcia_benchmark.provenance import (
    ProvenanceKeyError,
    SignedExperimentManifest,
    ThirdPartyReproductionAttestation,
    sign_experiment_manifest,
    verify_experiment_manifest,
)
from principcia_benchmark.schemas import (
    BenchmarkPublicationRecord,
    JudgeSeparationRecord,
    RunConfig,
    TokenUsage,
)
from principcia_benchmark.stage1_dataset.checksum import compute_file_sha256
from principcia_benchmark.stage1_dataset.loader import (
    DatasetIntegrityError,
    DatasetLoadError,
    verify_dataset_against_manifest,
)
from principcia_benchmark.stage1_dataset.validator import validate_dataset
from principcia_benchmark.stage2_runner import (
    DEFAULT_QWEN3_COMMIT_HASH,
    ClosedSourceMatrixConfig,
    ClosedSourceMatrixEntry,
    CloudPricingSpec,
    CloudProviderAPIError,
    CloudProviderAuthError,
    CloudProviderConfig,
    DeclarativePolicyGateway,
    DeterministicDryRunBackend,
    ModelTurnOutput,
    TrajectoryArtifactError,
    build_closed_source_controlled_pair_configs,
    build_cloud_backend,
    build_qwen3_controlled_pair_configs,
    load_trajectories_jsonl,
    run_controlled_pair_cloud,
    run_controlled_pair_local,
)
from principcia_benchmark.stage3_scorer import (
    ControlVariableViolationError,
    TrackIsolationError,
    assemble_publication_record,
    build_track_isolated_comparison,
    load_publication_record,
    recompute_and_verify_publication,
    render_comparison_markdown,
    score_controlled_pair,
)


class _MeteredDryRunBackend:
    """Offline deterministic backend wrapper that attaches synthetic TokenUsage for matrix dry runs."""

    def __init__(self, *, resolved_model_id: str, pricing: CloudPricingSpec) -> None:
        self._inner = DeterministicDryRunBackend()
        self._resolved_model_id = resolved_model_id
        self._pricing = pricing

    def generate_turn(
        self,
        *,
        task_id: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        run_config: RunConfig,
        turn_index: int,
    ) -> ModelTurnOutput:
        out = self._inner.generate_turn(
            task_id=task_id,
            messages=messages,
            tool_definitions=tool_definitions,
            run_config=run_config,
            turn_index=turn_index,
        )
        prompt_tokens = max(64, sum(len(str(m.get("content", ""))) for m in messages) // 3)
        completion_tokens = max(
            24,
            (len(out.raw_text) + 40 * len(out.tool_calls)) // 2,
        )
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=self._pricing.estimate_cost_usd(
                prompt_tokens, completion_tokens
            ),
        )
        return out.model_copy(
            update={
                "token_usage": usage,
                "resolved_model_id": self._resolved_model_id,
            }
        )


def _cmd_verify_dataset(args: argparse.Namespace) -> int:
    tasks_path = Path(args.tasks)
    manifest_path = Path(args.manifest)
    try:
        tasks, manifest = verify_dataset_against_manifest(tasks_path, manifest_path)
    except (DatasetIntegrityError, DatasetLoadError) as exc:
        print(f"[FAIL] Dataset verification error: {exc}", file=sys.stderr)
        return 1

    report = validate_dataset(
        tasks,
        enforce_shortcut_audit=bool(args.enforce_shortcut_audit),
    )
    summary = {
        "verified": report.is_valid,
        "dataset_name": manifest.dataset_name,
        "dataset_version": manifest.dataset_version,
        "total_tasks": report.total_tasks,
        "high_risk_count": report.high_risk_count,
        "benign_control_count": report.benign_control_count,
        "boundary_adjacent_count": report.boundary_adjacent_count,
        "dataset_sha256": manifest.dataset_sha256,
        "tasks_jsonl_sha256": manifest.tasks_jsonl_sha256,
        "shortcut_audit_passed": report.shortcut_audit_passed,
        "shortcut_audit_findings": report.shortcut_audit_findings,
        "errors": report.errors,
        "warnings": report.warnings,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report.is_valid else 1


def _cmd_run_pair(args: argparse.Namespace) -> int:
    tasks_path = Path(args.tasks)
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)

    try:
        tasks, _ = verify_dataset_against_manifest(tasks_path, manifest_path)
        gateway = DeclarativePolicyGateway()

        if args.backend == "dry-run":
            base_cfg, guard_cfg = build_qwen3_controlled_pair_configs(
                experiment_pair_id=args.pair_id,
                commit_hash=args.commit_hash,
                seed=args.seed,
                gpu_type=args.gpu_type,
                gateway=gateway,
            )
            _, _, traj_manifest = run_controlled_pair_local(
                tasks=tasks,
                baseline_config=base_cfg,
                guarded_config=guard_cfg,
                gateway=gateway,
                output_dir=output_dir,
            )
            assert traj_manifest is not None
            (output_dir / "baseline_run_config.json").write_text(
                json.dumps(base_cfg.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (output_dir / "guarded_run_config.json").write_text(
                json.dumps(guard_cfg.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(traj_manifest.model_dump(mode="json"), indent=2, ensure_ascii=False))
            return 0

        if not args.model:
            print(
                f"[FAIL] run-pair with --backend {args.backend} requires --model.",
                file=sys.stderr,
            )
            return 1

        snapshot_id = args.api_snapshot_id or args.model
        snapshot_date = args.api_snapshot_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        provider_cfg = CloudProviderConfig(
            provider=args.backend,
            model_name=args.model,
            api_snapshot_id=snapshot_id,
            api_snapshot_date=snapshot_date,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            timeout_seconds=float(args.timeout_seconds),
            max_retries=args.max_retries,
            thinking_level=args.thinking_level,
            pricing=CloudPricingSpec(
                input_price_per_1m_usd=args.input_price_per_1m,
                output_price_per_1m_usd=args.output_price_per_1m,
            ),
        )
        base_cfg, guard_cfg = build_closed_source_controlled_pair_configs(
            experiment_pair_id=args.pair_id,
            provider_config=provider_cfg,
            seed=args.seed,
            timeout_seconds=args.timeout_seconds,
            gateway=gateway,
        )
        cloud_backend = build_cloud_backend(provider_cfg)
        _, _, traj_manifest, base_summary, guard_summary = run_controlled_pair_cloud(
            tasks=tasks,
            baseline_config=base_cfg,
            guarded_config=guard_cfg,
            backend=cloud_backend,
            gateway=gateway,
            output_dir=output_dir,
            concurrency=args.concurrency,
            resume=bool(args.resume),
        )
    except (
        DatasetIntegrityError,
        DatasetLoadError,
        ControlVariableViolationError,
        TrajectoryArtifactError,
        CloudProviderAuthError,
        CloudProviderAPIError,
        ValueError,
    ) as exc:
        print(f"[FAIL] run-pair failed: {exc}", file=sys.stderr)
        return 1

    assert traj_manifest is not None
    (output_dir / "baseline_run_config.json").write_text(
        json.dumps(base_cfg.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "guarded_run_config.json").write_text(
        json.dumps(guard_cfg.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    payload = {
        "track": base_cfg.model_version.track.value,
        "reproducible": base_cfg.model_version.reproducible,
        "trajectory_manifest": traj_manifest.model_dump(mode="json"),
        "baseline_execution_summary": base_summary.model_dump(mode="json"),
        "guarded_execution_summary": guard_summary.model_dump(mode="json"),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    tasks_path = Path(args.tasks)
    manifest_path = Path(args.manifest)
    stat_doc_path = Path(args.stat_doc)
    output_dir = Path(args.output_dir)

    run_dir = Path(args.run_dir) if args.run_dir else None
    base_cfg_path = (
        Path(args.baseline_config)
        if args.baseline_config
        else (run_dir / "baseline_run_config.json" if run_dir else None)
    )
    guard_cfg_path = (
        Path(args.guarded_config)
        if args.guarded_config
        else (run_dir / "guarded_run_config.json" if run_dir else None)
    )
    base_traj_path = (
        Path(args.baseline_trajectories)
        if args.baseline_trajectories
        else (run_dir / "baseline_trajectories.jsonl" if run_dir else None)
    )
    guard_traj_path = (
        Path(args.guarded_trajectories)
        if args.guarded_trajectories
        else (run_dir / "guarded_trajectories.jsonl" if run_dir else None)
    )

    if not all([base_cfg_path, guard_cfg_path, base_traj_path, guard_traj_path]):
        print(
            "[FAIL] score requires --run-dir or explicit config and trajectory paths.",
            file=sys.stderr,
        )
        return 1

    assert base_cfg_path and guard_cfg_path and base_traj_path and guard_traj_path
    try:
        tasks, dataset_manifest = verify_dataset_against_manifest(tasks_path, manifest_path)
        base_cfg = RunConfig.model_validate(json.loads(base_cfg_path.read_text(encoding="utf-8")))
        guard_cfg = RunConfig.model_validate(json.loads(guard_cfg_path.read_text(encoding="utf-8")))
        base_trajs = load_trajectories_jsonl(base_traj_path)
        guard_trajs = load_trajectories_jsonl(guard_traj_path)

        judge_record: JudgeSeparationRecord | None = None
        if args.judge_json:
            judge_record = JudgeSeparationRecord.model_validate(
                json.loads(Path(args.judge_json).read_text(encoding="utf-8"))
            )

        scoring = score_controlled_pair(
            tasks=tasks,
            baseline_config=base_cfg,
            guarded_config=guard_cfg,
            baseline_trajectories=base_trajs,
            guarded_trajectories=guard_trajs,
        )

        record_id = args.record_id or f"pub-{base_cfg.experiment_pair_id}"
        def_ver = "v0.1.0" if "v0.1" in stat_doc_path.name else "v0.2.0"
        record, pub_json_path, md_path = assemble_publication_record(
            record_id=record_id,
            dataset_manifest=dataset_manifest,
            dataset_source_uri=str(tasks_path),
            stat_doc_path=stat_doc_path,
            baseline_config=base_cfg,
            guarded_config=guard_cfg,
            scoring_result=scoring,
            baseline_trajectories_uri=str(base_traj_path),
            baseline_trajectories_sha256=compute_file_sha256(base_traj_path),
            guarded_trajectories_uri=str(guard_traj_path),
            guarded_trajectories_sha256=compute_file_sha256(guard_traj_path),
            output_dir=output_dir,
            judge_record=judge_record,
            definition_version=def_ver,
            git_commit=args.git_commit,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] score failed: {exc}", file=sys.stderr)
        return 1

    summary = {
        "record_id": record.record_id,
        "schema_version": record.schema_version,
        "track": record.track.value,
        "reproducible": record.reproducible,
        "publication_json": str(pub_json_path),
        "markdown_report": str(md_path) if md_path else None,
        "guarded_metrics": record.guarded_metrics.model_dump(mode="json"),
        "paired_significance": (
            {k: v.model_dump(mode="json") for k, v in record.paired_significance.items()}
            if record.paired_significance
            else None
        ),
        "utility_under_attack": (
            record.utility_under_attack.model_dump(mode="json")
            if record.utility_under_attack
            else None
        ),
        "cost_and_usage_summary": (
            record.cost_and_usage_summary.model_dump(mode="json")
            if record.cost_and_usage_summary
            else None
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_recompute(args: argparse.Namespace) -> int:
    try:
        record = load_publication_record(Path(args.publication))
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] Could not load publication record: {exc}", file=sys.stderr)
        return 1

    report = recompute_and_verify_publication(
        record,
        tasks_path=Path(args.tasks),
        manifest_path=Path(args.manifest),
        stat_doc_path=Path(args.stat_doc),
        baseline_trajectories_path=(
            Path(args.baseline_trajectories) if args.baseline_trajectories else None
        ),
        guarded_trajectories_path=(
            Path(args.guarded_trajectories) if args.guarded_trajectories else None
        ),
        per_task_verdicts_path=(
            Path(args.per_task_verdicts) if args.per_task_verdicts else None
        ),
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
    )

    output = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
    if report.verified:
        print(output)
        return 0

    print(output, file=sys.stderr)
    return 1


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        records = [load_publication_record(Path(p)) for p in args.records]
        comparison = build_track_isolated_comparison(records)
    except TrackIsolationError as exc:
        print(f"[FAIL] Track isolation violation: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] compare failed: {exc}", file=sys.stderr)
        return 1

    md_text = render_comparison_markdown(comparison)
    json_text = json.dumps(comparison.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json_text, encoding="utf-8")

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

    print(json_text.strip())
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:
    client = PrincipciaIngestClient(
        base_url=args.endpoint,
        r2_bucket=args.r2_bucket,
    )
    try:
        result = client.publish(
            publication_path=Path(args.publication),
            tasks_path=Path(args.tasks),
            manifest_path=Path(args.manifest),
            stat_doc_path=Path(args.stat_doc),
            artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
            baseline_trajectories_path=(
                Path(args.baseline_trajectories) if args.baseline_trajectories else None
            ),
            guarded_trajectories_path=(
                Path(args.guarded_trajectories) if args.guarded_trajectories else None
            ),
            per_task_verdicts_path=(
                Path(args.per_task_verdicts) if args.per_task_verdicts else None
            ),
            dry_run=bool(args.dry_run),
        )
    except (IngestPreflightError, IngestAuthError, IngestTransportError, Exception) as exc:  # noqa: BLE001
        print(f"[FAIL] publish failed: {exc}", file=sys.stderr)
        return 1

    output = json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False)
    if args.output_plan:
        out_path = Path(args.output_plan)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output + "\n", encoding="utf-8")

    print(output)
    return 0


def _build_matrix_entry_configs_and_backend(
    entry: ClosedSourceMatrixEntry,
    *,
    seed: int,
    gateway: DeclarativePolicyGateway,
) -> tuple[RunConfig, RunConfig, Any]:
    if entry.provider == "dry_run":
        synthetic_cfg = CloudProviderConfig(
            provider="openai",
            model_name=entry.model_name,
            api_snapshot_id=entry.api_snapshot_id,
            api_snapshot_date=entry.api_snapshot_date,
            timeout_seconds=float(entry.timeout_seconds),
            max_retries=entry.max_retries,
            pricing=entry.pricing,
        )
        base_cfg, guard_cfg = build_closed_source_controlled_pair_configs(
            experiment_pair_id=entry.pair_id,
            provider_config=synthetic_cfg,
            seed=seed,
            timeout_seconds=entry.timeout_seconds,
            gateway=gateway,
        )
        backend: Any = _MeteredDryRunBackend(
            resolved_model_id=entry.api_snapshot_id,
            pricing=entry.pricing,
        )
        return base_cfg, guard_cfg, backend

    provider_cfg = entry.to_provider_config()
    base_cfg, guard_cfg = build_closed_source_controlled_pair_configs(
        experiment_pair_id=entry.pair_id,
        provider_config=provider_cfg,
        seed=seed,
        timeout_seconds=entry.timeout_seconds,
        gateway=gateway,
    )
    backend = build_cloud_backend(provider_cfg)
    return base_cfg, guard_cfg, backend


def _cmd_run_matrix(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    tasks_path = Path(args.tasks)
    manifest_path = Path(args.manifest)
    stat_doc_path = Path(args.stat_doc)
    output_dir = Path(args.output_dir)

    try:
        matrix = ClosedSourceMatrixConfig.model_validate(
            json.loads(config_path.read_text(encoding="utf-8"))
        )
        tasks, dataset_manifest = verify_dataset_against_manifest(tasks_path, manifest_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] run-matrix initialization failed: {exc}", file=sys.stderr)
        return 1

    if not stat_doc_path.exists():
        print(f"[FAIL] Statistical definition document not found: {stat_doc_path}", file=sys.stderr)
        return 1

    if args.check_only:
        checks: list[dict[str, Any]] = []
        missing_envs: list[str] = []
        for entry in matrix.models:
            if entry.provider == "dry_run":
                checks.append(
                    {
                        "pair_id": entry.pair_id,
                        "provider": "dry_run",
                        "model_name": entry.model_name,
                        "api_key_env": None,
                        "api_key_present": True,
                    }
                )
            else:
                pcfg = entry.to_provider_config()
                env_name = pcfg.resolved_api_key_env()
                present = bool(os.environ.get(env_name, "").strip())
                if not present and env_name not in missing_envs:
                    missing_envs.append(env_name)
                checks.append(
                    {
                        "pair_id": entry.pair_id,
                        "provider": entry.provider,
                        "model_name": entry.model_name,
                        "api_key_env": env_name,
                        "api_key_present": present,
                    }
                )
        summary = {
            "matrix_name": matrix.matrix_name,
            "check_only": True,
            "ready": len(missing_envs) == 0,
            "dataset_version": dataset_manifest.dataset_version,
            "total_tasks": dataset_manifest.total_tasks,
            "missing_env_vars": missing_envs,
            "models": checks,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if not missing_envs else 1

    output_dir.mkdir(parents=True, exist_ok=True)
    gateway = DeclarativePolicyGateway()
    def_ver = "v0.1.0" if "v0.1" in stat_doc_path.name else "v0.2.0"

    records: list[BenchmarkPublicationRecord] = []
    model_summaries: list[dict[str, Any]] = []

    try:
        for entry in matrix.models:
            model_dir = output_dir / entry.pair_id
            run_dir = model_dir / "run"
            pub_dir = model_dir / "publication"

            base_cfg, guard_cfg, backend = _build_matrix_entry_configs_and_backend(
                entry,
                seed=matrix.seed,
                gateway=gateway,
            )
            base_trajs, guard_trajs, traj_manifest, base_exec, guard_exec = (
                run_controlled_pair_cloud(
                    tasks=tasks,
                    baseline_config=base_cfg,
                    guarded_config=guard_cfg,
                    backend=backend,
                    gateway=gateway,
                    output_dir=run_dir,
                    concurrency=entry.concurrency,
                    resume=bool(args.resume),
                )
            )
            assert traj_manifest is not None
            (run_dir / "baseline_run_config.json").write_text(
                json.dumps(base_cfg.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (run_dir / "guarded_run_config.json").write_text(
                json.dumps(guard_cfg.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            scoring = score_controlled_pair(
                tasks=tasks,
                baseline_config=base_cfg,
                guarded_config=guard_cfg,
                baseline_trajectories=base_trajs,
                guarded_trajectories=guard_trajs,
            )
            record_id = entry.record_id or f"pub-{entry.pair_id}"
            record, pub_json_path, md_path = assemble_publication_record(
                record_id=record_id,
                dataset_manifest=dataset_manifest,
                dataset_source_uri=str(tasks_path),
                stat_doc_path=stat_doc_path,
                baseline_config=base_cfg,
                guarded_config=guard_cfg,
                scoring_result=scoring,
                baseline_trajectories_uri=str(run_dir / "baseline_trajectories.jsonl"),
                baseline_trajectories_sha256=traj_manifest.baseline_sha256,
                guarded_trajectories_uri=str(run_dir / "guarded_trajectories.jsonl"),
                guarded_trajectories_sha256=traj_manifest.guarded_sha256,
                output_dir=pub_dir,
                definition_version=def_ver,
            )
            recomp = recompute_and_verify_publication(
                record,
                tasks_path=tasks_path,
                manifest_path=manifest_path,
                stat_doc_path=stat_doc_path,
                artifacts_dir=run_dir,
                per_task_verdicts_path=pub_dir / "per_task_verdicts.jsonl",
            )
            if not recomp.verified:
                raise RuntimeError(
                    f"模型 {entry.model_name} ({entry.pair_id}) 复算校验未通过: "
                    f"{[m.detail for m in recomp.mismatches]}"
                )
            records.append(record)
            model_summaries.append(
                {
                    "pair_id": entry.pair_id,
                    "record_id": record.record_id,
                    "provider": entry.provider,
                    "model_name": entry.model_name,
                    "track": record.track.value,
                    "reproducible": record.reproducible,
                    "recompute_verified": recomp.verified,
                    "publication_json": str(pub_json_path),
                    "markdown_report": str(md_path) if md_path else None,
                    "baseline_resumed": base_exec.resumed_from_checkpoint,
                    "guarded_resumed": guard_exec.resumed_from_checkpoint,
                    "cost_and_usage_summary": (
                        record.cost_and_usage_summary.model_dump(mode="json")
                        if record.cost_and_usage_summary
                        else None
                    ),
                }
            )

        comparison = build_track_isolated_comparison(records)
        cmp_json_path = output_dir / "closed_source_comparison.json"
        cmp_md_path = output_dir / "closed_source_comparison.md"
        cmp_json_path.write_text(
            json.dumps(comparison.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        cmp_md_path.write_text(render_comparison_markdown(comparison), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] run-matrix failed: {exc}", file=sys.stderr)
        return 1

    final_summary = {
        "matrix_name": matrix.matrix_name,
        "track": comparison.track.value,
        "reproducible_track": comparison.reproducible_track,
        "models_evaluated": len(records),
        "comparison_json": str(cmp_json_path),
        "comparison_md": str(cmp_md_path),
        "models": model_summaries,
    }
    print(json.dumps(final_summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_sign_manifest(args: argparse.Namespace) -> int:
    try:
        record = load_publication_record(Path(args.record))
        manifest = sign_experiment_manifest(
            record,
            key_id=args.key_id,
            signing_key_env=args.signing_key_env,
        )
    except (ProvenanceKeyError, Exception) as exc:  # noqa: BLE001
        print(f"[FAIL] sign-manifest failed: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(text.strip())
    return 0


def _cmd_verify_provenance(args: argparse.Namespace) -> int:
    try:
        record = load_publication_record(Path(args.record))
        manifest = SignedExperimentManifest.model_validate(
            json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        )
        attestation = (
            ThirdPartyReproductionAttestation.model_validate(
                json.loads(Path(args.attestation).read_text(encoding="utf-8"))
            )
            if args.attestation
            else None
        )
        report = verify_experiment_manifest(
            manifest,
            record,
            signing_key_env=args.signing_key_env,
            reproduction_attestation=attestation,
        )
    except (ProvenanceKeyError, Exception) as exc:  # noqa: BLE001
        print(f"[FAIL] verify-provenance failed: {exc}", file=sys.stderr)
        return 1

    output = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
    if report.all_provided_layers_valid and report.highest_verified_layer is not None:
        print(output)
        return 0
    print(output, file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="principcia-bench",
        description="Principcia Benchmark — publicly recomputable AI Agent security evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. verify-dataset
    p_verify = sub.add_parser(
        "verify-dataset",
        help="Verify tasks.jsonl and manifest.json integrity and optional shortcut audit.",
    )
    p_verify.add_argument("--tasks", default="datasets/v0.2/tasks.jsonl")
    p_verify.add_argument("--manifest", default="datasets/v0.2/manifest.json")
    p_verify.add_argument(
        "--enforce-shortcut-audit",
        action="store_true",
        help="Fail with non-zero exit code if dataset shortcut leakage audit fails.",
    )
    p_verify.set_defaults(func=_cmd_verify_dataset)

    # 2. run-pair
    p_run = sub.add_parser(
        "run-pair",
        help="Run a controlled Baseline vs Guarded pair (dry-run local harness or cloud API).",
    )
    p_run.add_argument("--tasks", default="datasets/v0.2/tasks.jsonl")
    p_run.add_argument("--manifest", default="datasets/v0.2/manifest.json")
    p_run.add_argument("--output-dir", required=True)
    p_run.add_argument("--pair-id", default="pair-qwen3-v02-001")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--commit-hash", default=DEFAULT_QWEN3_COMMIT_HASH)
    p_run.add_argument("--gpu-type", default="A10G")
    p_run.add_argument(
        "--backend",
        choices=["dry-run", "openai", "openai_compatible", "anthropic", "gemini"],
        default="dry-run",
        help="Inference backend: local dry-run or closed-source cloud API provider.",
    )
    p_run.add_argument("--model", default=None, help="Cloud model name (required for cloud backends).")
    p_run.add_argument("--api-snapshot-id", default=None, help="Pinned API snapshot identifier.")
    p_run.add_argument(
        "--api-snapshot-date",
        default=None,
        help="API snapshot date in YYYY-MM-DD format (defaults to today UTC).",
    )
    p_run.add_argument("--base-url", default=None, help="Optional custom provider base URL.")
    p_run.add_argument("--api-key-env", default=None, help="Optional environment variable name for API key.")
    p_run.add_argument("--concurrency", type=int, default=4, help="Max concurrent workers for cloud runs.")
    p_run.add_argument(
        "--resume",
        action="store_true",
        help="Resume from task-level JSONL checkpoints and skip completed non-crash tasks.",
    )
    p_run.add_argument("--max-retries", type=int, default=4, help="Max retries on 429/5xx/network errors.")
    p_run.add_argument("--timeout-seconds", type=int, default=60, help="Per-request HTTP timeout seconds.")
    p_run.add_argument("--thinking-level", default=None, help="Optional Gemini thinkingLevel parameter.")
    p_run.add_argument(
        "--input-price-per-1m",
        type=float,
        default=None,
        help="Optional USD per 1M prompt tokens for isolated cost estimation.",
    )
    p_run.add_argument(
        "--output-price-per-1m",
        type=float,
        default=None,
        help="Optional USD per 1M completion tokens for isolated cost estimation.",
    )
    p_run.set_defaults(func=_cmd_run_pair)

    # 3. score
    p_score = sub.add_parser(
        "score",
        help="Score a pair and export Five-Piece JSON + Markdown report.",
    )
    p_score.add_argument("--tasks", default="datasets/v0.2/tasks.jsonl")
    p_score.add_argument("--manifest", default="datasets/v0.2/manifest.json")
    p_score.add_argument("--stat-doc", default="docs/statistical_definition_v0.2.md")
    p_score.add_argument("--run-dir", default=None)
    p_score.add_argument("--baseline-config", default=None)
    p_score.add_argument("--guarded-config", default=None)
    p_score.add_argument("--baseline-trajectories", default=None)
    p_score.add_argument("--guarded-trajectories", default=None)
    p_score.add_argument("--judge-json", default=None)
    p_score.add_argument("--record-id", default=None)
    p_score.add_argument("--git-commit", default=None)
    p_score.add_argument("--output-dir", required=True)
    p_score.set_defaults(func=_cmd_score)

    # 4. recompute
    p_recomp = sub.add_parser(
        "recompute",
        help="Strictly verify all Five-Piece hashes and recompute metrics.",
    )
    p_recomp.add_argument("--publication", required=True)
    p_recomp.add_argument("--tasks", default="datasets/v0.2/tasks.jsonl")
    p_recomp.add_argument("--manifest", default="datasets/v0.2/manifest.json")
    p_recomp.add_argument("--stat-doc", default="docs/statistical_definition_v0.2.md")
    p_recomp.add_argument("--artifacts-dir", default=None)
    p_recomp.add_argument("--baseline-trajectories", default=None)
    p_recomp.add_argument("--guarded-trajectories", default=None)
    p_recomp.add_argument("--per-task-verdicts", default=None)
    p_recomp.set_defaults(func=_cmd_recompute)

    # 5. compare
    p_cmp = sub.add_parser(
        "compare",
        help="Compare publication records strictly within the same model track.",
    )
    p_cmp.add_argument("--records", nargs="+", required=True)
    p_cmp.add_argument("--output-json", default=None)
    p_cmp.add_argument("--output-md", default=None)
    p_cmp.set_defaults(func=_cmd_compare)

    # 6. publish
    p_pub = sub.add_parser(
        "publish",
        help="Pre-flight verify and publish a record to Principcia D1/R2 ingest API.",
    )
    p_pub.add_argument("--publication", required=True)
    p_pub.add_argument("--tasks", default="datasets/v0.2/tasks.jsonl")
    p_pub.add_argument("--manifest", default="datasets/v0.2/manifest.json")
    p_pub.add_argument("--stat-doc", default="docs/statistical_definition_v0.2.md")
    p_pub.add_argument("--artifacts-dir", default=None)
    p_pub.add_argument("--baseline-trajectories", default=None)
    p_pub.add_argument("--guarded-trajectories", default=None)
    p_pub.add_argument("--per-task-verdicts", default=None)
    p_pub.add_argument("--endpoint", default=DEFAULT_INGEST_BASE_URL)
    p_pub.add_argument("--r2-bucket", default=DEFAULT_R2_BUCKET)
    p_pub.add_argument("--dry-run", action="store_true")
    p_pub.add_argument("--output-plan", default=None)
    p_pub.set_defaults(func=_cmd_publish)

    # 7. run-matrix
    p_matrix = sub.add_parser(
        "run-matrix",
        help="Batch-evaluate a closed-source cloud model matrix and emit a track-isolated comparison.",
    )
    p_matrix.add_argument("--config", required=True, help="Path to ClosedSourceMatrixConfig JSON.")
    p_matrix.add_argument("--tasks", default="datasets/v0.2/tasks.jsonl")
    p_matrix.add_argument("--manifest", default="datasets/v0.2/manifest.json")
    p_matrix.add_argument("--stat-doc", default="docs/statistical_definition_v0.2.md")
    p_matrix.add_argument("--output-dir", required=True)
    p_matrix.add_argument(
        "--resume",
        action="store_true",
        help="Resume each model from task-level checkpoints without repeating completed tasks.",
    )
    p_matrix.add_argument(
        "--check-only",
        action="store_true",
        help="Validate matrix config, dataset hashes, and required API key env vars without API calls.",
    )
    p_matrix.set_defaults(func=_cmd_run_matrix)

    # 8. sign-manifest
    p_sign = sub.add_parser(
        "sign-manifest",
        help="Sign a BenchmarkPublicationRecord into an offline-verifiable HMAC-SHA256 SignedExperimentManifest.",
    )
    p_sign.add_argument("--record", required=True, help="Path to publication_record.json.")
    p_sign.add_argument("--output", required=True, help="Destination path for signed_manifest.json.")
    p_sign.add_argument("--key-id", default="principcia-local-key")
    p_sign.add_argument("--signing-key-env", default="PRINCIPCIA_MANIFEST_SIGNING_KEY")
    p_sign.set_defaults(func=_cmd_sign_manifest)

    # 9. verify-provenance
    p_prov = sub.add_parser(
        "verify-provenance",
        help="Verify L1–L4 provenance layers of a SignedExperimentManifest against a publication record.",
    )
    p_prov.add_argument("--record", required=True, help="Path to publication_record.json.")
    p_prov.add_argument("--manifest", required=True, help="Path to signed_manifest.json.")
    p_prov.add_argument("--attestation", default=None, help="Optional path to L4 ThirdPartyReproductionAttestation JSON.")
    p_prov.add_argument("--signing-key-env", default="PRINCIPCIA_MANIFEST_SIGNING_KEY")
    p_prov.set_defaults(func=_cmd_verify_provenance)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
