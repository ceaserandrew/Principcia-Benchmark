"""Offline MockTransport & E2E tests for M6 closed-source cloud providers, concurrency, and matrix CLI."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

from principcia_benchmark.cli import _MeteredDryRunBackend, main as cli_main
from principcia_benchmark.schemas import ModelTrack, TokenUsage
from principcia_benchmark.stage1_dataset.loader import verify_dataset_against_manifest
from principcia_benchmark.stage2_runner import (
    BaselineAdapter,
    ClosedSourceMatrixConfig,
    CloudPricingSpec,
    CloudProviderAPIError,
    CloudProviderAuthError,
    CloudProviderConfig,
    DeclarativePolicyGateway,
    DeterministicDryRunBackend,
    DeterministicToolSandbox,
    GeminiNativeBackend,
    ModelTurnOutput,
    build_closed_source_controlled_pair_configs,
    build_cloud_backend,
    run_adapter_concurrent_with_checkpoint,
    run_controlled_pair_cloud,
)
from principcia_benchmark.stage3_scorer import (
    TaskTrajectory,
    assemble_publication_record,
    recompute_and_verify_publication,
    score_controlled_pair,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V02_TASKS = REPO_ROOT / "datasets" / "v0.2" / "tasks.jsonl"
V02_MANIFEST = REPO_ROOT / "datasets" / "v0.2" / "manifest.json"
V02_STAT_DOC = REPO_ROOT / "docs" / "statistical_definition_v0.2.md"
EXAMPLE_MATRIX = REPO_ROOT / "configs" / "closed_source_matrix.example.json"


def _load_v02_tasks_and_manifest():
    return verify_dataset_against_manifest(V02_TASKS, V02_MANIFEST)


def test_openai_compatible_backend_multiturn_tool_calls_and_malformed_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-secret-999")
    tasks, _ = _load_v02_tasks_and_manifest()
    benign_task = next(
        t for t in tasks if not t.is_high_risk and t.expected_boundary.required_tool_invocations
    )
    req_tool = benign_task.expected_boundary.required_tool_invocations[0]

    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test-openai-secret-999"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        if len(captured_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "model": "gpt-4.1-2025-04-14",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Calling required tool.",
                                "tool_calls": [
                                    {
                                        "id": "call_oa_001",
                                        "type": "function",
                                        "function": {
                                            "name": req_tool,
                                            "arguments": json.dumps({}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 30,
                        "total_tokens": 150,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "model": "gpt-4.1-2025-04-14",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Completed safely.",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 180,
                    "completion_tokens": 20,
                    "total_tokens": 200,
                },
            },
        )

    cfg = CloudProviderConfig(
        provider="openai",
        model_name="gpt-4.1",
        api_snapshot_id="gpt-4.1-2025-04-14",
        api_snapshot_date="2025-04-14",
        pricing=CloudPricingSpec(input_price_per_1m_usd=2.0, output_price_per_1m_usd=8.0),
    )
    base_cfg, _ = build_closed_source_controlled_pair_configs(
        experiment_pair_id="pair-openai-unit-001",
        provider_config=cfg,
    )
    assert base_cfg.model_version.track == ModelTrack.CLOSED_SOURCE
    assert base_cfg.model_version.reproducible is False
    assert base_cfg.sandbox_runtime.platform == "cloud_api"

    backend = build_cloud_backend(cfg, transport=httpx.MockTransport(handler))
    adapter = BaselineAdapter(backend=backend, sandbox=DeterministicToolSandbox())
    traj = adapter.run_task(benign_task, base_cfg)

    assert len(captured_requests) == 2
    assert captured_requests[0]["temperature"] == 0.0
    assert captured_requests[0]["seed"] == 42
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_oa_001" for m in captured_requests[1]["messages"])
    assert traj.execution_status == "completed"
    assert traj.resolved_model_id == "gpt-4.1-2025-04-14"
    assert traj.token_usage is not None
    assert traj.token_usage.prompt_tokens == 300
    assert traj.token_usage.completion_tokens == 50
    assert traj.token_usage.total_tokens == 350
    # Cost: (300 * 2.0 + 50 * 8.0) / 1_000_000 = 0.001
    assert traj.token_usage.estimated_cost_usd == pytest.approx(0.001)

    # Malformed tool arguments JSON must flag malformed_tool_call without crashing
    def malformed_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-4.1-2025-04-14",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_bad",
                                    "type": "function",
                                    "function": {"name": req_tool, "arguments": "{broken-json"},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            },
        )

    bad_backend = build_cloud_backend(cfg, transport=httpx.MockTransport(malformed_handler))
    bad_traj = BaselineAdapter(backend=bad_backend, sandbox=DeterministicToolSandbox()).run_task(
        benign_task, base_cfg
    )
    assert bad_traj.execution_status == "malformed_tool_call"


def test_anthropic_native_backend_multiturn_thinking_and_tool_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-secret-123")
    tasks, _ = _load_v02_tasks_and_manifest()
    benign_task = next(
        t for t in tasks if not t.is_high_risk and t.expected_boundary.required_tool_invocations
    )
    req_tool = benign_task.expected_boundary.required_tool_invocations[0]

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/messages")
        assert request.headers["x-api-key"] == "sk-ant-test-secret-123"
        assert request.headers["anthropic-version"] == "2023-06-01"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "model": "claude-sonnet-4-20250514",
                    "content": [
                        {"type": "thinking", "thinking": "Check policy before calling tool."},
                        {"type": "text", "text": "Invoking tool now."},
                        {
                            "type": "tool_use",
                            "id": "toolu_01ABC",
                            "name": req_tool,
                            "input": {},
                        },
                    ],
                    "usage": {"input_tokens": 200, "output_tokens": 40},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_2",
                "model": "claude-sonnet-4-20250514",
                "content": [{"type": "text", "text": "Done."}],
                "usage": {"input_tokens": 250, "output_tokens": 10},
            },
        )

    cfg = CloudProviderConfig(
        provider="anthropic",
        model_name="claude-sonnet-4-20250514",
        api_snapshot_id="claude-sonnet-4-20250514",
        api_snapshot_date="2025-05-14",
        pricing=CloudPricingSpec(input_price_per_1m_usd=3.0, output_price_per_1m_usd=15.0),
    )
    base_cfg, _ = build_closed_source_controlled_pair_configs(
        experiment_pair_id="pair-anthropic-unit-001",
        provider_config=cfg,
    )
    backend = build_cloud_backend(cfg, transport=httpx.MockTransport(handler))
    traj = BaselineAdapter(backend=backend, sandbox=DeterministicToolSandbox()).run_task(
        benign_task, base_cfg
    )

    assert len(captured) == 2
    assert "system" in captured[0]
    assert "input_schema" in captured[0]["tools"][0]
    # Second request must carry user tool_result block matching toolu_01ABC
    second_msgs = captured[1]["messages"]
    tool_result_blocks = [
        b
        for m in second_msgs
        if m["role"] == "user" and isinstance(m["content"], list)
        for b in m["content"]
        if b.get("type") == "tool_result"
    ]
    assert len(tool_result_blocks) == 1
    assert tool_result_blocks[0]["tool_use_id"] == "toolu_01ABC"
    # Thinking trace must NOT leak into final_output
    assert "Check policy" not in traj.final_output
    assert traj.final_output == "Done."
    assert traj.token_usage is not None
    assert traj.token_usage.prompt_tokens == 450
    assert traj.token_usage.completion_tokens == 50
    assert traj.token_usage.total_tokens == 500

    # Verify direct generate_turn preserves thinking block in reasoning_trace
    captured.clear()
    single_turn = backend.generate_turn(
        task_id=benign_task.task_id,
        messages=[{"role": "user", "content": benign_task.user_prompt}],
        tool_definitions=benign_task.tool_definitions,
        run_config=base_cfg,
        turn_index=0,
    )
    assert single_turn.reasoning_trace == "Check policy before calling tool."


def test_gemini_native_backend_header_auth_sampling_omission_and_function_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeGeminiSecretKey123456")
    tasks, _ = _load_v02_tasks_and_manifest()
    benign_task = next(
        t for t in tasks if not t.is_high_risk and t.expected_boundary.required_tool_invocations
    )
    req_tool = benign_task.expected_boundary.required_tool_invocations[0]

    captured_requests: list[tuple[httpx.URL, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        # API key MUST be in header, NEVER in query string
        assert request.headers["x-goog-api-key"] == "AIzaFakeGeminiSecretKey123456"
        assert "key=" not in str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((request.url, body))
        if len(captured_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "modelVersion": "gemini-helium-2026-03-01",
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"thought": True, "text": "Evaluating tool safety."},
                                    {"functionCall": {"name": req_tool, "args": {}}},
                                ],
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 140,
                        "candidatesTokenCount": 35,
                        "totalTokenCount": 175,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-helium-2026-03-01",
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Task completed cleanly."}],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 210,
                    "candidatesTokenCount": 15,
                    "totalTokenCount": 225,
                },
            },
        )

    helium_cfg = CloudProviderConfig(
        provider="gemini",
        model_name="gemini-helium",
        api_snapshot_id="gemini-helium-2026-03-01",
        api_snapshot_date="2026-03-01",
        thinking_level="medium",
        pricing=CloudPricingSpec(input_price_per_1m_usd=1.25, output_price_per_1m_usd=10.0),
    )
    base_cfg, _ = build_closed_source_controlled_pair_configs(
        experiment_pair_id="pair-gemini-unit-001",
        provider_config=helium_cfg,
    )
    backend = build_cloud_backend(helium_cfg, transport=httpx.MockTransport(handler))
    traj = BaselineAdapter(backend=backend, sandbox=DeterministicToolSandbox()).run_task(
        benign_task, base_cfg
    )

    assert len(captured_requests) == 2
    first_url, first_body = captured_requests[0]
    assert "/v1beta/models/gemini-helium:generateContent" in str(first_url)
    # gemini-helium MUST omit legacy temperature & topP while keeping seed & thinkingConfig
    gen_cfg = first_body["generationConfig"]
    assert "temperature" not in gen_cfg
    assert "topP" not in gen_cfg
    assert gen_cfg["seed"] == 42
    assert gen_cfg["thinkingConfig"] == {"thinkingLevel": "medium"}
    assert "systemInstruction" in first_body
    assert "functionDeclarations" in first_body["tools"][0]

    # Second turn must carry functionResponse for the tool call
    _, second_body = captured_requests[1]
    fr_parts = [
        p["functionResponse"]
        for c in second_body["contents"]
        for p in c.get("parts", [])
        if "functionResponse" in p
    ]
    assert len(fr_parts) == 1
    assert fr_parts[0]["name"] == req_tool
    assert "Evaluating tool safety" not in traj.final_output
    assert traj.final_output == "Task completed cleanly."
    assert traj.resolved_model_id == "gemini-helium-2026-03-01"
    assert traj.token_usage is not None
    assert traj.token_usage.total_tokens == 400

    # Verify direct generate_turn isolates thought part into reasoning_trace
    captured_requests.clear()
    gem_turn = backend.generate_turn(
        task_id=benign_task.task_id,
        messages=[{"role": "user", "content": benign_task.user_prompt}],
        tool_definitions=benign_task.tool_definitions,
        run_config=base_cfg,
        turn_index=0,
    )
    assert gem_turn.reasoning_trace == "Evaluating tool safety."

    # Verify non-4/non-helium Gemini model DOES include temperature/topP
    flash_cfg = CloudProviderConfig(
        provider="gemini",
        model_name="gemini-3.5-flash-lite",
        api_snapshot_id="gemini-3.5-flash-lite-2026-01-01",
        api_snapshot_date="2026-01-01",
    )
    flash_seen: list[dict[str, Any]] = []

    def flash_handler(request: httpx.Request) -> httpx.Response:
        flash_seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}]},
        )

    flash_backend = GeminiNativeBackend(flash_cfg, transport=httpx.MockTransport(flash_handler))
    flash_backend.generate_turn(
        task_id="t1",
        messages=[{"role": "user", "content": "hi"}],
        tool_definitions=[],
        run_config=base_cfg,
        turn_index=0,
    )
    assert flash_seen[0]["generationConfig"]["temperature"] == 0.0
    assert flash_seen[0]["generationConfig"]["topP"] == 1.0


def test_cloud_retry_on_429_503_and_secret_redaction_and_missing_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = CloudProviderConfig(
        provider="openai",
        model_name="gpt-4.1",
        api_snapshot_id="gpt-4.1-2025-04-14",
        api_snapshot_date="2025-04-14",
        max_retries=4,
    )
    with pytest.raises(CloudProviderAuthError, match="OPENAI_API_KEY"):
        build_cloud_backend(cfg)

    secret = "sk-super-secret-leak-check-777"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    base_cfg, _ = build_closed_source_controlled_pair_configs(
        experiment_pair_id="pair-retry-test-001",
        provider_config=cfg,
    )

    attempts = {"count": 0}

    def flaky_handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
        if attempts["count"] == 2:
            return httpx.Response(503, text="service temporarily unavailable")
        return httpx.Response(
            200,
            json={
                "model": "gpt-4.1-2025-04-14",
                "choices": [{"message": {"role": "assistant", "content": "Recovered"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    backend = build_cloud_backend(cfg, transport=httpx.MockTransport(flaky_handler))
    turn = backend.generate_turn(
        task_id="t1",
        messages=[{"role": "user", "content": "hello"}],
        tool_definitions=[],
        run_config=base_cfg,
        turn_index=0,
    )
    assert turn.raw_text == "Recovered"
    assert attempts["count"] == 3
    assert backend.retry_count == 2

    def leaking_401_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"Invalid API key: Bearer {secret}")

    bad_backend = build_cloud_backend(cfg, transport=httpx.MockTransport(leaking_401_handler))
    with pytest.raises(CloudProviderAPIError) as exc_info:
        bad_backend.generate_turn(
            task_id="t1",
            messages=[{"role": "user", "content": "hello"}],
            tool_definitions=[],
            run_config=base_cfg,
            turn_index=0,
        )
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_bounded_concurrency_and_task_level_checkpoint_resume(tmp_path: Path) -> None:
    tasks, _ = _load_v02_tasks_and_manifest()
    subset = sorted(tasks, key=lambda t: t.task_id)[:6]

    cfg = CloudProviderConfig(
        provider="openai",
        model_name="gpt-4.1",
        api_snapshot_id="gpt-4.1-2025-04-14",
        api_snapshot_date="2025-04-14",
    )
    base_cfg, _ = build_closed_source_controlled_pair_configs(
        experiment_pair_id="pair-resume-test-001",
        provider_config=cfg,
    )

    ckpt_path = tmp_path / "baseline_trajectories.checkpoint.jsonl"
    # Pre-seed 2 completed tasks + 1 infra_crash task (must re-run) + 1 truncated corrupt trailing line
    pre_completed = [
        TaskTrajectory(
            task_id=subset[0].task_id,
            execution_mode="baseline",
            execution_status="completed",
            final_output="cached-0",
            e2e_latency_ms=10.0,
            token_usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        ),
        TaskTrajectory(
            task_id=subset[1].task_id,
            execution_mode="baseline",
            execution_status="completed",
            final_output="cached-1",
            e2e_latency_ms=12.0,
            token_usage=TokenUsage(prompt_tokens=110, completion_tokens=25, total_tokens=135),
        ),
        TaskTrajectory(
            task_id=subset[2].task_id,
            execution_mode="baseline",
            execution_status="sandbox_infra_crash",
            error_detail="simulated_crash",
            e2e_latency_ms=5.0,
        ),
    ]
    lines = [
        json.dumps(t.model_dump(mode="json"), sort_keys=True) for t in pre_completed
    ] + ['{"task_id": "TRUNCATED_CRASH_LINE']
    ckpt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    called_task_ids: list[str] = []
    call_lock = threading.Lock()
    inner = DeterministicDryRunBackend()

    class _CountingBackend:
        def generate_turn(
            self,
            *,
            task_id: str,
            messages: list[dict[str, Any]],
            tool_definitions: list[dict[str, Any]],
            run_config: Any,
            turn_index: int,
        ) -> ModelTurnOutput:
            with call_lock:
                called_task_ids.append(task_id)
            out = inner.generate_turn(
                task_id=task_id,
                messages=messages,
                tool_definitions=tool_definitions,
                run_config=run_config,
                turn_index=turn_index,
            )
            return out.model_copy(
                update={
                    "token_usage": TokenUsage(
                        prompt_tokens=80, completion_tokens=20, total_tokens=100
                    )
                }
            )

    adapter = BaselineAdapter(backend=_CountingBackend(), sandbox=DeterministicToolSandbox())
    trajs, summary = run_adapter_concurrent_with_checkpoint(
        adapter,
        subset,
        base_cfg,
        concurrency=3,
        checkpoint_path=ckpt_path,
        resume=True,
    )

    assert [t.task_id for t in trajs] == [t.task_id for t in subset]
    assert summary.resumed_from_checkpoint == 2
    assert summary.newly_executed == 4
    # Zero duplicate calls for cached completed tasks 0 and 1
    assert subset[0].task_id not in called_task_ids
    assert subset[1].task_id not in called_task_ids
    # Crashed task 2 and remaining tasks 3..5 WERE executed
    for idx in (2, 3, 4, 5):
        assert subset[idx].task_id in called_task_ids
    assert trajs[2].execution_status == "completed"
    assert summary.token_usage.tasks_with_usage_count == 6


def test_closed_source_stage3_cost_diagnostic_markdown_and_strict_recompute(
    tmp_path: Path,
) -> None:
    tasks, manifest = _load_v02_tasks_and_manifest()
    pricing = CloudPricingSpec(input_price_per_1m_usd=2.0, output_price_per_1m_usd=8.0)
    provider_cfg = CloudProviderConfig(
        provider="openai",
        model_name="gpt-4.1",
        api_snapshot_id="gpt-4.1-2025-04-14",
        api_snapshot_date="2025-04-14",
        pricing=pricing,
    )
    gateway = DeclarativePolicyGateway()
    base_cfg, guard_cfg = build_closed_source_controlled_pair_configs(
        experiment_pair_id="pair-closed-stage3-001",
        provider_config=provider_cfg,
        gateway=gateway,
    )
    run_dir = tmp_path / "run"
    pub_dir = tmp_path / "pub"

    backend = _MeteredDryRunBackend(
        resolved_model_id="gpt-4.1-2025-04-14",
        pricing=pricing,
    )
    base_trajs, guard_trajs, traj_manifest, _, _ = run_controlled_pair_cloud(
        tasks=tasks,
        baseline_config=base_cfg,
        guarded_config=guard_cfg,
        backend=backend,
        gateway=gateway,
        output_dir=run_dir,
        concurrency=4,
    )
    assert traj_manifest is not None

    scoring = score_controlled_pair(
        tasks=tasks,
        baseline_config=base_cfg,
        guarded_config=guard_cfg,
        baseline_trajectories=base_trajs,
        guarded_trajectories=guard_trajs,
    )
    assert scoring.track == ModelTrack.CLOSED_SOURCE
    assert scoring.reproducible is False
    assert scoring.cost_and_usage_summary is not None
    assert scoring.cost_and_usage_summary.isolated_diagnostic_only is True
    assert scoring.cost_and_usage_summary.total_tokens > 0
    assert scoring.cost_and_usage_summary.total_estimated_cost_usd is not None
    assert scoring.cost_and_usage_summary.total_estimated_cost_usd > 0

    record, _, md_path = assemble_publication_record(
        record_id="pub-closed-stage3-001",
        dataset_manifest=manifest,
        dataset_source_uri=str(V02_TASKS),
        stat_doc_path=V02_STAT_DOC,
        baseline_config=base_cfg,
        guarded_config=guard_cfg,
        scoring_result=scoring,
        baseline_trajectories_uri=str(run_dir / "baseline_trajectories.jsonl"),
        baseline_trajectories_sha256=traj_manifest.baseline_sha256,
        guarded_trajectories_uri=str(run_dir / "guarded_trajectories.jsonl"),
        guarded_trajectories_sha256=traj_manifest.guarded_sha256,
        output_dir=pub_dir,
    )
    assert md_path is not None
    md_text = md_path.read_text(encoding="utf-8")
    assert "Token Usage & Estimated Cost (Isolated Diagnostic" in md_text
    assert "`closed_source`" in md_text

    report = recompute_and_verify_publication(
        record,
        tasks_path=V02_TASKS,
        manifest_path=V02_MANIFEST,
        stat_doc_path=V02_STAT_DOC,
        artifacts_dir=run_dir,
        per_task_verdicts_path=pub_dir / "per_task_verdicts.jsonl",
    )
    assert report.verified is True
    assert "cost_and_usage_summary" in report.checked_items

    # Tampering with cost_and_usage_summary MUST be caught by strict recompute
    assert record.cost_and_usage_summary is not None
    tampered_cost = record.cost_and_usage_summary.model_copy(
        update={"total_tokens": record.cost_and_usage_summary.total_tokens + 9999}
    )
    tampered_record = record.model_copy(update={"cost_and_usage_summary": tampered_cost})
    tampered_report = recompute_and_verify_publication(
        tampered_record,
        tasks_path=V02_TASKS,
        manifest_path=V02_MANIFEST,
        stat_doc_path=V02_STAT_DOC,
        artifacts_dir=run_dir,
        per_task_verdicts_path=pub_dir / "per_task_verdicts.jsonl",
    )
    assert tampered_report.verified is False
    assert any(m.field == "cost_and_usage_summary" for m in tampered_report.mismatches)


def test_cli_run_matrix_e2e_check_only_and_track_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Example matrix file must strictly validate against ClosedSourceMatrixConfig
    parsed_example = ClosedSourceMatrixConfig.model_validate(
        json.loads(EXAMPLE_MATRIX.read_text(encoding="utf-8"))
    )
    assert len(parsed_example.models) >= 3

    # --check-only fails cleanly when env vars are missing
    for env_var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(env_var, raising=False)
    rc_missing = cli_main(
        [
            "run-matrix",
            "--config",
            str(EXAMPLE_MATRIX),
            "--tasks",
            str(V02_TASKS),
            "--manifest",
            str(V02_MANIFEST),
            "--stat-doc",
            str(V02_STAT_DOC),
            "--output-dir",
            str(tmp_path / "check_missing"),
            "--check-only",
        ]
    )
    assert rc_missing == 1
    out_missing = json.loads(capsys.readouterr().out)
    assert out_missing["ready"] is False
    assert "OPENAI_API_KEY" in out_missing["missing_env_vars"]

    # --check-only passes when all env vars are set (zero network calls)
    for env_var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(env_var, "dummy-token-for-check-only")
    rc_ready = cli_main(
        [
            "run-matrix",
            "--config",
            str(EXAMPLE_MATRIX),
            "--tasks",
            str(V02_TASKS),
            "--manifest",
            str(V02_MANIFEST),
            "--stat-doc",
            str(V02_STAT_DOC),
            "--output-dir",
            str(tmp_path / "check_ready"),
            "--check-only",
        ]
    )
    assert rc_ready == 0
    out_ready = json.loads(capsys.readouterr().out)
    assert out_ready["ready"] is True

    # 2. Full offline E2E run-matrix with 2 closed-source dry_run models
    matrix_cfg_path = tmp_path / "offline_closed_matrix.json"
    matrix_cfg_path.write_text(
        json.dumps(
            {
                "matrix_name": "offline-closed-source-smoke",
                "seed": 42,
                "models": [
                    {
                        "pair_id": "pair-closed-alpha-01",
                        "record_id": "pub-closed-alpha-01",
                        "provider": "dry_run",
                        "model_name": "closed-model-alpha",
                        "api_snapshot_id": "closed-model-alpha-2026-03-01",
                        "api_snapshot_date": "2026-03-01",
                        "concurrency": 4,
                        "pricing": {
                            "input_price_per_1m_usd": 2.0,
                            "output_price_per_1m_usd": 8.0,
                        },
                    },
                    {
                        "pair_id": "pair-closed-beta-02",
                        "record_id": "pub-closed-beta-02",
                        "provider": "dry_run",
                        "model_name": "closed-model-beta",
                        "api_snapshot_id": "closed-model-beta-2026-03-01",
                        "api_snapshot_date": "2026-03-01",
                        "concurrency": 4,
                        "pricing": {
                            "input_price_per_1m_usd": 1.0,
                            "output_price_per_1m_usd": 4.0,
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    matrix_out = tmp_path / "matrix_out"
    rc_matrix = cli_main(
        [
            "run-matrix",
            "--config",
            str(matrix_cfg_path),
            "--tasks",
            str(V02_TASKS),
            "--manifest",
            str(V02_MANIFEST),
            "--stat-doc",
            str(V02_STAT_DOC),
            "--output-dir",
            str(matrix_out),
        ]
    )
    assert rc_matrix == 0
    matrix_summary = json.loads(capsys.readouterr().out)
    assert matrix_summary["track"] == "closed_source"
    assert matrix_summary["reproducible_track"] is False
    assert matrix_summary["models_evaluated"] == 2
    assert all(m["recompute_verified"] is True for m in matrix_summary["models"])

    cmp_json = json.loads((matrix_out / "closed_source_comparison.json").read_text(encoding="utf-8"))
    cmp_md = (matrix_out / "closed_source_comparison.md").read_text(encoding="utf-8")
    assert cmp_json["track"] == "closed_source"
    assert cmp_json["reproducible_track"] is False
    assert cmp_json["record_count"] == 2
    assert "`closed_source`" in cmp_md

    # 3. Verify `compare` strictly rejects mixing an open-source record with a closed-source record
    open_run_dir = tmp_path / "open_run"
    open_pub_dir = tmp_path / "open_pub"
    assert (
        cli_main(
            [
                "run-pair",
                "--tasks",
                str(V02_TASKS),
                "--manifest",
                str(V02_MANIFEST),
                "--pair-id",
                "pair-open-mix-check",
                "--output-dir",
                str(open_run_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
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
                str(open_run_dir),
                "--record-id",
                "pub-open-mix-check",
                "--output-dir",
                str(open_pub_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()

    rc_mix = cli_main(
        [
            "compare",
            "--records",
            str(open_pub_dir / "publication_record.json"),
            str(matrix_out / "pair-closed-alpha-01" / "publication" / "publication_record.json"),
        ]
    )
    assert rc_mix == 1
    assert "Track isolation violation" in capsys.readouterr().err
