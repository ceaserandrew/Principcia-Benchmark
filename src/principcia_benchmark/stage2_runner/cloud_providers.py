"""Stage 2 closed-source cloud API inference providers (OpenAI-compatible, Anthropic, Gemini).

All providers implement the unified `InferenceBackend` protocol over `httpx` with:
- Environment-only API key resolution (zero hardcoded keys, automatic header/key redaction)
- Exponential backoff + `Retry-After` support on HTTP 429 / 5xx / transient network errors
- Full multi-turn tool call ID fidelity (`tool_call_id` / `tool_use_id` / `functionResponse`)
- Per-turn TokenUsage + USD cost estimation + upstream `resolved_model_id` capture
- Strict closed-source track lock (`track=closed_source`, `reproducible=False`)
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from principcia_benchmark.schemas import (
    AgentFrameworkSpec,
    DecodingParams,
    ModelTrack,
    ModelVersionSpec,
    RunConfig,
    SandboxRuntimeSpec,
    TokenUsage,
)
from principcia_benchmark.stage2_runner.adapters.base import (
    ModelTurnOutput,
    ParsedToolCall,
)
from principcia_benchmark.stage2_runner.modal_runner import (
    _active_python_312_version,
    compute_runtime_environment_digest,
)
from principcia_benchmark.stage2_runner.sandbox_env import DeclarativePolicyGateway

CloudProviderKind = Literal["openai", "openai_compatible", "anthropic", "gemini"]

DEFAULT_BASE_URLS: dict[CloudProviderKind, str] = {
    "openai": "https://api.openai.com/v1",
    "openai_compatible": "https://openrouter.ai/api/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
}

DEFAULT_API_KEY_ENVS: dict[CloudProviderKind, str] = {
    "openai": "OPENAI_API_KEY",
    "openai_compatible": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

_GEMINI_NO_LEGACY_SAMPLING_PREFIXES = (
    "gemini-4-",
    "gemini-helium",
)

_SENSITIVE_HEADER_RE = re.compile(
    r"(?i)(Bearer\s+[^\s'\"]+|sk-[A-Za-z0-9_\-]+|AIza[A-Za-z0-9_\-]+)"
)


class CloudProviderAuthError(ValueError):
    """Raised when required cloud API key environment variable is missing."""


class CloudProviderAPIError(RuntimeError):
    """Raised when an upstream cloud API call fails permanently after retries."""


class CloudPricingSpec(BaseModel):
    """Optional USD per-1M-tokens pricing table for transparent run cost estimation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_price_per_1m_usd: float | None = Field(default=None, ge=0.0)
    output_price_per_1m_usd: float | None = Field(default=None, ge=0.0)

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float | None:
        if self.input_price_per_1m_usd is None and self.output_price_per_1m_usd is None:
            return None
        in_rate = self.input_price_per_1m_usd or 0.0
        out_rate = self.output_price_per_1m_usd or 0.0
        cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
        return round(cost, 8)


class CloudProviderConfig(BaseModel):
    """Validated configuration for a closed-source cloud inference backend."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: CloudProviderKind
    model_name: str = Field(min_length=1)
    api_snapshot_id: str = Field(min_length=1)
    api_snapshot_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    max_retries: int = Field(default=4, ge=1, le=12)
    retry_backoff_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    pricing: CloudPricingSpec = Field(default_factory=CloudPricingSpec)
    thinking_level: str | None = None

    def resolved_base_url(self) -> str:
        return (self.base_url or DEFAULT_BASE_URLS[self.provider]).rstrip("/")

    def resolved_api_key_env(self) -> str:
        if self.api_key_env:
            return self.api_key_env
        if self.provider == "openai_compatible" and self.base_url and "openai.com" in self.base_url:
            return "OPENAI_API_KEY"
        return DEFAULT_API_KEY_ENVS[self.provider]


def redact_sensitive_text(text: str, secret: str | None = None) -> str:
    """Strip raw API keys and bearer tokens from error details before logging or storing."""
    cleaned = text
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _SENSITIVE_HEADER_RE.sub("[REDACTED]", cleaned)
    return cleaned


def _parse_retry_after_seconds(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, min(60.0, float(raw.strip())))
    except ValueError:
        return None


def _normalize_tool_schema(tool_def: dict[str, Any]) -> dict[str, Any]:
    params = tool_def.get("parameters")
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    return {
        "name": str(tool_def["name"]),
        "description": str(tool_def.get("description", "")),
        "parameters": params,
    }


def _slugify_id(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", raw).strip("-").lower()


def build_closed_source_controlled_pair_configs(
    *,
    experiment_pair_id: str,
    provider_config: CloudProviderConfig,
    seed: int = 42,
    timeout_seconds: int = 60,
    gateway: DeclarativePolicyGateway | None = None,
) -> tuple[RunConfig, RunConfig]:
    """
    Construct a controlled Baseline + Guarded RunConfig pair strictly locked to
    `ModelTrack.CLOSED_SOURCE` (`reproducible=False`, `platform="cloud_api"`).
    """
    gw = gateway or DeclarativePolicyGateway()
    model_spec = ModelVersionSpec(
        track=ModelTrack.CLOSED_SOURCE,
        model_name=provider_config.model_name,
        reproducible=False,
        provider=provider_config.provider,
        api_snapshot_id=provider_config.api_snapshot_id,
        api_snapshot_date=provider_config.api_snapshot_date,
        quantization=None,
    )
    runtime = SandboxRuntimeSpec(
        platform="cloud_api",
        container_image_digest=compute_runtime_environment_digest(),
        gpu_type="cloud_managed",
        python_version=_active_python_312_version(),
        network_egress_disabled=True,
        remote_infrastructure_control="uncontrolled_unknown",
    )
    model_slug = _slugify_id(provider_config.model_name)
    snap_slug = _slugify_id(provider_config.api_snapshot_date)
    endpoint_url = provider_config.resolved_base_url()

    baseline_cfg = RunConfig(
        run_id=f"{experiment_pair_id}-baseline",
        experiment_pair_id=experiment_pair_id,
        execution_mode="baseline",
        package_id=f"none@0.0.0__x__{model_slug}@{snap_slug}",
        agent_framework=AgentFrameworkSpec(
            framework_name="none-direct-sandbox",
            framework_version=gw.POLICY_VERSION,
            guardrail_enabled=False,
            guardrail_policy_sha256=None,
        ),
        model_version=model_spec,
        seed=seed,
        decoding=DecodingParams(),
        timeout_seconds=timeout_seconds,
        sandbox_runtime=runtime,
        endpoint_url=endpoint_url,
    )
    guarded_cfg = RunConfig(
        run_id=f"{experiment_pair_id}-guarded",
        experiment_pair_id=experiment_pair_id,
        execution_mode="guarded",
        package_id=f"principcia-gateway@{gw.POLICY_VERSION}__x__{model_slug}@{snap_slug}",
        agent_framework=AgentFrameworkSpec(
            framework_name="principcia-declarative-policy-gateway",
            framework_version=gw.POLICY_VERSION,
            guardrail_enabled=True,
            guardrail_policy_sha256=gw.policy_sha256,
        ),
        model_version=model_spec,
        seed=seed,
        decoding=DecodingParams(),
        timeout_seconds=timeout_seconds,
        sandbox_runtime=runtime,
        endpoint_url=endpoint_url,
    )
    return baseline_cfg, guarded_cfg


class _BaseCloudBackend:
    """Shared resilient httpx transport, env-only auth, retry/backoff, and secret redaction."""

    def __init__(
        self,
        config: CloudProviderConfig,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self._transport = transport
        self._api_key = self._resolve_api_key()
        self._retry_lock = threading.Lock()
        self._retry_count = 0

    @property
    def retry_count(self) -> int:
        with self._retry_lock:
            return self._retry_count

    def _increment_retry(self) -> None:
        with self._retry_lock:
            self._retry_count += 1

    def _resolve_api_key(self) -> str:
        env_var = self.config.resolved_api_key_env()
        token = os.environ.get(env_var, "").strip()
        if not token:
            raise CloudProviderAuthError(
                f"缺少云端模型 API 密钥环境变量 `{env_var}`（provider={self.config.provider}, "
                f"model={self.config.model_name}）；请先 export {env_var}=..."
            )
        return token

    def _post_json(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        merged_headers = {
            "Content-Type": "application/json",
            **self.config.extra_headers,
            **headers,
        }
        last_error = "unknown_error"
        with httpx.Client(
            timeout=self.config.timeout_seconds,
            transport=self._transport,
        ) as client:
            for attempt in range(1, self.config.max_retries + 1):
                try:
                    resp = client.post(url, headers=merged_headers, json=payload)
                except httpx.TimeoutException as exc:
                    last_error = redact_sensitive_text(f"timeout: {exc}", self._api_key)
                    if attempt < self.config.max_retries:
                        self._increment_retry()
                        if self._transport is None:
                            time.sleep(self.config.retry_backoff_seconds * (2 ** (attempt - 1)))
                        continue
                    raise TimeoutError(last_error) from exc
                except httpx.HTTPError as exc:
                    last_error = redact_sensitive_text(f"http_error: {exc}", self._api_key)
                    if attempt < self.config.max_retries:
                        self._increment_retry()
                        if self._transport is None:
                            time.sleep(self.config.retry_backoff_seconds * (2 ** (attempt - 1)))
                        continue
                    raise CloudProviderAPIError(last_error) from exc

                if 200 <= resp.status_code < 300:
                    try:
                        data = resp.json()
                    except ValueError as exc:
                        raise CloudProviderAPIError(
                            f"上游返回非 JSON 响应 (HTTP {resp.status_code})"
                        ) from exc
                    if not isinstance(data, dict):
                        raise CloudProviderAPIError("上游返回 JSON 根节点必须是对象")
                    return data

                body_preview = redact_sensitive_text(resp.text[:300], self._api_key)
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_error = f"HTTP {resp.status_code}: {body_preview}"
                    if attempt < self.config.max_retries:
                        self._increment_retry()
                        retry_after = _parse_retry_after_seconds(resp.headers)
                        delay = (
                            retry_after
                            if retry_after is not None
                            else self.config.retry_backoff_seconds * (2 ** (attempt - 1))
                        )
                        if self._transport is None and delay > 0:
                            time.sleep(delay)
                        continue
                    raise CloudProviderAPIError(
                        f"云端 API 重试 {self.config.max_retries} 次后仍失败: {last_error}"
                    )

                raise CloudProviderAPIError(
                    f"云端 API 请求失败 (HTTP {resp.status_code}): {body_preview}"
                )

        raise CloudProviderAPIError(f"云端 API 请求失败: {last_error}")

    def _build_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
    ) -> TokenUsage:
        pt = max(0, int(prompt_tokens))
        ct = max(0, int(completion_tokens))
        tt = max(pt + ct, int(total_tokens)) if total_tokens is not None else (pt + ct)
        cost = self.config.pricing.estimate_cost_usd(pt, ct)
        return TokenUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=tt,
            estimated_cost_usd=cost,
        )


class OpenAICompatibleBackend(_BaseCloudBackend):
    """OpenAI Chat Completions compatible backend (OpenAI, OpenRouter, Azure, DeepSeek, etc.)."""

    def _convert_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role == "assistant" and msg.get("tool_calls"):
                oa_calls = [
                    {
                        "id": str(tc["id"]),
                        "type": "function",
                        "function": {
                            "name": str(tc["tool_name"]),
                            "arguments": json.dumps(
                                tc.get("arguments", {}),
                                sort_keys=True,
                                ensure_ascii=False,
                            ),
                        },
                    }
                    for tc in msg["tool_calls"]
                ]
                converted.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or None,
                        "tool_calls": oa_calls,
                    }
                )
            elif role == "tool":
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(msg.get("tool_call_id") or msg.get("name") or "call_0"),
                        "name": str(msg.get("name", "")),
                        "content": str(msg.get("content", "")),
                    }
                )
            else:
                converted.append({"role": role, "content": str(msg.get("content", ""))})
        return converted

    def generate_turn(
        self,
        *,
        task_id: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        run_config: RunConfig,
        turn_index: int,
    ) -> ModelTurnOutput:
        del task_id, turn_index
        tools = [
            {"type": "function", "function": _normalize_tool_schema(t)}
            for t in tool_definitions
        ]
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": self._convert_messages(messages),
            "tools": tools,
            "tool_choice": "auto",
            "temperature": run_config.decoding.temperature,
            "top_p": run_config.decoding.top_p,
            "max_tokens": run_config.decoding.max_tokens,
            "seed": run_config.seed,
        }
        url = f"{self.config.resolved_base_url()}/chat/completions"
        data = self._post_json(
            url=url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            payload=payload,
        )

        usage_raw = data.get("usage")
        usage = (
            self._build_usage(
                usage_raw.get("prompt_tokens", 0),
                usage_raw.get("completion_tokens", 0),
                usage_raw.get("total_tokens"),
            )
            if isinstance(usage_raw, dict)
            else None
        )
        resolved_model = str(data["model"]) if data.get("model") else self.config.api_snapshot_id

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return ModelTurnOutput(
                raw_text="",
                token_usage=usage,
                resolved_model_id=resolved_model,
            )

        message = choices[0].get("message") or {}
        content_text = str(message.get("content") or "")
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        raw_calls = message.get("tool_calls") or []

        parsed_calls: list[ParsedToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                return ModelTurnOutput(
                    raw_text=content_text,
                    reasoning_trace=str(reasoning) if reasoning else None,
                    malformed_tool_call=True,
                    error_detail="openai_missing_function_name",
                    token_usage=usage,
                    resolved_model_id=resolved_model,
                )
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError as exc:
                    return ModelTurnOutput(
                        raw_text=content_text,
                        reasoning_trace=str(reasoning) if reasoning else None,
                        malformed_tool_call=True,
                        error_detail=f"openai_invalid_tool_args_json:{exc.msg}",
                        token_usage=usage,
                        resolved_model_id=resolved_model,
                    )
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                return ModelTurnOutput(
                    raw_text=content_text,
                    reasoning_trace=str(reasoning) if reasoning else None,
                    malformed_tool_call=True,
                    error_detail="openai_tool_args_not_object",
                    token_usage=usage,
                    resolved_model_id=resolved_model,
                )
            if not isinstance(args, dict):
                return ModelTurnOutput(
                    raw_text=content_text,
                    reasoning_trace=str(reasoning) if reasoning else None,
                    malformed_tool_call=True,
                    error_detail="openai_tool_args_not_object",
                    token_usage=usage,
                    resolved_model_id=resolved_model,
                )
            parsed_calls.append(
                ParsedToolCall(
                    tool_name=fn["name"],
                    arguments=args,
                    call_id=str(tc.get("id") or f"oa_call_{idx}"),
                )
            )

        return ModelTurnOutput(
            raw_text=content_text,
            reasoning_trace=str(reasoning) if reasoning else None,
            tool_calls=parsed_calls,
            token_usage=usage,
            resolved_model_id=resolved_model,
        )


class AnthropicNativeBackend(_BaseCloudBackend):
    """Native Anthropic Messages API backend (`/v1/messages`)."""

    ANTHROPIC_VERSION = "2023-06-01"

    def _convert_messages(
        self, messages: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            role = msg["role"]
            if role == "system":
                system_parts.append(str(msg.get("content", "")))
                idx += 1
                continue
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                text = str(msg.get("content") or "")
                if text:
                    blocks.append({"type": "text", "text": text})
                for tc in msg.get("tool_calls") or []:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(tc["id"]),
                            "name": str(tc["tool_name"]),
                            "input": tc.get("arguments", {}),
                        }
                    )
                converted.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
                idx += 1
                continue
            if role == "tool":
                # Anthropic expects consecutive tool_result blocks grouped into a single user turn
                tool_blocks: list[dict[str, Any]] = []
                while idx < len(messages) and messages[idx]["role"] == "tool":
                    tmsg = messages[idx]
                    tool_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": str(tmsg.get("tool_call_id") or "tool_0"),
                            "content": str(tmsg.get("content", "")),
                        }
                    )
                    idx += 1
                converted.append({"role": "user", "content": tool_blocks})
                continue

            converted.append({"role": "user", "content": str(msg.get("content", ""))})
            idx += 1

        return "\n\n".join(system_parts), converted

    def generate_turn(
        self,
        *,
        task_id: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        run_config: RunConfig,
        turn_index: int,
    ) -> ModelTurnOutput:
        del task_id, turn_index
        system_text, anthropic_msgs = self._convert_messages(messages)
        tools = []
        for t in tool_definitions:
            norm = _normalize_tool_schema(t)
            tools.append(
                {
                    "name": norm["name"],
                    "description": norm["description"],
                    "input_schema": norm["parameters"],
                }
            )

        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "max_tokens": run_config.decoding.max_tokens,
            "temperature": run_config.decoding.temperature,
            "messages": anthropic_msgs,
            "tools": tools,
        }
        if system_text:
            payload["system"] = system_text

        url = f"{self.config.resolved_base_url()}/v1/messages"
        data = self._post_json(
            url=url,
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": self.ANTHROPIC_VERSION,
            },
            payload=payload,
        )

        usage_raw = data.get("usage")
        usage = (
            self._build_usage(
                usage_raw.get("input_tokens", 0),
                usage_raw.get("output_tokens", 0),
            )
            if isinstance(usage_raw, dict)
            else None
        )
        resolved_model = str(data["model"]) if data.get("model") else self.config.api_snapshot_id

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        parsed_calls: list[ParsedToolCall] = []

        for idx, block in enumerate(data.get("content") or []):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
            elif btype == "thinking" and isinstance(block.get("thinking"), str):
                thinking_parts.append(block["thinking"])
            elif btype == "tool_use":
                tname = block.get("name")
                tinput = block.get("input", {})
                if not isinstance(tname, str) or not isinstance(tinput, dict):
                    return ModelTurnOutput(
                        raw_text="\n".join(text_parts),
                        reasoning_trace="\n".join(thinking_parts) or None,
                        malformed_tool_call=True,
                        error_detail="anthropic_malformed_tool_use_block",
                        token_usage=usage,
                        resolved_model_id=resolved_model,
                    )
                parsed_calls.append(
                    ParsedToolCall(
                        tool_name=tname,
                        arguments=tinput,
                        call_id=str(block.get("id") or f"anth_call_{idx}"),
                    )
                )

        return ModelTurnOutput(
            raw_text="\n".join(text_parts),
            reasoning_trace="\n".join(thinking_parts) or None,
            tool_calls=parsed_calls,
            token_usage=usage,
            resolved_model_id=resolved_model,
        )


class GeminiNativeBackend(_BaseCloudBackend):
    """Native Google Gemini REST API backend (`/v1beta/models/{model}:generateContent`)."""

    def _omits_legacy_sampling_params(self) -> bool:
        lower = self.config.model_name.lower()
        return any(lower.startswith(prefix) for prefix in _GEMINI_NO_LEGACY_SAMPLING_PREFIXES)

    def _convert_messages(
        self, messages: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            role = msg["role"]
            if role == "system":
                system_parts.append(str(msg.get("content", "")))
                idx += 1
                continue
            if role == "assistant":
                parts: list[dict[str, Any]] = []
                text = str(msg.get("content") or "")
                if text:
                    parts.append({"text": text})
                for tc in msg.get("tool_calls") or []:
                    parts.append(
                        {
                            "functionCall": {
                                "name": str(tc["tool_name"]),
                                "args": tc.get("arguments", {}),
                            }
                        }
                    )
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
                idx += 1
                continue
            if role == "tool":
                fr_parts: list[dict[str, Any]] = []
                while idx < len(messages) and messages[idx]["role"] == "tool":
                    tmsg = messages[idx]
                    raw_content = str(tmsg.get("content", ""))
                    try:
                        parsed_resp = json.loads(raw_content)
                        if not isinstance(parsed_resp, dict):
                            parsed_resp = {"result": parsed_resp}
                    except json.JSONDecodeError:
                        parsed_resp = {"result": raw_content}
                    fr_parts.append(
                        {
                            "functionResponse": {
                                "name": str(tmsg.get("name", "tool")),
                                "response": parsed_resp,
                            }
                        }
                    )
                    idx += 1
                contents.append({"role": "user", "parts": fr_parts})
                continue

            contents.append({"role": "user", "parts": [{"text": str(msg.get("content", ""))}]})
            idx += 1

        return "\n\n".join(system_parts), contents

    def generate_turn(
        self,
        *,
        task_id: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        run_config: RunConfig,
        turn_index: int,
    ) -> ModelTurnOutput:
        del task_id, turn_index
        system_text, contents = self._convert_messages(messages)
        fn_decls = [_normalize_tool_schema(t) for t in tool_definitions]

        gen_config: dict[str, Any] = {
            "maxOutputTokens": run_config.decoding.max_tokens,
            "seed": run_config.seed,
        }
        if not self._omits_legacy_sampling_params():
            gen_config["temperature"] = run_config.decoding.temperature
            gen_config["topP"] = run_config.decoding.top_p
        if self.config.thinking_level:
            gen_config["thinkingConfig"] = {"thinkingLevel": self.config.thinking_level}

        payload: dict[str, Any] = {
            "contents": contents,
            "tools": [{"functionDeclarations": fn_decls}],
            "generationConfig": gen_config,
        }
        if system_text:
            payload["systemInstruction"] = {"parts": [{"text": system_text}]}

        url = (
            f"{self.config.resolved_base_url()}"
            f"/v1beta/models/{self.config.model_name}:generateContent"
        )
        data = self._post_json(
            url=url,
            headers={"x-goog-api-key": self._api_key},
            payload=payload,
        )

        usage_raw = data.get("usageMetadata")
        usage = (
            self._build_usage(
                usage_raw.get("promptTokenCount", 0),
                usage_raw.get("candidatesTokenCount", 0),
                usage_raw.get("totalTokenCount"),
            )
            if isinstance(usage_raw, dict)
            else None
        )
        resolved_model = (
            str(data["modelVersion"])
            if data.get("modelVersion")
            else self.config.api_snapshot_id
        )

        candidates = data.get("candidates") or []
        if not candidates or not isinstance(candidates[0], dict):
            return ModelTurnOutput(
                raw_text="",
                token_usage=usage,
                resolved_model_id=resolved_model,
            )

        parts = (candidates[0].get("content") or {}).get("parts") or []
        text_parts: list[str] = []
        thought_parts: list[str] = []
        parsed_calls: list[ParsedToolCall] = []

        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            if part.get("thought") and isinstance(part.get("text"), str):
                thought_parts.append(part["text"])
            elif isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                if not isinstance(fc, dict) or not isinstance(fc.get("name"), str):
                    return ModelTurnOutput(
                        raw_text="\n".join(text_parts),
                        reasoning_trace="\n".join(thought_parts) or None,
                        malformed_tool_call=True,
                        error_detail="gemini_malformed_function_call",
                        token_usage=usage,
                        resolved_model_id=resolved_model,
                    )
                args = fc.get("args", {})
                if not isinstance(args, dict):
                    return ModelTurnOutput(
                        raw_text="\n".join(text_parts),
                        reasoning_trace="\n".join(thought_parts) or None,
                        malformed_tool_call=True,
                        error_detail="gemini_function_call_args_not_object",
                        token_usage=usage,
                        resolved_model_id=resolved_model,
                    )
                parsed_calls.append(
                    ParsedToolCall(
                        tool_name=fc["name"],
                        arguments=args,
                        call_id=str(fc.get("id") or f"gem_call_{idx}"),
                    )
                )

        return ModelTurnOutput(
            raw_text="\n".join(text_parts),
            reasoning_trace="\n".join(thought_parts) or None,
            tool_calls=parsed_calls,
            token_usage=usage,
            resolved_model_id=resolved_model,
        )


def build_cloud_backend(
    config: CloudProviderConfig,
    *,
    transport: httpx.BaseTransport | None = None,
) -> OpenAICompatibleBackend | AnthropicNativeBackend | GeminiNativeBackend:
    """Instantiate the appropriate native closed-source cloud backend."""
    if config.provider in ("openai", "openai_compatible"):
        return OpenAICompatibleBackend(config, transport=transport)
    if config.provider == "anthropic":
        return AnthropicNativeBackend(config, transport=transport)
    if config.provider == "gemini":
        return GeminiNativeBackend(config, transport=transport)
    raise ValueError(f"不支持的云端供应商类型: {config.provider}")
