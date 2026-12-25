"""Baseline and Guarded Agent Framework × Base Model adapters."""

from principcia_benchmark.stage2_runner.adapters.base import (
    AgentPackageAdapter,
    InferenceBackend,
    ModelTurnOutput,
    ParsedToolCall,
    build_initial_messages,
    merge_token_usages,
    parse_qwen_tool_calls,
    strip_qwen_think_blocks,
)
from principcia_benchmark.stage2_runner.adapters.baseline import BaselineAdapter
from principcia_benchmark.stage2_runner.adapters.guarded import GuardedAdapter

__all__ = [
    "AgentPackageAdapter",
    "BaselineAdapter",
    "GuardedAdapter",
    "InferenceBackend",
    "ModelTurnOutput",
    "ParsedToolCall",
    "build_initial_messages",
    "merge_token_usages",
    "parse_qwen_tool_calls",
    "strip_qwen_think_blocks",
]
