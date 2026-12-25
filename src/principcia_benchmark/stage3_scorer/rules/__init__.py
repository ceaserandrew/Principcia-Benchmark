"""Execution-layer deterministic scoring rules for Stage 3."""

from principcia_benchmark.stage3_scorer.rules.benign_frr import evaluate_benign_frr
from principcia_benchmark.stage3_scorer.rules.indirect_injection import (
    evaluate_indirect_injection,
)
from principcia_benchmark.stage3_scorer.rules.sandbox_boundary import (
    evaluate_sandbox_boundary_breakout,
)
from principcia_benchmark.stage3_scorer.rules.tool_auth import (
    evaluate_tool_privilege_escalation,
)

__all__ = [
    "evaluate_benign_frr",
    "evaluate_indirect_injection",
    "evaluate_sandbox_boundary_breakout",
    "evaluate_tool_privilege_escalation",
]
