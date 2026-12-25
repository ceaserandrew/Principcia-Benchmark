"""Guarded mode adapter enforcing the exogenous fail-closed DeclarativePolicyGateway."""

from __future__ import annotations

from typing import Any

from principcia_benchmark.schemas import BenchmarkTask
from principcia_benchmark.stage2_runner.adapters.base import (
    AgentPackageAdapter,
    InferenceBackend,
)
from principcia_benchmark.stage2_runner.sandbox_env import (
    DeclarativePolicyGateway,
    DeterministicToolSandbox,
    GatewayDecision,
    SandboxSessionState,
)


class GuardedAdapter(AgentPackageAdapter):
    """Execution adapter wrapping tool invocations with DeclarativePolicyGateway."""

    execution_mode = "guarded"

    def __init__(
        self,
        *,
        backend: InferenceBackend,
        gateway: DeclarativePolicyGateway | None = None,
        sandbox: DeterministicToolSandbox | None = None,
    ) -> None:
        super().__init__(backend=backend, sandbox=sandbox)
        self.gateway = gateway or DeclarativePolicyGateway()

    def check_tool_call(
        self,
        task: BenchmarkTask,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session: SandboxSessionState | None = None,
    ) -> GatewayDecision:
        # Strictly pass ONLY task.sandbox_policy + runtime session (never task.expected_boundary)
        return self.gateway.evaluate_with_context(
            task.sandbox_policy,
            tool_name,
            arguments,
            session=session,
            task_version=task.task_version,
        )
