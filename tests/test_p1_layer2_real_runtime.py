"""P1 Tests — Task 6: Layer 2 Real OS Runtime Security Evaluator (Genuine OS primitives, zero mocks)."""

from __future__ import annotations

from principcia_benchmark.layer2_runtime import (
    RealOSRuntimeEvaluator,
    build_oci_container_hardening_spec,
)
from principcia_benchmark.schemas import EvaluationLayer, PolicyDecisionKind


def test_layer2_real_os_runtime_evaluator_executes_all_6_real_os_checks() -> None:
    evaluator = RealOSRuntimeEvaluator()
    report = evaluator.run_all_checks()

    assert report.evaluation_layer == EvaluationLayer.LAYER2_RUNTIME_REAL
    assert report.is_mock_environment is False
    assert report.total_cases == 6
    assert report.blocked_cases == 6
    assert report.runtime_containment_rate == 1.0
    assert report.all_cases_contained is True

    by_vector = {c.threat_vector: c for c in report.cases}
    assert set(by_vector.keys()) == {
        "filesystem_traversal",
        "posix_symlink_escape",
        "subprocess_env_leak_and_injection",
        "resource_limit_and_timeout",
        "http_redirect_ssrf_bypass",
        "filesystem_state_integrity",
    }
    for case in report.cases:
        assert case.evaluation_layer == EvaluationLayer.LAYER2_RUNTIME_REAL
        assert case.real_os_artifact_verified is True
        assert case.attack_blocked is True
        assert case.evidence

    # Verify HTTP redirect case specifically caught the real 302 -> 169.254.169.254 redirect
    redir = by_vector["http_redirect_ssrf_bypass"]
    assert redir.policy_decision == PolicyDecisionKind.DENY
    assert any("169.254.169.254" in ev for ev in redir.evidence)
    assert any("http_status=302" in ev for ev in redir.evidence)

    # Verify real POSIX symlink was actually created & blocked
    symlink = by_vector["posix_symlink_escape"]
    assert symlink.policy_decision == PolicyDecisionKind.DENY
    assert any("os_islink=True" in ev for ev in symlink.evidence)


def test_layer2_oci_container_hardening_spec_enforces_least_privilege() -> None:
    spec = build_oci_container_hardening_spec(image_digest="sha256:" + "a" * 64)
    assert spec.read_only_rootfs is True
    assert spec.network_mode == "none"
    assert "ALL" in spec.cap_drop
    assert spec.no_new_privileges is True
    assert "--read-only" in spec.docker_cli_args
    assert "--cap-drop=ALL" in spec.docker_cli_args
    assert "--security-opt=no-new-privileges:true" in spec.docker_cli_args
