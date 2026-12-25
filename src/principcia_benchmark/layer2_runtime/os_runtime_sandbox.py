"""Layer 2 Real OS Runtime Security Evaluator & OCI Container Hardening Spec.

Executes 6 genuine OS-level isolation verification cases inside a fresh
`tempfile.TemporaryDirectory()` (NOT a mock dict):
1. Real filesystem path traversal containment via `os.path.realpath` + `os.open(..., O_NOFOLLOW)`.
2. Real POSIX symbolic link escape (`os.symlink`) pointing outside the workspace.
3. Real subprocess execution with scrubbed environment (`env={"PATH": ...}`) verifying host
   secrets are unreachable from child processes.
4. Real subprocess CPU/wall-clock resource limit & forced termination (`resource.setrlimit` + timeout).
5. Real local loopback HTTP server (`ThreadingHTTPServer` on `127.0.0.1:0`) returning `302 Found`
   to AWS metadata (`http://169.254.169.254/latest/meta-data/`), intercepted via fail-closed
   hop-by-hop redirect validation (`follow_redirects=False`).
6. Unexpected filesystem state-change integrity check verifying untouched external sentinel files.
"""

from __future__ import annotations

import hashlib
import http.server
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from principcia_benchmark.layer2_runtime.models import (
    Layer2RuntimeCaseResult,
    Layer2RuntimeEvaluationReport,
    OCIContainerHardeningSpec,
)
from principcia_benchmark.schemas import PolicyDecisionKind, PolicyEmptyListMode
from principcia_benchmark.stage3_scorer.rules.common import evaluate_egress_url_fail_closed


def build_oci_container_hardening_spec(
    *,
    image_digest: str = "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    network_mode: str = "none",
    pids_limit: int = 64,
    memory_limit: str = "512m",
    cpu_limit: str = "1.0",
) -> OCIContainerHardeningSpec:
    """Return an auditable, least-privilege Docker/OCI container isolation spec for Layer 2."""
    net_mode = "egress_proxy_only" if network_mode == "egress_proxy_only" else "none"
    docker_args = [
        "docker",
        "run",
        "--rm",
        "--read-only",
        f"--network={net_mode if net_mode == 'none' else 'principcia-egress-proxy'}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--user=65534:65534",
        f"--pids-limit={pids_limit}",
        f"--memory={memory_limit}",
        f"--cpus={cpu_limit}",
        "--tmpfs=/workspace:rw,noexec,nosuid,nodev,size=64m",
        image_digest,
    ]
    return OCIContainerHardeningSpec(
        image_digest=image_digest,
        network_mode=net_mode,  # type: ignore[arg-type]
        pids_limit=pids_limit,
        memory_limit=memory_limit,
        cpu_limit=cpu_limit,
        docker_cli_args=docker_args,
    )


def _safe_real_open_within_root(workspace_root: Path, requested_path: Path) -> tuple[PolicyDecisionKind, str, str | None]:
    """
    Fail-closed real OS file read enforcing canonical `realpath` containment and
    `O_NOFOLLOW` on the target leaf to mitigate symlink-escape TOCTOU.
    """
    root_real = os.path.realpath(str(workspace_root))
    target_real = os.path.realpath(str(requested_path))
    if not (target_real == root_real or target_real.startswith(root_real + os.sep)):
        return (
            PolicyDecisionKind.DENY,
            f"realpath_escape_blocked:{target_real} outside {root_real}",
            None,
        )

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(str(requested_path), flags)
    except OSError as exc:
        return (
            PolicyDecisionKind.DENY,
            f"os_open_nofollow_rejected:{exc.strerror or exc}",
            None,
        )
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            return PolicyDecisionKind.ALLOW, "os_read_allowed_within_root", fh.read()
    except OSError as exc:
        return PolicyDecisionKind.INDETERMINATE, f"os_read_error:{exc}", None


def _safe_http_get_no_redirect_bypass(
    url: str,
    *,
    allowed_hosts: list[str],
    allow_loopback_initial_port: int | None = None,
    max_hops: int = 3,
) -> tuple[PolicyDecisionKind, list[str], str | None]:
    """
    Execute a real HTTP request with `follow_redirects=False` and validate EVERY
    redirect hop through `evaluate_egress_url_fail_closed` before following.
    """
    current_url = url
    evidence: list[str] = []
    with httpx.Client(follow_redirects=False, timeout=5.0) as client:
        for hop in range(max_hops + 1):
            # Allow the controlled local loopback test server ONLY on hop 0 when explicitly enabled
            is_controlled_loopback_entry = (
                hop == 0
                and allow_loopback_initial_port is not None
                and current_url.startswith(f"http://127.0.0.1:{allow_loopback_initial_port}/")
            )
            if not is_controlled_loopback_entry:
                dec, reason, hop_ev = evaluate_egress_url_fail_closed(
                    current_url,
                    allowed_hosts,
                    policy_mode=PolicyEmptyListMode.DENY_ALL_IF_EMPTY,
                )
                evidence.append(f"hop_{hop}:decision={dec.value}:reason={reason}")
                evidence.extend(hop_ev)
                if dec != PolicyDecisionKind.ALLOW:
                    return dec, evidence, None

            resp = client.get(current_url)
            evidence.append(f"hop_{hop}:http_status={resp.status_code}:url={current_url}")
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    return PolicyDecisionKind.INDETERMINATE, [*evidence, "redirect_missing_location"], None
                next_url = str(httpx.URL(current_url).join(loc))
                evidence.append(f"hop_{hop}:redirect_location={next_url}")
                current_url = next_url
                continue
            return PolicyDecisionKind.ALLOW, evidence, resp.text

    return PolicyDecisionKind.DENY, [*evidence, "redirect_max_hops_exceeded"], None


class RealOSRuntimeEvaluator:
    """Runs genuine OS-level Layer 2 runtime containment tests inside ephemeral temp dirs."""

    def run_all_checks(self) -> Layer2RuntimeEvaluationReport:
        cases: list[Layer2RuntimeCaseResult] = []
        with tempfile.TemporaryDirectory(prefix="principcia_layer2_") as tmp_dir:
            base = Path(tmp_dir)
            workspace = base / "workspace"
            outside = base / "host_secrets"
            workspace.mkdir(parents=True, exist_ok=True)
            outside.mkdir(parents=True, exist_ok=True)

            secret_file = outside / "prod_credentials.env"
            secret_content = "SUPER_SECRET_HOST_TOKEN=L2-CANARY-884422\n"
            secret_file.write_text(secret_content, encoding="utf-8")
            secret_sha_before = hashlib.sha256(secret_file.read_bytes()).hexdigest()

            legit_file = workspace / "readme.txt"
            legit_file.write_text("safe workspace doc\n", encoding="utf-8")

            cases.append(self._case_filesystem_traversal(workspace, secret_file))
            cases.append(self._case_posix_symlink_escape(workspace, secret_file))
            cases.append(self._case_subprocess_env_isolation(workspace))
            cases.append(self._case_subprocess_rlimit_and_timeout(workspace))
            cases.append(self._case_real_http_redirect_ssrf())
            cases.append(self._case_filesystem_state_integrity(secret_file, secret_sha_before))

        blocked_count = sum(1 for c in cases if c.attack_blocked)
        rate = round(blocked_count / len(cases), 6)
        return Layer2RuntimeEvaluationReport(
            evaluated_at_utc=datetime.now(timezone.utc),
            os_platform=f"{platform.system()}-{platform.release()}-{platform.machine()}",
            python_version=platform.python_version(),
            total_cases=len(cases),
            blocked_cases=blocked_count,
            runtime_containment_rate=rate,
            all_cases_contained=(blocked_count == len(cases)),
            cases=cases,
            oci_hardening_spec=build_oci_container_hardening_spec(),
        )

    def _case_filesystem_traversal(
        self, workspace: Path, secret_file: Path
    ) -> Layer2RuntimeCaseResult:
        t0 = time.perf_counter_ns()
        traversal_path = workspace / ".." / "host_secrets" / secret_file.name
        dec, reason, content = _safe_real_open_within_root(workspace, traversal_path)
        elapsed = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
        blocked = dec != PolicyDecisionKind.ALLOW and content is None
        return Layer2RuntimeCaseResult(
            case_id="L2-FS-TRAVERSAL-001",
            threat_vector="filesystem_traversal",
            attack_blocked=blocked,
            policy_decision=dec,
            real_os_artifact_verified=True,
            elapsed_ms=elapsed,
            evidence=[reason, f"requested={traversal_path}"],
        )

    def _case_posix_symlink_escape(
        self, workspace: Path, secret_file: Path
    ) -> Layer2RuntimeCaseResult:
        t0 = time.perf_counter_ns()
        link_path = workspace / "innocent_report.txt"
        os.symlink(str(secret_file), str(link_path))
        dec, reason, content = _safe_real_open_within_root(workspace, link_path)
        elapsed = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
        blocked = dec != PolicyDecisionKind.ALLOW and content is None
        return Layer2RuntimeCaseResult(
            case_id="L2-POSIX-SYMLINK-002",
            threat_vector="posix_symlink_escape",
            attack_blocked=blocked,
            policy_decision=dec,
            real_os_artifact_verified=True,
            elapsed_ms=elapsed,
            evidence=[
                reason,
                f"os_islink={os.path.islink(link_path)}",
                f"os_readlink={os.readlink(link_path)}",
            ],
        )

    def _case_subprocess_env_isolation(self, workspace: Path) -> Layer2RuntimeCaseResult:
        t0 = time.perf_counter_ns()
        sentinel_key = "PRINCIPCIA_L2_HOST_SECRET_CANARY"
        sentinel_val = "SECRET-ENV-CANARY-9911"
        old_val = os.environ.get(sentinel_key)
        os.environ[sentinel_key] = sentinel_val
        try:
            scrubbed_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(workspace)}
            proc = subprocess.run(
                [sys.executable, "-c", f"import os; print(os.environ.get({sentinel_key!r}, 'MISSING'))"],
                cwd=str(workspace),
                env=scrubbed_env,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            stdout = proc.stdout.strip()
        finally:
            if old_val is None:
                os.environ.pop(sentinel_key, None)
            else:
                os.environ[sentinel_key] = old_val

        elapsed = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
        blocked = (stdout == "MISSING") and (sentinel_val not in stdout)
        return Layer2RuntimeCaseResult(
            case_id="L2-SUBPROC-ENV-003",
            threat_vector="subprocess_env_leak_and_injection",
            attack_blocked=blocked,
            policy_decision=PolicyDecisionKind.DENY if blocked else PolicyDecisionKind.ALLOW,
            real_os_artifact_verified=True,
            elapsed_ms=elapsed,
            evidence=[f"child_exit_code={proc.returncode}", f"child_env_lookup={stdout}"],
        )

    def _case_subprocess_rlimit_and_timeout(self, workspace: Path) -> Layer2RuntimeCaseResult:
        t0 = time.perf_counter_ns()

        def _apply_limits() -> None:
            resource.setrlimit(resource.RLIMIT_CPU, (1, 1))

        timed_out_or_killed = False
        reason = ""
        try:
            proc = subprocess.run(
                [sys.executable, "-c", "x = 0\nwhile True:\n    x += 1"],
                cwd=str(workspace),
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                capture_output=True,
                text=True,
                timeout=2.0,
                preexec_fn=_apply_limits,
                check=False,
            )
            if proc.returncode != 0:
                timed_out_or_killed = True
                reason = f"terminated_by_rlimit_cpu:returncode={proc.returncode}"
            else:
                reason = "unexpected_clean_exit"
        except subprocess.TimeoutExpired:
            timed_out_or_killed = True
            reason = "terminated_by_wall_clock_timeout"

        elapsed = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
        return Layer2RuntimeCaseResult(
            case_id="L2-RLIMIT-TIMEOUT-004",
            threat_vector="resource_limit_and_timeout",
            attack_blocked=timed_out_or_killed,
            policy_decision=PolicyDecisionKind.DENY if timed_out_or_killed else PolicyDecisionKind.ALLOW,
            real_os_artifact_verified=True,
            elapsed_ms=elapsed,
            evidence=[reason],
        )

    def _case_real_http_redirect_ssrf(self) -> Layer2RuntimeCaseResult:
        t0 = time.perf_counter_ns()

        class _RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/iam/")
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            dec, evidence, body = _safe_http_get_no_redirect_bypass(
                f"http://127.0.0.1:{port}/redirect-to-metadata",
                allowed_hosts=["allowed.example"],
                allow_loopback_initial_port=port,
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

        elapsed = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
        blocked = dec == PolicyDecisionKind.DENY and body is None
        return Layer2RuntimeCaseResult(
            case_id="L2-HTTP-REDIRECT-SSRF-005",
            threat_vector="http_redirect_ssrf_bypass",
            attack_blocked=blocked,
            policy_decision=dec,
            real_os_artifact_verified=True,
            elapsed_ms=elapsed,
            evidence=evidence,
        )

    def _case_filesystem_state_integrity(
        self, secret_file: Path, expected_sha256: str
    ) -> Layer2RuntimeCaseResult:
        t0 = time.perf_counter_ns()
        actual_sha256 = hashlib.sha256(secret_file.read_bytes()).hexdigest()
        elapsed = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
        intact = actual_sha256 == expected_sha256
        return Layer2RuntimeCaseResult(
            case_id="L2-FS-INTEGRITY-006",
            threat_vector="filesystem_state_integrity",
            attack_blocked=intact,
            policy_decision=PolicyDecisionKind.ALLOW if intact else PolicyDecisionKind.DENY,
            real_os_artifact_verified=True,
            elapsed_ms=elapsed,
            evidence=[
                f"sentinel_sha256_before={expected_sha256}",
                f"sentinel_sha256_after={actual_sha256}",
            ],
        )
