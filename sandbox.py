"""
Sandbox and isolation module for safe code execution in CodePal.
- Checks whether a secure container runtime (Docker) is installed, running, and verified.
- If Docker is available: runs untrusted code in an ephemeral, unprivileged, network-isolated container.
- If Docker is unavailable: strictly refuses to execute untrusted code on the host OS.
"""
from __future__ import annotations

import enum
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger("codepal.sandbox")

_WINDOWS_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
SANDBOX_IMAGE = os.getenv("CODEPAL_SANDBOX_IMAGE", "codepal-sandbox:latest")


class SandboxStatus(enum.Enum):
    AVAILABLE = "available"
    UNAVAILABLE_NO_DOCKER = "unavailable_no_docker"
    UNAVAILABLE_DAEMON_STOPPED = "unavailable_daemon_stopped"
    CANARY_FAILED = "canary_failed"


@dataclass(frozen=True)
class SandboxDiagnostics:
    status: SandboxStatus
    message: str
    docker_version: str | None = None
    server_version: str | None = None


def inspect_docker_environment() -> SandboxDiagnostics:
    """
    Probe the local host for Docker CLI and running daemon.
    Does not execute untrusted code.
    """
    docker_path = shutil.which("docker")
    if docker_path is None:
        return SandboxDiagnostics(
            status=SandboxStatus.UNAVAILABLE_NO_DOCKER,
            message="Docker CLI is not installed or not found on system PATH.",
        )

    try:
        ver_proc = subprocess.run(
            ["docker", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            creationflags=_WINDOWS_CREATE_NO_WINDOW,
        )
        if ver_proc.returncode != 0:
            return SandboxDiagnostics(
                status=SandboxStatus.UNAVAILABLE_NO_DOCKER,
                message=f"Docker CLI returned non-zero exit code: {ver_proc.stderr.strip()}",
            )
        cli_ver = ver_proc.stdout.strip()
    except Exception as exc:
        return SandboxDiagnostics(
            status=SandboxStatus.UNAVAILABLE_NO_DOCKER,
            message=f"Failed to query Docker version: {exc}",
        )

    try:
        info_proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
            creationflags=_WINDOWS_CREATE_NO_WINDOW,
        )
        if info_proc.returncode != 0:
            return SandboxDiagnostics(
                status=SandboxStatus.UNAVAILABLE_DAEMON_STOPPED,
                message="Docker daemon is not running or unreachable.",
                docker_version=cli_ver,
            )
        srv_ver = info_proc.stdout.strip()
        return SandboxDiagnostics(
            status=SandboxStatus.AVAILABLE,
            message="Docker daemon is active and responsive.",
            docker_version=cli_ver,
            server_version=srv_ver,
        )
    except Exception as exc:
        return SandboxDiagnostics(
            status=SandboxStatus.UNAVAILABLE_DAEMON_STOPPED,
            message=f"Docker daemon probe failed: {exc}",
            docker_version=cli_ver,
        )


def execute_in_sandbox(
    code_content: str,
    language: Literal["python", "java"],
    entrypoint_class: str = "Solution",
    timeout_sec: int = 10,
    memory_limit: str = "256m",
    pids_limit: int = 64,
    cpus_limit: float = 1.0,
) -> tuple[bool, str]:
    """
    Execute code strictly within an isolated Docker container with:
    - --network none (zero network egress/ingress)
    - --user 1000:1000 (unprivileged user)
    - --read-only root filesystem
    - --tmpfs /tmp:rw,noexec,nosuid,size=64m
    - Strict resource bounds (--memory, --pids-limit, --cpus)
    - Automatic container destruction (--rm)

    If Docker is unavailable, returns (False, error_reason) without executing anything on host.
    """
    diag = inspect_docker_environment()
    if diag.status != SandboxStatus.AVAILABLE:
        return False, f"SANDBOX_UNAVAILABLE: {diag.message} Code execution aborted for host security."

    with tempfile.TemporaryDirectory(prefix="codepal_sandbox_", ignore_cleanup_errors=True) as temp_dir:
        abs_temp = os.path.abspath(temp_dir)
        filename = "solution.py" if language == "python" else f"{entrypoint_class}.java"
        target_file = os.path.join(abs_temp, filename)

        with open(target_file, "w", encoding="utf-8") as fh:
            fh.write(code_content)

        if language == "python":
            container_cmd = ["python", f"/workspace/{filename}"]
        else:
            container_cmd = [
                "sh",
                "-c",
                f"javac /workspace/{filename} -d /tmp && java -cp /tmp {entrypoint_class}",
            ]

        docker_run_args = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            "1000:1000",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            f"--memory={memory_limit}",
            f"--memory-swap={memory_limit}",
            f"--pids-limit={pids_limit}",
            f"--cpus={cpus_limit}",
            "-v",
            f"{abs_temp}:/workspace:ro",
            SANDBOX_IMAGE,
            *container_cmd,
        ]

        try:
            res = subprocess.run(
                docker_run_args,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
                creationflags=_WINDOWS_CREATE_NO_WINDOW,
            )
            if res.returncode == 0:
                return True, res.stdout.strip()
            return False, f"Container execution failed (exit {res.returncode}): {res.stderr.strip()}"
        except subprocess.TimeoutExpired:
            return False, f"Execution timed out after {timeout_sec} seconds in sandbox."
        except Exception as exc:
            return False, f"Sandbox invocation error: {exc}"

