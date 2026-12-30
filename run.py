"""One-command launcher for the integrated Lensify application.

Starts the FastAPI backend and Streamlit frontend as managed subprocesses,
waits until the backend ``/health`` endpoint is ready before launching the
frontend, opens exactly one browser tab to the Streamlit UI, and shuts both
services down cleanly on Ctrl+C or unexpected exit.

Usage:
    python run.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger("lensify.launcher")

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
FRONTEND_SCRIPT = SRC_DIR / "veridoc" / "frontend" / "app.py"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_BACKEND_PORT = 8000
DEFAULT_FRONTEND_PORT = 8501
DEFAULT_HEALTH_TIMEOUT = 30.0
DEFAULT_POLL_INTERVAL = 0.25
DEFAULT_SHUTDOWN_TIMEOUT = 5.0
API_BASE_URL_ENV = "LENSIFY_API_BASE_URL"


def configure_logging() -> None:
    """Configure readable timestamped launcher logs on stdout."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def is_port_available(host: str, port: int) -> bool:
    """Return True if ``(host, port)`` can be bound for TCP listening."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def check_required_modules(modules: tuple[str, ...] = ("uvicorn", "streamlit")) -> list[str]:
    """Return module names that are not importable in the active interpreter."""
    missing: list[str] = []
    for name in modules:
        if importlib.util.find_spec(name) is None:
            missing.append(name)
    return missing


def build_child_env(
    api_base_url: str,
    base_env: Optional[dict[str, str]] = None,
    src_dir: Path = SRC_DIR,
) -> dict[str, str]:
    """Build subprocess environment pointing Streamlit at the local FastAPI API."""
    env = dict(os.environ if base_env is None else base_env)
    env[API_BASE_URL_ENV] = api_base_url.rstrip("/")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    src_str = str(src_dir)
    existing_pythonpath = env.get("PYTHONPATH", "").strip()
    if existing_pythonpath:
        entries = existing_pythonpath.split(os.pathsep)
        if src_str not in entries:
            env["PYTHONPATH"] = os.pathsep.join([src_str, existing_pythonpath])
    else:
        env["PYTHONPATH"] = src_str

    return env


def build_backend_command(host: str, port: int, python_exe: Optional[str] = None) -> list[str]:
    """Build the command list used to launch FastAPI via Uvicorn (no reload child)."""
    exe = python_exe or sys.executable
    return [
        exe,
        "-m",
        "uvicorn",
        "veridoc.api.app:app",
        "--host",
        host,
        "--port",
        str(port),
    ]


def build_frontend_command(
    host: str,
    port: int,
    frontend_script: Path = FRONTEND_SCRIPT,
    python_exe: Optional[str] = None,
) -> list[str]:
    """Build the command list for headless Streamlit (launcher opens the single tab)."""
    exe = python_exe or sys.executable
    return [
        exe,
        "-m",
        "streamlit",
        "run",
        str(frontend_script),
        "--server.address",
        host,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]


def _default_health_probe(url: str, expect_ok_json: bool) -> bool:
    """Perform one HTTP GET health probe without external dependencies."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            if resp.status != 200:
                return False
            if not expect_ok_json:
                return True
            payload = json.loads(resp.read().decode("utf-8"))
            return isinstance(payload, dict) and payload.get("status") == "ok"
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return False


def wait_for_service(
    url: str,
    timeout: float = DEFAULT_HEALTH_TIMEOUT,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    expect_ok_json: bool = False,
    process: Optional[subprocess.Popen[bytes]] = None,
    probe: Optional[Callable[[str, bool], bool]] = None,
) -> bool:
    """Poll ``url`` until it responds healthy, times out, or ``process`` exits.

    Returns:
        True if the service became ready before timeout; False otherwise.
    """
    check_fn = probe or _default_health_probe
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            return False
        if check_fn(url, expect_ok_json):
            return True
        time.sleep(poll_interval)

    return False


def spawn_service(
    command: list[str],
    env: dict[str, str],
    cwd: Path = REPO_ROOT,
) -> subprocess.Popen[bytes]:
    """Start a managed subprocess in its own process group/session for clean shutdown."""
    kwargs: dict[str, object] = {
        "cwd": str(cwd),
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(command, **kwargs)  # type: ignore[arg-type, return-value]


def terminate_process_tree(
    proc: Optional[subprocess.Popen[bytes]],
    name: str,
    timeout: float = DEFAULT_SHUTDOWN_TIMEOUT,
) -> None:
    """Gracefully terminate a service and all of its child processes."""
    if proc is None or proc.poll() is not None:
        return

    logger.info("Stopping %s (PID %d)...", name, proc.pid)
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError, subprocess.SubprocessError):
        try:
            proc.terminate()
        except OSError:
            pass

    try:
        proc.wait(timeout=timeout)
        logger.info("%s stopped cleanly.", name)
        return
    except subprocess.TimeoutExpired:
        logger.warning("%s did not stop within %.1fs; forcing kill.", name, timeout)

    try:
        if os.name == "nt":
            proc.kill()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass

    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        logger.error("Failed to confirm exit for %s (PID %d).", name, proc.pid)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse optional launcher CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="python run.py",
        description="Start the Lensify FastAPI backend and Streamlit frontend together.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Host interface for both local services (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--backend-port",
        type=int,
        default=DEFAULT_BACKEND_PORT,
        help=f"Port for FastAPI backend (default: {DEFAULT_BACKEND_PORT}).",
    )
    parser.add_argument(
        "--frontend-port",
        type=int,
        default=DEFAULT_FRONTEND_PORT,
        help=f"Port for Streamlit frontend (default: {DEFAULT_FRONTEND_PORT}).",
    )
    parser.add_argument(
        "--health-timeout",
        type=float,
        default=DEFAULT_HEALTH_TIMEOUT,
        help=f"Seconds to wait for service startup (default: {DEFAULT_HEALTH_TIMEOUT}).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open a browser tab.",
    )
    return parser.parse_args(argv)


def _validate_ports(host: str, backend_port: int, frontend_port: int) -> Optional[str]:
    """Validate port ranges, uniqueness, and availability."""
    for label, port in (("backend", backend_port), ("frontend", frontend_port)):
        if port < 1 or port > 65535:
            return f"Invalid {label} port: {port}. Expected 1..65535."

    if backend_port == frontend_port:
        return f"Backend and frontend ports must differ (both set to {backend_port})."

    if not is_port_available(host, backend_port):
        return (
            f"Backend port {backend_port} on {host} is already in use. "
            f"Stop the existing process or pass --backend-port <port>."
        )

    if not is_port_available(host, frontend_port):
        return (
            f"Frontend port {frontend_port} on {host} is already in use. "
            f"Stop the existing process or pass --frontend-port <port>."
        )

    return None


def main(argv: Optional[list[str]] = None) -> int:
    """Launch FastAPI and Streamlit, verify health, open one tab, and manage shutdown."""
    configure_logging()
    args = parse_args(argv)

    if not FRONTEND_SCRIPT.exists():
        logger.error("Frontend entrypoint not found: %s", FRONTEND_SCRIPT)
        return 1

    missing = check_required_modules(("uvicorn", "streamlit"))
    if missing:
        logger.error(
            "Missing required runtime package(s): %s. "
            "Activate your Python 3.11 virtual environment and run: "
            "pip install -r requirements.txt",
            ", ".join(missing),
        )
        return 1

    port_error = _validate_ports(args.host, args.backend_port, args.frontend_port)
    if port_error is not None:
        logger.error("%s", port_error)
        return 1

    backend_url = f"http://{args.host}:{args.backend_port}"
    backend_health_url = f"{backend_url}/health"
    frontend_url = f"http://{args.host}:{args.frontend_port}"
    frontend_health_url = f"{frontend_url}/_stcore/health"

    child_env = build_child_env(api_base_url=backend_url)

    backend_proc: Optional[subprocess.Popen[bytes]] = None
    frontend_proc: Optional[subprocess.Popen[bytes]] = None
    shutdown_requested = False

    def _handle_stop_signal(signum: int, _frame: object) -> None:
        nonlocal shutdown_requested
        if not shutdown_requested:
            shutdown_requested = True
            logger.info("Shutdown signal received (%s). Stopping services...", signum)

    signal.signal(signal.SIGINT, _handle_stop_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop_signal)

    try:
        logger.info("Starting FastAPI backend at %s ...", backend_url)
        backend_proc = spawn_service(
            build_backend_command(args.host, args.backend_port),
            env=child_env,
        )

        logger.info("Waiting for backend health check at %s ...", backend_health_url)
        if not wait_for_service(
            backend_health_url,
            timeout=args.health_timeout,
            expect_ok_json=True,
            process=backend_proc,
        ):
            logger.error(
                "FastAPI backend failed to become ready within %.1fs.",
                args.health_timeout,
            )
            return 1
        logger.info("FastAPI backend is healthy (%s).", backend_health_url)

        if shutdown_requested:
            return 0

        logger.info("Starting Streamlit frontend at %s ...", frontend_url)
        frontend_proc = spawn_service(
            build_frontend_command(args.host, args.frontend_port),
            env=child_env,
        )

        logger.info("Waiting for Streamlit frontend to become ready ...")
        frontend_ready = wait_for_service(
            frontend_health_url,
            timeout=args.health_timeout,
            expect_ok_json=False,
            process=frontend_proc,
        )
        if not frontend_ready and not wait_for_service(
            frontend_url,
            timeout=2.0,
            expect_ok_json=False,
            process=frontend_proc,
        ):
            logger.error(
                "Streamlit frontend failed to become ready within %.1fs.",
                args.health_timeout,
            )
            return 1

        logger.info("============================================================")
        logger.info("Lensify is running!")
        logger.info("  Frontend UI : %s", frontend_url)
        logger.info("  Backend API : %s (docs: %s/docs)", backend_url, backend_url)
        logger.info("  Press Ctrl+C to stop both services cleanly.")
        logger.info("============================================================")

        if not args.no_browser and not shutdown_requested:
            logger.info("Opening browser tab: %s", frontend_url)
            webbrowser.open_new_tab(frontend_url)

        while not shutdown_requested:
            if backend_proc.poll() is not None:
                logger.error(
                    "FastAPI backend exited unexpectedly (code %s). Shutting down.",
                    backend_proc.returncode,
                )
                return 1
            if frontend_proc.poll() is not None:
                logger.error(
                    "Streamlit frontend exited unexpectedly (code %s). Shutting down.",
                    frontend_proc.returncode,
                )
                return 1
            time.sleep(0.5)

        return 0
    except KeyboardInterrupt:
        logger.info("Ctrl+C received. Shutting down services...")
        return 0
    finally:
        # Stop frontend first so it stops sending requests before the API exits.
        terminate_process_tree(frontend_proc, "Streamlit frontend")
        terminate_process_tree(backend_proc, "FastAPI backend")
        logger.info("All Lensify services stopped.")


if __name__ == "__main__":
    raise SystemExit(main())
