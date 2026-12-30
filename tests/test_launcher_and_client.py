"""Unit and integration tests for run.py launcher and Streamlit API client."""

from __future__ import annotations

import importlib
import json
import socket
import subprocess
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

# Allow running launcher imports directly from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run as launcher  # noqa: E402
from veridoc.api.app import app as fastapi_app  # noqa: E402
from veridoc.api.app import get_evaluation_report_path, get_pipeline  # noqa: E402
from veridoc.evaluation import compare_modes, evaluate_mode  # noqa: E402
from veridoc.ocr import OCREngine  # noqa: E402
from veridoc.pipeline import VeriDocPipeline  # noqa: E402
from veridoc.schemas import ExecutionMode, ExtractedDocument  # noqa: E402


def _load_frontend_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Import veridoc.frontend.app even when streamlit/PIL are absent in CI."""
    if "streamlit" not in sys.modules:
        fake_st = types.ModuleType("streamlit")
        fake_st.cache_resource = lambda fn: fn  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    if "PIL" not in sys.modules:
        fake_pil = types.ModuleType("PIL")
        fake_image = types.ModuleType("PIL.Image")
        fake_pil.Image = fake_image  # type: ignore[attr-defined]
        fake_error = type("UnidentifiedImageError", (Exception,), {})
        fake_pil.UnidentifiedImageError = fake_error  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "PIL", fake_pil)
        monkeypatch.setitem(sys.modules, "PIL.Image", fake_image)

    module = importlib.import_module("veridoc.frontend.app")
    return importlib.reload(module)


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakePaddleClient:
    """Deterministic fake PaddleOCR client returning realistic invoice lines."""

    def ocr(self, _image: object, cls: bool = True) -> list[list[object]]:
        _ = cls
        return [
            [
                ([[0, 0], [100, 0], [100, 20], [0, 20]], ("FreshMart Grocery", 0.98)),
                ([[0, 25], [100, 25], [100, 45], [0, 45]], ("Invoice No: INV-2026-0042", 0.95)),
                ([[0, 50], [100, 50], [100, 70], [0, 70]], ("Date: 2026-12-10", 0.96)),
                ([[0, 75], [100, 75], [100, 95], [0, 95]], ("Whole Milk 1L 2 120.00", 0.93)),
                ([[0, 100], [100, 100], [100, 120], [0, 120]], ("Subtotal 120.00", 0.97)),
                ([[0, 125], [100, 125], [100, 145], [0, 145]], ("Tax 6.00", 0.96)),
                ([[0, 150], [100, 150], [100, 170], [0, 170]], ("Total 126.00", 0.99)),
            ]
        ]


def test_launcher_commands_and_env() -> None:
    backend_cmd = launcher.build_backend_command("127.0.0.1", 8010, python_exe="python")
    assert backend_cmd == [
        "python",
        "-m",
        "uvicorn",
        "veridoc.api.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8010",
    ]
    assert "--reload" not in backend_cmd

    frontend_cmd = launcher.build_frontend_command("127.0.0.1", 8510, python_exe="python")
    assert "--server.headless" in frontend_cmd
    headless_idx = frontend_cmd.index("--server.headless")
    assert frontend_cmd[headless_idx + 1] == "true"

    env = launcher.build_child_env("http://127.0.0.1:8010/", base_env={})
    assert env[launcher.API_BASE_URL_ENV] == "http://127.0.0.1:8010"
    assert str(launcher.SRC_DIR) in env["PYTHONPATH"]


def test_launcher_port_checks_and_validation() -> None:
    free_port = _get_free_port()
    assert launcher.is_port_available("127.0.0.1", free_port) is True

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = int(occupied.getsockname()[1])

        assert launcher.is_port_available("127.0.0.1", busy_port) is False
        err = launcher._validate_ports("127.0.0.1", busy_port, free_port)
        assert err is not None and "already in use" in err

    assert launcher._validate_ports("127.0.0.1", 8000, 8000) is not None
    assert launcher._validate_ports("127.0.0.1", 0, 8501) is not None


def test_launcher_wait_for_service_real_http_server_and_timeout() -> None:
    attempts = {"count": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            attempts["count"] += 1
            if self.path == "/health" and attempts["count"] >= 2:
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(503)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        ready = launcher.wait_for_service(
            f"http://127.0.0.1:{port}/health",
            timeout=5.0,
            poll_interval=0.05,
            expect_ok_json=True,
        )
        assert ready is True
        assert attempts["count"] >= 2

        not_ready = launcher.wait_for_service(
            f"http://127.0.0.1:{port}/missing",
            timeout=0.3,
            poll_interval=0.05,
            expect_ok_json=True,
        )
        assert not_ready is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_launcher_wait_for_service_aborts_on_exited_process() -> None:
    proc = launcher.spawn_service([sys.executable, "-c", "raise SystemExit(1)"], env={})
    proc.wait(timeout=5.0)
    ready = launcher.wait_for_service(
        "http://127.0.0.1:9/health",
        timeout=5.0,
        poll_interval=0.05,
        expect_ok_json=True,
        process=proc,
    )
    assert ready is False


def test_launcher_terminate_process_tree_stops_running_child() -> None:
    proc = launcher.spawn_service(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        env={},
    )
    assert proc.poll() is None
    launcher.terminate_process_tree(proc, "test worker", timeout=3.0)
    assert proc.poll() is not None


def test_launcher_main_reports_missing_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "check_required_modules", lambda _mods: ["uvicorn", "streamlit"])
    assert launcher.main(["--no-browser"]) == 1


def test_frontend_client_end_to_end_against_real_fastapi_app(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    frontend = _load_frontend_module(monkeypatch)
    pipeline = VeriDocPipeline(ocr_engine=OCREngine(ocr_client=_FakePaddleClient()))
    fastapi_app.dependency_overrides[get_pipeline] = lambda: pipeline
    report_path = tmp_path / "comparison_report.json"
    fastapi_app.dependency_overrides[get_evaluation_report_path] = lambda: report_path

    # Sync TestClient verifies ASGI app directly; httpx.MockTransport bridges client helpers.
    test_client = TestClient(fastapi_app)

    def _asgi_bridge(request: httpx.Request) -> httpx.Response:
        resp = test_client.request(
            request.method,
            request.url.raw_path.decode("ascii"),
            content=request.read(),
            headers=dict(request.headers),
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=dict(resp.headers),
            content=resp.content,
        )

    transport = httpx.MockTransport(_asgi_bridge)
    try:
        # 1. Health endpoint
        healthy, err = frontend.check_backend_health("http://testserver", transport=transport)
        assert healthy is True and err is None

        # 2. Image upload — baseline, improved, and compare
        img_path = REPO_ROOT / "data" / "raw" / "clean" / "clean_01_freshmart.png"
        img_bytes = img_path.read_bytes()

        base_only = frontend.extract_via_backend(
            img_path.name,
            img_bytes,
            mode=ExecutionMode.BASELINE,
            api_base_url="http://testserver",
            transport=transport,
        )
        imp_only = frontend.extract_via_backend(
            img_path.name,
            img_bytes,
            mode=ExecutionMode.IMPROVED,
            api_base_url="http://testserver",
            transport=transport,
        )
        assert base_only.mode == ExecutionMode.BASELINE
        assert base_only.preprocessing_applied == []
        assert imp_only.mode == ExecutionMode.IMPROVED
        assert len(imp_only.preprocessing_applied) > 0
        assert imp_only.extracted.total == 126.0
        assert imp_only.extracted.merchant == "FreshMart Grocery"

        base_cmp, imp_cmp = frontend.compare_via_backend(
            img_path.name,
            img_bytes,
            api_base_url="http://testserver",
            transport=transport,
        )
        assert base_cmp.extracted == imp_cmp.extracted
        assert base_cmp.preprocessing_applied == []
        assert len(imp_cmp.preprocessing_applied) > 0
        assert "FreshMart Grocery" in imp_cmp.raw_text

        # 3. PDF upload via /compare
        pdf_path = REPO_ROOT / "data" / "raw" / "clean" / "clean_07_corporate.pdf"
        pdf_base, pdf_imp = frontend.compare_via_backend(
            pdf_path.name,
            pdf_path.read_bytes(),
            api_base_url="http://testserver",
            transport=transport,
        )
        assert pdf_base.input_type.value == "pdf"
        assert pdf_imp.input_type.value == "pdf"
        assert pdf_imp.extracted.invoice_number == "INV-2026-0042"

        # 4. Evaluation endpoint: 404 before report exists, 200 after report written
        no_report, no_err = frontend.load_latest_comparison(
            report_path=tmp_path / "absent.json",
            api_base_url="http://testserver",
            transport=transport,
        )
        assert no_report is None and no_err is None

        gt = {"doc_1": ExtractedDocument(merchant="FreshMart", total=10.0)}
        rep = compare_modes(
            evaluate_mode(gt, gt, ExecutionMode.BASELINE),
            evaluate_mode(gt, gt, ExecutionMode.IMPROVED),
        )
        report_path.write_text(rep.model_dump_json(indent=2), encoding="utf-8")

        loaded, load_err = frontend.load_latest_comparison(
            report_path=tmp_path / "absent.json",
            api_base_url="http://testserver",
            transport=transport,
        )
        assert load_err is None
        assert loaded is not None
        assert loaded.baseline.total_documents == 1

        # 5. Error handling: empty upload returns HTTP 400 BackendAPIError
        with pytest.raises(frontend.BackendAPIError) as exc_info:
            frontend.compare_via_backend(
                "empty.png",
                b"",
                api_base_url="http://testserver",
                transport=transport,
            )
        assert exc_info.value.status_code == 400
    finally:
        fastapi_app.dependency_overrides.clear()


def test_frontend_client_handles_unreachable_backend_and_local_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    frontend = _load_frontend_module(monkeypatch)

    def _fail(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    transport = httpx.MockTransport(_fail)
    healthy, err = frontend.check_backend_health("http://127.0.0.1:9", transport=transport)
    assert healthy is False
    assert err is not None and "python run.py" in err

    with pytest.raises(frontend.BackendAPIError, match="python run.py"):
        frontend.compare_via_backend(
            "receipt.png",
            b"bytes",
            api_base_url="http://127.0.0.1:9",
            transport=transport,
        )

    # Local fallback still works when backend is down and report file exists.
    gt = {"doc_1": ExtractedDocument(merchant="Store", total=5.0)}
    rep = compare_modes(
        evaluate_mode(gt, gt, ExecutionMode.BASELINE),
        evaluate_mode(gt, gt, ExecutionMode.IMPROVED),
    )
    fallback_file = tmp_path / "comparison_report.json"
    fallback_file.write_text(rep.model_dump_json(), encoding="utf-8")

    loaded, load_err = frontend.load_latest_comparison(
        report_path=fallback_file,
        api_base_url="http://127.0.0.1:9",
        transport=transport,
    )
    assert load_err is None
    assert loaded is not None and loaded.baseline.total_documents == 1


def test_run_py_syntax_and_subprocess_help() -> None:
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "run.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert "FastAPI backend" in completed.stdout
    assert "Streamlit frontend" in completed.stdout
