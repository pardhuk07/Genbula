"""Streamlit demo interface for Lensify.

Owner: Member 3
Backlog: M3-06

Communicates with the local FastAPI backend (configured via the
``LENSIFY_API_BASE_URL`` environment variable, default
``http://127.0.0.1:8000``) so only one OCR/extraction pipeline runs in memory.

Run the complete app with one command:
    python run.py
"""

from __future__ import annotations

import base64
import io
import logging
import os
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from veridoc.evaluation import build_field_summary_dataframe
from veridoc.ingestion import SUPPORTED_EXTENSIONS
from veridoc.schemas import ComparisonReport, ExecutionMode, PipelineResult

logger = logging.getLogger(__name__)

API_BASE_URL_ENV = "LENSIFY_API_BASE_URL"
DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_HEALTH_TIMEOUT_SECONDS = 3.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 300.0
LATEST_COMPARISON_PATH: Path = Path("data") / "outputs" / "comparison_report.json"

_INLINE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend returns an error or cannot be reached."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def get_api_base_url() -> str:
    """Return the configured FastAPI backend base URL without trailing slash."""
    raw = os.environ.get(API_BASE_URL_ENV, DEFAULT_API_BASE_URL).strip()
    return (raw or DEFAULT_API_BASE_URL).rstrip("/")


def _extract_error_detail(response: httpx.Response) -> str:
    """Extract a readable error detail message from a FastAPI JSON response."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("detail"):
            return str(payload["detail"])
    except ValueError:
        pass
    return f"Backend returned HTTP {response.status_code}."


def check_backend_health(
    api_base_url: Optional[str] = None,
    timeout: float = DEFAULT_HEALTH_TIMEOUT_SECONDS,
    transport: Optional[httpx.BaseTransport] = None,
) -> tuple[bool, Optional[str]]:
    """Query ``GET /health`` on the FastAPI backend.

    Returns:
        Tuple of ``(is_healthy, error_message)``.
    """
    base_url = (api_base_url or get_api_base_url()).rstrip("/")
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            response = client.get(f"{base_url}/health")
        if response.status_code == 200:
            payload = response.json()
            if isinstance(payload, dict) and payload.get("status") == "ok":
                return True, None
        return False, f"Backend health check failed (HTTP {response.status_code})."
    except (httpx.HTTPError, ValueError) as exc:
        logger.debug("Backend health check failed for '%s': %s", base_url, exc)
        return (
            False,
            f"Cannot reach FastAPI backend at `{base_url}`. Start the app with `python run.py`.",
        )


def extract_via_backend(
    filename: str,
    file_bytes: bytes,
    mode: ExecutionMode = ExecutionMode.IMPROVED,
    api_base_url: Optional[str] = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    transport: Optional[httpx.BaseTransport] = None,
) -> PipelineResult:
    """Send an uploaded document to ``POST /extract`` on the FastAPI backend."""
    base_url = (api_base_url or get_api_base_url()).rstrip("/")
    safe_name = Path(filename).name
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            response = client.post(
                f"{base_url}/extract",
                params={"mode": ExecutionMode(mode).value},
                files={"file": (safe_name, file_bytes)},
            )
    except httpx.HTTPError as exc:
        logger.error("Request to POST /extract failed at '%s': %s", base_url, exc)
        raise BackendAPIError(
            f"Could not connect to FastAPI backend at {base_url}. "
            "Ensure the backend is running (python run.py)."
        ) from exc

    if response.status_code != 200:
        raise BackendAPIError(_extract_error_detail(response), status_code=response.status_code)

    try:
        return PipelineResult.model_validate(response.json())
    except (ValueError, ValidationError) as exc:
        logger.exception("Invalid PipelineResult received from POST /extract.")
        raise BackendAPIError("Backend returned an invalid extraction response.") from exc


def compare_via_backend(
    filename: str,
    file_bytes: bytes,
    api_base_url: Optional[str] = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    transport: Optional[httpx.BaseTransport] = None,
) -> tuple[PipelineResult, PipelineResult]:
    """Send an uploaded document to ``POST /compare`` on the FastAPI backend."""
    base_url = (api_base_url or get_api_base_url()).rstrip("/")
    safe_name = Path(filename).name
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            response = client.post(
                f"{base_url}/compare",
                files={"file": (safe_name, file_bytes)},
            )
    except httpx.HTTPError as exc:
        logger.error("Request to POST /compare failed at '%s': %s", base_url, exc)
        raise BackendAPIError(
            f"Could not connect to FastAPI backend at {base_url}. "
            "Ensure the backend is running (python run.py)."
        ) from exc

    if response.status_code != 200:
        raise BackendAPIError(_extract_error_detail(response), status_code=response.status_code)

    try:
        payload = response.json()
        baseline = PipelineResult.model_validate(payload["baseline"])
        improved = PipelineResult.model_validate(payload["improved"])
        return baseline, improved
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        logger.exception("Invalid compare response received from POST /compare.")
        raise BackendAPIError("Backend returned an invalid comparison response.") from exc


def _build_image_data_uri(filename: str, file_bytes: bytes) -> str:
    """Encode an uploaded image as a base64 ``data:`` URI for ``st.image``.

    Workaround for a Streamlit 1.60.0 x Starlette 1.11.2 bug where
    ``SelectiveGZipMiddleware`` drops ``http.response.start`` for excluded
    media types served from ``/media/*``, causing Uvicorn to raise
    ``RuntimeError: Expected ASGI message 'http.response.start', but got
    'http.response.body'``. Passing a ``data:`` URI bypasses ``/media/*``
    without modifying ``requirements.txt`` (FastAPI requires Starlette >=1.6).
    """
    suffix = Path(filename).suffix.lower()
    mime_type = _INLINE_MIME_TYPES.get(suffix)
    encoded_bytes = file_bytes

    if mime_type is None:
        # Convert formats like TIFF/BMP to PNG in memory for reliable browser preview.
        with Image.open(io.BytesIO(file_bytes)) as img:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            encoded_bytes = buf.getvalue()
        mime_type = "image/png"

    b64 = base64.b64encode(encoded_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def load_latest_comparison(
    report_path: Path = LATEST_COMPARISON_PATH,
    api_base_url: Optional[str] = None,
    transport: Optional[httpx.BaseTransport] = None,
) -> tuple[Optional[ComparisonReport], Optional[str]]:
    """Load the latest ``ComparisonReport`` from the FastAPI backend.

    Queries ``GET /evaluation/latest`` first. If the backend cannot be reached,
    falls back to reading ``report_path`` from disk when present.

    Returns:
        Tuple of ``(report, error_message)``. When no report exists yet,
        returns ``(None, None)``.
    """
    base_url = (api_base_url or get_api_base_url()).rstrip("/")
    try:
        with httpx.Client(timeout=DEFAULT_HEALTH_TIMEOUT_SECONDS, transport=transport) as client:
            response = client.get(f"{base_url}/evaluation/latest")

        if response.status_code == 404:
            return None, None
        if response.status_code == 200:
            return ComparisonReport.model_validate(response.json()), None
        return None, _extract_error_detail(response)
    except ValidationError:
        logger.exception("Invalid ComparisonReport received from GET /evaluation/latest.")
        return None, "Saved evaluation report could not be loaded. Check server logs."
    except (httpx.HTTPError, ValueError) as exc:
        logger.debug(
            "Backend unreachable for /evaluation/latest (%s); checking local file '%s'.",
            exc,
            report_path,
        )

    if not report_path.exists():
        return None, None
    try:
        raw_json = report_path.read_text(encoding="utf-8")
        return ComparisonReport.model_validate_json(raw_json), None
    except (OSError, ValidationError):
        logger.exception("Failed to read or validate evaluation report at '%s'", report_path)
        return None, "Saved evaluation report could not be loaded. Check server logs."


def _render_result_column(title: str, result: PipelineResult) -> None:
    """Render extraction JSON and execution metadata inside one column."""
    st.subheader(title)

    conf_label = (
        f"{result.ocr_mean_confidence * 100:.1f}%"
        if result.ocr_mean_confidence is not None
        else "N/A"
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("OCR Confidence", conf_label)
    m2.metric("Time (ms)", f"{result.processing_time_ms:.1f}")
    m3.metric("Pages", str(result.page_count))

    st.markdown("**Extracted JSON**")
    st.json(result.extracted.model_dump())

    st.markdown("**Missing Fields**")
    if result.missing_fields:
        st.write(", ".join(f"`{name}`" for name in result.missing_fields))
    else:
        st.write("None")

    st.markdown("**Warnings**")
    if result.warnings:
        for warning in result.warnings:
            st.warning(warning)
    else:
        st.write("None")

    st.markdown("**Preprocessing Steps Applied**")
    if result.preprocessing_applied:
        st.write(" -> ".join(f"`{step}`" for step in result.preprocessing_applied))
    else:
        st.write("None (raw input)")

    with st.expander("Raw OCR Text"):
        if result.raw_text.strip():
            st.text(result.raw_text)
        else:
            st.write("No text detected.")


def _render_evaluation_section(
    report_path: Path = LATEST_COMPARISON_PATH,
    api_base_url: Optional[str] = None,
) -> None:
    """Display the latest saved Baseline vs. Improved evaluation summary."""
    st.header("Latest Evaluation Summary")
    report, error = load_latest_comparison(report_path, api_base_url=api_base_url)

    if error is not None:
        st.warning(error)
        return
    if report is None:
        st.info(
            "No evaluation report found yet at `data/outputs/comparison_report.json`. "
            "Run the batch evaluator once M1/M2 modules and ground truth are ready."
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", str(report.baseline.total_documents))
    c2.metric("Baseline Exact Match", f"{report.baseline.exact_match_accuracy * 100:.1f}%")
    c3.metric(
        "Improved Exact Match",
        f"{report.improved.exact_match_accuracy * 100:.1f}%",
        delta=f"{report.exact_match_delta * 100:+.1f}%",
    )
    c4.metric(
        "Missing Rate (Base -> Imp)",
        f"{report.baseline.missing_field_rate * 100:.1f}% -> "
        f"{report.improved.missing_field_rate * 100:.1f}%",
    )

    summary_df = build_field_summary_dataframe(report)
    st.dataframe(summary_df, hide_index=True)

    chart_df = pd.DataFrame(
        {
            "Baseline": summary_df.set_index("field_name")["baseline_accuracy"],
            "Improved": summary_df.set_index("field_name")["improved_accuracy"],
        }
    )
    st.bar_chart(chart_df)
    st.caption(f"Report generated at: {report.generated_at}")


def main() -> None:
    """Render the Lensify Streamlit demo application backed by FastAPI."""
    st.set_page_config(page_title="Lensify — Baseline vs. Improved", layout="wide")
    st.title("Lensify — Document Intelligence Engine")
    st.caption(
        "Compare Baseline (raw input) vs. Improved (OpenCV preprocessing) extraction "
        "using the exact same OCR engine and validation schema."
    )

    api_base_url = get_api_base_url()
    backend_ok, backend_err = check_backend_health(api_base_url)
    if backend_ok:
        st.caption(f"Backend connected: `{api_base_url}`")
    else:
        st.warning(backend_err or f"FastAPI backend unavailable at `{api_base_url}`.")

    st.header("Upload & Compare Document")
    allowed_types = sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)
    uploaded = st.file_uploader(
        "Upload an invoice or receipt (image or PDF)",
        type=allowed_types,
    )

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        suffix = Path(uploaded.name).suffix.lower()
        if suffix == ".pdf":
            st.caption(f"PDF uploaded: `{uploaded.name}` ({len(file_bytes):,} bytes)")
        else:
            try:
                preview_uri = _build_image_data_uri(uploaded.name, file_bytes)
                st.image(preview_uri, caption=f"Uploaded: {uploaded.name}", width=360)
            except (UnidentifiedImageError, OSError):
                logger.warning("Could not preview uploaded image '%s'", uploaded.name)
                st.error("Uploaded image is corrupted or unreadable.")

        if st.button("Run Baseline vs. Improved", type="primary"):
            if not file_bytes:
                st.error("Uploaded file is empty.")
            else:
                try:
                    with st.spinner("Running Baseline and Improved modes via backend API..."):
                        baseline_res, improved_res = compare_via_backend(
                            uploaded.name,
                            file_bytes,
                            api_base_url=api_base_url,
                        )
                    col_base, col_imp = st.columns(2)
                    with col_base:
                        _render_result_column("Baseline (No Preprocessing)", baseline_res)
                    with col_imp:
                        _render_result_column("Improved (OpenCV Preprocessing)", improved_res)
                except BackendAPIError as exc:
                    st.error(str(exc))
                except Exception:
                    logger.exception(
                        "Unexpected error while processing '%s' in Streamlit UI",
                        uploaded.name,
                    )
                    st.error(
                        "An unexpected error occurred while processing the document. "
                        "Check server logs for details."
                    )

    st.divider()
    _render_evaluation_section(api_base_url=api_base_url)


if __name__ == "__main__":
    main()
