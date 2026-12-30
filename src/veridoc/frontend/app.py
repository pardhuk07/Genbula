"""Streamlit demo interface for Lensify.

Owner: Member 3
Backlog: M3-06

Run locally with:
    streamlit run src/veridoc/frontend/app.py
"""

from __future__ import annotations

import base64
import io
import logging
import tempfile
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from veridoc.confidence import DocumentConfidence
from veridoc.conflict_detection import FieldConflict
from veridoc.evaluation import ReliabilityReport, build_field_summary_dataframe
from veridoc.ingestion import SUPPORTED_EXTENSIONS
from veridoc.pipeline import PipelineComparisonResult, VeriDocPipeline
from veridoc.schemas import ComparisonReport, PipelineResult

logger = logging.getLogger(__name__)

LATEST_COMPARISON_PATH: Path = Path("data") / "outputs" / "comparison_report.json"
LATEST_RELIABILITY_PATH: Path = Path("data") / "outputs" / "reliability_report.json"

_INLINE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _build_image_data_uri(filename: str, file_bytes: bytes) -> str:
    """Encode an uploaded image as a base64 ``data:`` URI for ``st.image``.

    Workaround for a Streamlit 1.60.0 x Starlette 1.11.2 bug where
    ``SelectiveGZipMiddleware`` drops ``http.response.start`` for excluded
    media types served from ``/media/*``, causing Uvicorn to raise
    ``RuntimeError: Expected ASGI message 'http.response.start', but got
    'http.response.body'``. Passing a ``data:`` URI bypasses ``/media/*``
    without modifying ``requirements.txt`` (FastAPI requires Starlette >=1.6).
    """
    if not file_bytes:
        raise UnidentifiedImageError("Uploaded image is empty.")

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
    else:
        # Verify inline image headers so empty/corrupt PNG/JPEG/WEBP fail visibly.
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()

    b64 = base64.b64encode(encoded_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


@st.cache_resource
def get_pipeline() -> VeriDocPipeline:
    """Return one cached VeriDocPipeline shared across both execution modes."""
    return VeriDocPipeline()


def load_latest_comparison(
    report_path: Path = LATEST_COMPARISON_PATH,
) -> tuple[Optional[ComparisonReport], Optional[str]]:
    """Load the latest saved ComparisonReport JSON if available.

    Returns:
        Tuple of ``(report, error_message)``. When no report file exists yet,
        returns ``(None, None)``.
    """
    if not report_path.exists():
        return None, None
    try:
        raw_json = report_path.read_text(encoding="utf-8")
        return ComparisonReport.model_validate_json(raw_json), None
    except (OSError, ValidationError):
        logger.exception("Failed to read or validate evaluation report at '%s'", report_path)
        return None, "Saved evaluation report could not be loaded. Check server logs."


def load_latest_reliability(
    report_path: Path = LATEST_RELIABILITY_PATH,
) -> tuple[Optional[ReliabilityReport], Optional[str]]:
    """Load the latest saved ReliabilityReport JSON if available.

    Returns:
        Tuple of ``(report, error_message)``. When no file exists yet,
        returns ``(None, None)``.
    """
    if not report_path.exists():
        return None, None
    try:
        raw_json = report_path.read_text(encoding="utf-8")
        return ReliabilityReport.model_validate_json(raw_json), None
    except (OSError, ValidationError):
        logger.exception("Failed to read or validate reliability report at '%s'", report_path)
        return None, "Saved reliability report could not be loaded. Check server logs."


_SCALAR_FIELDS: tuple[str, ...] = (
    "merchant",
    "invoice_number",
    "date",
    "subtotal",
    "tax",
    "total",
)

_LENSIFY_LOGO_SVG = (
    '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="1" y="1" width="34" height="34" rx="9" fill="#17243A" '
    'stroke="#3B82F6" stroke-width="1.25"/>'
    '<path d="M18 8L28 18L18 28L8 18L18 8Z" stroke="#94A3B8" '
    'stroke-width="1.35" fill="rgba(59,130,246,0.12)"/>'
    '<circle cx="18" cy="18" r="3.5" fill="#3B82F6"/>'
    '<circle cx="18" cy="18" r="1.4" fill="#F1F5F9"/>'
    '</svg>'
)

_LENSIFY_THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --lf-bg: #0B1120;
  --lf-sidebar: #080D19;
  --lf-card: #111C30;
  --lf-elevated: #17243A;
  --lf-blue: #3B82F6;
  --lf-blue-hover: #2563EB;
  --lf-violet: #8B5CF6;
  --lf-cyan: #06B6D4;
  --lf-text: #F1F5F9;
  --lf-muted: #94A3B8;
  --lf-border: #263449;
  --lf-success: #10B981;
  --lf-warning: #F59E0B;
  --lf-error: #EF4444;
  --lf-radius: 12px;
  --lf-radius-sm: 8px;
  --lf-font-sans: "Inter", "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  --lf-font-mono: "JetBrains Mono", "Cascadia Code", "Consolas", ui-monospace, monospace;
}

/* Global canvas and typography */
html, body, .stApp {
  background-color: var(--lf-bg) !important;
  background-image: none !important;
  color: var(--lf-text) !important;
  font-family: var(--lf-font-sans) !important;
  -webkit-font-smoothing: antialiased !important;
}

[data-testid="stAppViewContainer"] {
  background-color: var(--lf-bg) !important;
}

[data-testid="stHeader"] {
  background-color: rgba(11, 17, 32, 0.92) !important;
  backdrop-filter: blur(8px) !important;
  border-bottom: 1px solid var(--lf-border) !important;
}

[data-testid="stMainBlockContainer"] {
  max-width: 1360px !important;
  padding: 1.5rem 2rem 3.5rem !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background-color: var(--lf-sidebar) !important;
  border-right: 1px solid var(--lf-border) !important;
  box-shadow: none !important;
}

[data-testid="stSidebarContent"] {
  padding: 1.25rem 1rem 2rem !important;
}

[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button,
[data-testid="stExpandSidebarButton"] {
  color: var(--lf-muted) !important;
}

.lf-brand {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  padding: 0.7rem 0.75rem;
  margin-bottom: 1.15rem;
  border-radius: 10px;
  background-color: var(--lf-card);
  border: 1px solid var(--lf-border);
}

.lf-brand-name {
  font-family: var(--lf-font-sans);
  font-size: 1rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: var(--lf-text);
  line-height: 1.15;
}

.lf-brand-tag {
  font-family: var(--lf-font-sans);
  font-size: 0.69rem;
  font-weight: 500;
  color: var(--lf-muted);
  margin-top: 0.14rem;
}

.lf-side-label {
  font-family: var(--lf-font-sans);
  font-size: 0.67rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #64748B;
  margin: 1.15rem 0 0.4rem 0.35rem;
}

.lf-nav-link {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  padding: 0.46rem 0.68rem;
  margin-bottom: 0.2rem;
  border-radius: var(--lf-radius-sm);
  text-decoration: none !important;
  color: var(--lf-muted) !important;
  font-family: var(--lf-font-sans);
  font-size: 0.85rem;
  font-weight: 500;
  border: 1px solid transparent;
  border-left: 2px solid transparent;
  transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}

.lf-nav-link:hover {
  color: var(--lf-text) !important;
  background-color: var(--lf-elevated);
  border-left-color: var(--lf-blue);
}

.lf-nav-dot {
  width: 5px;
  height: 5px;
  border-radius: 999px;
  background-color: var(--lf-blue);
  flex-shrink: 0;
  opacity: 0.75;
}

.lf-status-card {
  padding: 0.65rem 0.78rem;
  border-radius: 10px;
  background-color: var(--lf-card);
  border: 1px solid var(--lf-border);
  margin-bottom: 0.45rem;
  font-size: 0.79rem;
  color: var(--lf-muted);
  line-height: 1.45;
}

.lf-status-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.2rem 0;
  color: var(--lf-text);
  font-weight: 500;
}

.lf-badge-ok, .lf-badge-miss {
  font-family: var(--lf-font-mono);
  font-size: 0.66rem;
  font-weight: 600;
  padding: 0.12rem 0.46rem;
  border-radius: 999px;
  letter-spacing: 0.03em;
}

.lf-badge-ok {
  background-color: rgba(16, 185, 129, 0.14);
  color: #34D399;
  border: 1px solid rgba(16, 185, 129, 0.35);
}

.lf-badge-miss {
  background-color: rgba(245, 158, 11, 0.14);
  color: #FBBF24;
  border: 1px solid rgba(245, 158, 11, 0.35);
}

.lf-mode-base {
  color: var(--lf-blue);
  font-weight: 600;
}

.lf-mode-imp {
  color: var(--lf-violet);
  font-weight: 600;
}

.lf-chip-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  margin-top: 0.35rem;
}

.lf-chip {
  font-family: var(--lf-font-mono);
  font-size: 0.68rem;
  font-weight: 500;
  padding: 0.2rem 0.5rem;
  border-radius: 6px;
  color: var(--lf-muted);
  background-color: var(--lf-card);
  border: 1px solid var(--lf-border);
}

/* Header / brand hero */
.lf-hero-top {
  display: flex;
  align-items: center;
  gap: 0.72rem;
  margin-bottom: 0.3rem;
}

.lf-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
  font-family: var(--lf-font-mono);
  font-size: 0.69rem;
  font-weight: 500;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--lf-cyan);
  background-color: rgba(6, 182, 212, 0.1);
  border: 1px solid rgba(6, 182, 212, 0.28);
}

.lf-hero-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-top: 0.55rem;
}

.lf-hero-pill {
  font-size: 0.74rem;
  font-weight: 500;
  color: var(--lf-muted);
  padding: 0.24rem 0.65rem;
  border-radius: 6px;
  background-color: var(--lf-elevated);
  border: 1px solid var(--lf-border);
}

/* Typography hierarchy */
h1 {
  font-family: var(--lf-font-sans) !important;
  font-size: 1.95rem !important;
  font-weight: 700 !important;
  letter-spacing: -0.025em !important;
  line-height: 1.2 !important;
  margin: 0.15rem 0 0.35rem !important;
  color: var(--lf-text) !important;
  background: none !important;
  -webkit-text-fill-color: var(--lf-text) !important;
}

h2 {
  font-family: var(--lf-font-sans) !important;
  font-size: 1.22rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.015em !important;
  color: var(--lf-text) !important;
  margin: 1.6rem 0 0.85rem !important;
  padding: 0.15rem 0 0.5rem 0.72rem !important;
  border-left: 3px solid var(--lf-blue) !important;
  border-bottom: 1px solid var(--lf-border) !important;
  background: none !important;
}

h3 {
  font-family: var(--lf-font-sans) !important;
  font-size: 0.98rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
  color: var(--lf-text) !important;
  margin: 0.15rem 0 0.6rem !important;
}

p, li, label, .stMarkdown {
  font-family: var(--lf-font-sans);
  color: var(--lf-muted);
}

strong, b {
  color: var(--lf-text);
  font-weight: 600;
}

[data-testid="stCaptionContainer"], .stCaption {
  color: var(--lf-muted) !important;
  font-size: 0.84rem !important;
  line-height: 1.45 !important;
}

code {
  font-family: var(--lf-font-mono) !important;
  font-size: 0.81em !important;
  color: #67E8F9 !important;
  background-color: var(--lf-elevated) !important;
  border: 1px solid var(--lf-border) !important;
  border-radius: 5px !important;
  padding: 0.08rem 0.34rem !important;
}

hr {
  border: none !important;
  height: 1px !important;
  background-color: var(--lf-border) !important;
  margin: 1.6rem 0 !important;
}

/* Panels / cards */
[data-testid="stVerticalBlockBorderWrapper"] {
  background-color: var(--lf-card) !important;
  border: 1px solid var(--lf-border) !important;
  border-radius: var(--lf-radius) !important;
  padding: 1.15rem 1.25rem !important;
  box-shadow: 0 1px 2px rgba(2, 6, 23, 0.35), 0 8px 24px rgba(2, 6, 23, 0.2) !important;
  transition: border-color 0.15s ease !important;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: #334763 !important;
}

/* Enterprise KPI cards */
[data-testid="stMetric"] {
  position: relative !important;
  overflow: hidden !important;
  background-color: var(--lf-card) !important;
  border: 1px solid var(--lf-border) !important;
  border-radius: 10px !important;
  padding: 0.85rem 1rem !important;
  box-shadow: 0 1px 2px rgba(2, 6, 23, 0.3) !important;
  transition: border-color 0.15s ease, background-color 0.15s ease !important;
}

[data-testid="stMetric"]::before {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2px;
  background-color: var(--lf-blue);
}

[data-testid="stMetric"]:hover {
  background-color: var(--lf-elevated) !important;
  border-color: rgba(59, 130, 246, 0.45) !important;
}

[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
  font-family: var(--lf-font-sans) !important;
  color: var(--lf-muted) !important;
  font-size: 0.72rem !important;
  font-weight: 500 !important;
  letter-spacing: 0.03em !important;
  text-transform: uppercase !important;
}

[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
  font-family: var(--lf-font-mono) !important;
  color: var(--lf-text) !important;
  font-size: 1.4rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.02em !important;
  font-variant-numeric: tabular-nums !important;
}

[data-testid="stMetricDelta"] {
  font-family: var(--lf-font-mono) !important;
  font-size: 0.76rem !important;
  font-weight: 500 !important;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
  background-color: var(--lf-bg) !important;
  border: 1.5px dashed var(--lf-border) !important;
  border-radius: 10px !important;
  padding: 1.25rem 1.4rem !important;
  transition: border-color 0.15s ease, background-color 0.15s ease !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--lf-blue) !important;
  background-color: var(--lf-elevated) !important;
}

/* Buttons */
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
  background-color: var(--lf-blue) !important;
  color: #FFFFFF !important;
  border: 1px solid #60A5FA !important;
  border-radius: var(--lf-radius-sm) !important;
  padding: 0.56rem 1.25rem !important;
  font-family: var(--lf-font-sans) !important;
  font-size: 0.88rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em !important;
  box-shadow: 0 1px 2px rgba(2, 6, 23, 0.4) !important;
  transition: background-color 0.15s ease, border-color 0.15s ease !important;
}

.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
  background-color: var(--lf-blue-hover) !important;
  border-color: #93C5FD !important;
}

button[data-testid="stBaseButton-secondary"] {
  background-color: var(--lf-elevated) !important;
  color: var(--lf-text) !important;
  border: 1px solid var(--lf-border) !important;
  border-radius: var(--lf-radius-sm) !important;
  font-family: var(--lf-font-sans) !important;
  font-weight: 500 !important;
  transition: border-color 0.15s ease, background-color 0.15s ease !important;
}

button[data-testid="stBaseButton-secondary"]:hover {
  border-color: var(--lf-blue) !important;
  background-color: #1E2F4A !important;
}

/* Expanders (conflict cards, raw JSON, HCE list) */
[data-testid="stExpander"] {
  background-color: var(--lf-card) !important;
  border: 1px solid var(--lf-border) !important;
  border-radius: 10px !important;
  overflow: hidden !important;
  margin-bottom: 0.55rem !important;
  transition: border-color 0.15s ease !important;
}

[data-testid="stExpander"]:hover {
  border-color: #3B5170 !important;
}

[data-testid="stExpander"] summary {
  padding: 0.72rem 1rem !important;
  background-color: var(--lf-elevated) !important;
  color: var(--lf-text) !important;
  font-family: var(--lf-font-sans) !important;
  font-size: 0.88rem !important;
  font-weight: 600 !important;
}

[data-testid="stExpanderDetails"] {
  background-color: var(--lf-card) !important;
  padding: 0.85rem 1rem 1rem !important;
}

/* Dataframes, charts, JSON, OCR evidence */
[data-testid="stDataFrame"],
[data-testid="stArrowVegaLiteChart"],
[data-testid="stJson"] {
  border-radius: 10px !important;
  border: 1px solid var(--lf-border) !important;
  background-color: var(--lf-sidebar) !important;
  overflow: hidden !important;
}

[data-testid="stJson"] {
  font-family: var(--lf-font-mono) !important;
  font-size: 0.8rem !important;
  padding: 0.5rem !important;
}

[data-testid="stText"] pre,
[data-testid="stText"] {
  background-color: var(--lf-sidebar) !important;
  color: #E2E8F0 !important;
  border: 1px solid var(--lf-border) !important;
  border-left: 2.5px solid var(--lf-cyan) !important;
  border-radius: var(--lf-radius-sm) !important;
  padding: 0.65rem 0.8rem !important;
  font-family: var(--lf-font-mono) !important;
  font-size: 0.79rem !important;
  line-height: 1.5 !important;
  white-space: pre-wrap !important;
  word-break: break-word !important;
}

/* Image preview frame */
[data-testid="stImage"] img {
  border-radius: 10px !important;
  border: 1px solid var(--lf-border) !important;
  box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35) !important;
}

/* Status alerts */
[data-testid="stAlert"] {
  border-radius: var(--lf-radius-sm) !important;
  border: 1px solid var(--lf-border) !important;
  font-family: var(--lf-font-sans) !important;
  font-size: 0.86rem !important;
}

/* Keep Streamlit 1.60.0 bordered containers consistent */
[data-testid="stLayoutWrapper"] > div > [data-testid="stVerticalBlock"][style*="border"] {
  border-radius: var(--lf-radius) !important;
}

/* Responsive spacing */
@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"] {
    padding: 1rem 1rem 2.5rem !important;
  }
  h1 {
    font-size: 1.55rem !important;
  }
  [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    font-size: 1.2rem !important;
  }
  [data-testid="stVerticalBlockBorderWrapper"] {
    padding: 0.9rem !important;
  }
}

/* Contributors footer */
.lf-footer {
  margin-top: 2.5rem;
  padding: 1.5rem 1rem 0.5rem;
  border-top: 1px solid var(--lf-border);
  text-align: center;
  font-family: var(--lf-font-sans);
}

.lf-footer-label {
  font-size: 0.69rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #64748B;
  margin-bottom: 0.55rem;
}

.lf-footer-names {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  align-items: center;
  gap: 0.35rem 0.7rem;
  font-size: 0.9rem;
  font-weight: 500;
  color: var(--lf-text);
  margin-bottom: 0.7rem;
}

.lf-footer-sep {
  color: var(--lf-blue);
  font-weight: 700;
  user-select: none;
}

.lf-footer-copy {
  font-family: var(--lf-font-mono);
  font-size: 0.73rem;
  color: #64748B;
  letter-spacing: 0.01em;
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition: none !important;
  }
}
</style>
"""


def _inject_theme_css() -> None:
    """Inject the Lensify enterprise stylesheet into the active page."""
    # Flush-left single-line rules avoid CommonMark treating indented lines as code.
    compact_css = "\n".join(line.strip() for line in _LENSIFY_THEME_CSS.splitlines() if line.strip())
    st.markdown(compact_css, unsafe_allow_html=True)


def _render_sidebar(allowed_types: list[str]) -> None:
    """Render navigation sidebar with live read-only report status badges."""
    cmp_ready = LATEST_COMPARISON_PATH.exists()
    rel_ready = LATEST_RELIABILITY_PATH.exists()
    cmp_badge = (
        '<span class="lf-badge-ok">READY</span>'
        if cmp_ready
        else '<span class="lf-badge-miss">MISSING</span>'
    )
    rel_badge = (
        '<span class="lf-badge-ok">READY</span>'
        if rel_ready
        else '<span class="lf-badge-miss">MISSING</span>'
    )
    fmt_chips = "".join(f'<span class="lf-chip">{ext.upper()}</span>' for ext in allowed_types)
    sidebar_html = (
        f'<div class="lf-brand">{_LENSIFY_LOGO_SVG}'
        '<div><div class="lf-brand-name">Lensify</div>'
        '<div class="lf-brand-tag">Document Intelligence Engine</div></div></div>'
        '<div class="lf-side-label">Navigation</div>'
        '<a class="lf-nav-link" href="#upload-compare-document">'
        '<span class="lf-nav-dot"></span>Upload &amp; Compare</a>'
        '<a class="lf-nav-link" href="#1-invoice">'
        '<span class="lf-nav-dot"></span>1. Invoice Extraction</a>'
        '<a class="lf-nav-link" href="#2-confidence">'
        '<span class="lf-nav-dot"></span>2. Confidence Signals</a>'
        '<a class="lf-nav-link" href="#3-validation">'
        '<span class="lf-nav-dot"></span>3. Validation Checks</a>'
        '<a class="lf-nav-link" href="#4-conflicts">'
        '<span class="lf-nav-dot"></span>4. Conflicts &amp; Evidence</a>'
        '<a class="lf-nav-link" href="#latest-evaluation-summary">'
        '<span class="lf-nav-dot"></span>Evaluation Summary</a>'
        '<div class="lf-side-label">Saved Reports</div>'
        '<div class="lf-status-card">'
        f'<div class="lf-status-row"><span>Comparison JSON</span>{cmp_badge}</div>'
        f'<div class="lf-status-row"><span>Reliability JSON</span>{rel_badge}</div>'
        '</div>'
        '<div class="lf-side-label">Comparison Modes</div>'
        '<div class="lf-status-card">'
        '<div style="margin-bottom:0.3rem;">'
        '<span class="lf-mode-base">Baseline</span> — Raw input directly to OCR</div>'
        '<div><span class="lf-mode-imp">Improved</span> — OpenCV preprocessing before OCR</div>'
        '</div>'
        '<div class="lf-side-label">Supported Formats</div>'
        f'<div class="lf-chip-wrap">{fmt_chips}</div>'
    )

    with st.sidebar:
        st.markdown(sidebar_html, unsafe_allow_html=True)


def _render_hero() -> None:
    """Render the Lensify header card keeping native st.title intact."""
    hero_top = (
        f'<div class="lf-hero-top">{_LENSIFY_LOGO_SVG}'
        '<span class="lf-eyebrow">Document Intelligence Engine</span></div>'
    )
    hero_strip = (
        '<div class="lf-hero-strip">'
        '<span class="lf-hero-pill">Local Open-Source Pipeline</span>'
        '<span class="lf-hero-pill">Shared OCR &amp; Validation</span>'
        '<span class="lf-hero-pill">Neutral Conflict Evidence</span>'
        '<span class="lf-hero-pill">Ground-Truth-Free Confidence</span>'
        '</div>'
    )
    with st.container(border=True):
        st.markdown(hero_top, unsafe_allow_html=True)
        st.title("Lensify — Document Intelligence Engine")
        st.caption(
            "Compare Baseline (raw input) vs. Improved (OpenCV preprocessing) extraction "
            "using the exact same OCR engine and validation schema."
        )
        st.markdown(hero_strip, unsafe_allow_html=True)


def _render_footer() -> None:
    """Render minimal enterprise contributors footer at the bottom of the page."""
    footer_html = (
        '<footer class="lf-footer">'
        '<div class="lf-footer-label">Developed by</div>'
        '<div class="lf-footer-names">'
        '<span>Abhyanshu Shah</span>'
        '<span class="lf-footer-sep" aria-hidden="true">&middot;</span>'
        '<span>Pardhu Kadagala</span>'
        '<span class="lf-footer-sep" aria-hidden="true">&middot;</span>'
        '<span>Shyam Rathod</span>'
        '</div>'
        '<div class="lf-footer-copy">&copy; 2026 Lensify. All rights reserved.</div>'
        '</footer>'
    )
    st.markdown(footer_html, unsafe_allow_html=True)


def _run_comparison(
    filename: str,
    file_bytes: bytes,
    pipeline: VeriDocPipeline,
) -> PipelineComparisonResult:
    """Save upload to a temporary directory, call compare() once, and clean up."""
    safe_name = Path(filename).name
    with tempfile.TemporaryDirectory(prefix="veridoc_ui_") as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(file_bytes)
        return pipeline.compare(tmp_path)


def _format_value(value: Any) -> str:
    """Format a scalar or line-item field value cleanly without fabricating data."""
    if value is None:
        return "null (missing)"
    if isinstance(value, list):
        if not value:
            return "[] (no items)"
        parts: list[str] = []
        for entry in value:
            if isinstance(entry, dict):
                name = entry.get("name", "")
                qty = entry.get("quantity")
                price = entry.get("price")
            else:
                name = getattr(entry, "name", "")
                qty = getattr(entry, "quantity", None)
                price = getattr(entry, "price", None)
            qty_str = "null" if qty is None else str(qty)
            price_str = "null" if price is None else f"{price}"
            parts.append(f"{name} (qty: {qty_str}, price: {price_str})")
        return "; ".join(parts)
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _render_invoice_column(title: str, result: PipelineResult) -> None:
    """Render all 7 extracted fields and line items for one mode."""
    st.subheader(title)

    conf_label = (
        f"{result.ocr_mean_confidence * 100:.1f}%"
        if result.ocr_mean_confidence is not None
        else "N/A"
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("OCR Mean Confidence", conf_label)
    m2.metric("Time (ms)", f"{result.processing_time_ms:.1f}")
    m3.metric("Pages", str(result.page_count))

    st.markdown("**Preprocessing Steps Applied**")
    if result.preprocessing_applied:
        st.write(" -> ".join(f"`{step}`" for step in result.preprocessing_applied))
    else:
        st.write("None (raw input)")

    doc = result.extracted
    rows = [
        {"field": name, "value": _format_value(getattr(doc, name))}
        for name in _SCALAR_FIELDS
    ]
    rows.append({"field": "items", "value": f"{len(doc.items)} item(s)"})
    st.markdown("**Extracted Fields (7/7)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    with st.expander("Raw OCR Text"):
        if result.raw_text.strip():
            st.text(result.raw_text)
        else:
            st.write("No text detected.")

    st.markdown("**Line Items**")
    if doc.items:
        item_rows = [
            {
                "name": item.name,
                "quantity": item.quantity,
                "price": item.price,
            }
            for item in doc.items
        ]
        st.dataframe(pd.DataFrame(item_rows), hide_index=True, use_container_width=True)
    else:
        st.write("No line items extracted (`[]`).")

    with st.expander("Raw Extracted JSON"):
        st.json(doc.model_dump())


def _render_invoice_section(comparison: PipelineComparisonResult) -> None:
    """Section 1: Invoice fields and line items for both modes."""
    st.header("1. Invoice")
    col_base, col_imp = st.columns(2)
    with col_base:
        with st.container(border=True):
            _render_invoice_column("Baseline (No Preprocessing)", comparison.baseline)
    with col_imp:
        with st.container(border=True):
            _render_invoice_column("Improved (OpenCV Preprocessing)", comparison.improved)


def _render_confidence_column(
    title: str,
    doc_conf: Optional[DocumentConfidence],
) -> None:
    """Render per-field confidence scores and signals for one mode."""
    st.subheader(title)
    if doc_conf is None:
        st.info("Confidence scores are unavailable for this run.")
        return

    arith_label = (
        "Agrees"
        if doc_conf.arithmetic_agrees is True
        else ("Mismatch" if doc_conf.arithmetic_agrees is False else "Unavailable")
    )
    c1, c2 = st.columns(2)
    c1.metric("Mean Field Score", f"{doc_conf.mean_score:.4f}")
    c2.metric("Summary Arithmetic", arith_label)

    rows: list[dict[str, Any]] = []
    for field_name, fc in doc_conf.fields.items():
        sig = fc.signals
        rows.append(
            {
                "field": field_name,
                "score": f"{fc.score:.4f}",
                "present": sig.present,
                "ocr_conf": (
                    f"{sig.ocr_token_confidence:.4f}"
                    if sig.ocr_token_confidence is not None
                    else "N/A"
                ),
                "matched_tokens": sig.matched_token_count,
                "token_texts": ", ".join(sig.matched_token_texts) or "—",
                "format_ok": "N/A" if sig.format_match is None else str(sig.format_match),
                "arithmetic": (
                    "N/A" if sig.arithmetic_agrees is None else str(sig.arithmetic_agrees)
                ),
                "reasons": ", ".join(sig.reasons) or "—",
                "warning": sig.validation_warning or "—",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _render_confidence_section(comparison: PipelineComparisonResult) -> None:
    """Section 2: Per-field confidence scores and measurable signals."""
    st.header("2. Confidence")
    st.info(
        "A high confidence score does not prove correctness. Scores combine OCR token "
        "confidence, format validity, and arithmetic agreement when available; fields "
        "without an arithmetic check (such as `merchant` or `invoice_number`) can score "
        "high even when the wrong text is extracted."
    )
    col_base, col_imp = st.columns(2)
    with col_base:
        with st.container(border=True):
            _render_confidence_column(
                "Baseline Confidence",
                comparison.baseline_confidence,
            )
    with col_imp:
        with st.container(border=True):
            _render_confidence_column(
                "Improved Confidence",
                comparison.improved_confidence,
            )


def _collect_validation_failures(
    result: PipelineResult,
    doc_conf: Optional[DocumentConfidence],
) -> list[tuple[str, str]]:
    """Collect failed validation rules and plain-English explanations."""
    failures: list[tuple[str, str]] = []
    for warning in result.warnings:
        if warning.startswith("Arithmetic mismatch:"):
            explanation = (
                "Extracted subtotal plus tax does not equal extracted total within tolerance; "
                "values were kept unchanged for manual review."
            )
        elif "line item" in warning.lower():
            explanation = "One or more line items triggered a schema or format warning."
        else:
            explanation = "Validation emitted a non-fatal warning for the extracted data."
        failures.append((warning, explanation))

    if doc_conf is not None:
        has_arith_warning = any(w.startswith("Arithmetic mismatch:") for w in result.warnings)
        if doc_conf.arithmetic_agrees is False and not has_arith_warning:
            failures.append(
                (
                    "Summary arithmetic check failed",
                    "Extracted subtotal + tax disagrees with extracted total.",
                )
            )
        items_fc = doc_conf.fields.get("items")
        if items_fc is not None and items_fc.signals.arithmetic_agrees is False:
            failures.append(
                (
                    "Items sum arithmetic check failed",
                    "Sum of extracted line-item prices disagrees with subtotal "
                    "(or total minus tax).",
                )
            )

    return failures


def _render_validation_column(
    title: str,
    result: PipelineResult,
    doc_conf: Optional[DocumentConfidence],
) -> None:
    """Render pass/fail status, failed rules, explanations, and missing fields."""
    st.subheader(title)
    failures = _collect_validation_failures(result, doc_conf)
    if failures:
        st.error(f"Status: FAIL ({len(failures)} failed rule(s))")
        st.markdown("**Failed Rules & Explanations**")
        for rule_msg, explanation in failures:
            st.warning(f"**{rule_msg}** — {explanation}")
    else:
        st.success("Status: PASS (no validation rule failures)")
        if doc_conf is not None and doc_conf.arithmetic_agrees is None:
            st.caption(
                "Note: Summary arithmetic check was unavailable because one or more "
                "of subtotal, tax, or total is missing. Missing fields alone do not "
                "count as validation rule failures."
            )

    st.markdown("**Missing Fields (shown separately from rule failures)**")
    if result.missing_fields:
        st.write(", ".join(f"`{name}`" for name in result.missing_fields))
    else:
        st.write("None")


def _render_validation_section(comparison: PipelineComparisonResult) -> None:
    """Section 3: Validation pass/fail, failed rules, and missing fields."""
    st.header("3. Validation")
    col_base, col_imp = st.columns(2)
    with col_base:
        with st.container(border=True):
            _render_validation_column(
                "Baseline Validation",
                comparison.baseline,
                comparison.baseline_confidence,
            )
    with col_imp:
        with st.container(border=True):
            _render_validation_column(
                "Improved Validation",
                comparison.improved,
                comparison.improved_confidence,
            )


def _format_pages(page_numbers: list[int], page_count: int) -> str:
    """Format 1-indexed evidence page numbers alongside total page count."""
    if not page_numbers:
        return f"unknown (of {page_count})"
    joined = ", ".join(str(p) for p in page_numbers)
    return f"page {joined} (of {page_count})"


def _render_conflict_card(field_conflict: FieldConflict) -> None:
    """Render one field comparison with OCR evidence and no winner selection."""
    status = "CONFLICT" if field_conflict.conflict_detected else "AGREES"
    header = f"`{field_conflict.field_name}` — {status}"
    with st.expander(header, expanded=field_conflict.conflict_detected):
        st.caption(field_conflict.explanation)
        col_base, col_imp = st.columns(2)
        with col_base:
            st.markdown("**Baseline**")
            st.write(f"Value: `{_format_value(field_conflict.baseline_value)}`")
            base_ev = field_conflict.evidence.baseline
            st.write(
                f"Page: {_format_pages(base_ev.page_numbers, base_ev.page_count)} "
                f"| Source: `{base_ev.matched_from}`"
            )
            st.text(base_ev.matched_text or "(no matching OCR text)")
        with col_imp:
            st.markdown("**Improved**")
            st.write(f"Value: `{_format_value(field_conflict.improved_value)}`")
            imp_ev = field_conflict.evidence.improved
            st.write(
                f"Page: {_format_pages(imp_ev.page_numbers, imp_ev.page_count)} "
                f"| Source: `{imp_ev.matched_from}`"
            )
            st.text(imp_ev.matched_text or "(no matching OCR text)")


def _render_conflicts_section(comparison: PipelineComparisonResult) -> None:
    """Section 4: Side-by-side conflicts with source OCR text and page numbers."""
    st.header("4. Conflicts")
    conflicts = comparison.conflicts
    st.info(
        "Neither Baseline nor Improved is marked as correct. Review both extracted "
        "values alongside their source OCR text and page numbers."
    )
    m1, m2 = st.columns(2)
    m1.metric("Fields in Conflict", str(conflicts.conflict_count))
    m2.metric("Fields Compared", str(len(conflicts.fields)))

    for field_conflict in conflicts.fields:
        _render_conflict_card(field_conflict)


def _render_reliability_summary(
    reliability_path: Path = LATEST_RELIABILITY_PATH,
) -> None:
    """Render saved reliability metrics alongside the evaluation summary."""
    st.subheader("Reliability Metrics")
    rel_report, rel_error = load_latest_reliability(reliability_path)
    if rel_error is not None:
        st.warning(rel_error)
        return
    if rel_report is None:
        st.info(
            "No reliability report found yet at `data/outputs/reliability_report.json`. "
            "Run `python -m veridoc.evaluation` to generate it."
        )
        return

    threshold = rel_report.high_confidence_threshold
    r1, r2, r3 = st.columns(3)
    r1.metric(
        "Validation Failures (Base -> Imp)",
        f"{rel_report.baseline.validation_failure_count} -> "
        f"{rel_report.improved.validation_failure_count}",
    )
    r2.metric(
        f"High-Conf. Errors >= {threshold:.2f} (Base -> Imp)",
        f"{rel_report.baseline.high_confidence_error_count} -> "
        f"{rel_report.improved.high_confidence_error_count}",
    )
    r3.metric(
        "Conflicts (Affected Docs)",
        f"{rel_report.conflict_detection.conflict_detection_count} "
        f"({rel_report.conflict_detection.documents_affected_count})",
    )
    st.caption(rel_report.threshold_note)

    hce_rows: list[dict[str, Any]] = []
    for mode_label, metrics in (
        ("baseline", rel_report.baseline),
        ("improved", rel_report.improved),
    ):
        for err in metrics.high_confidence_errors:
            hce_rows.append(
                {
                    "mode": mode_label,
                    "document_id": err.document_id,
                    "field_name": err.field_name,
                    "score": f"{err.score:.4f}",
                }
            )
    if hce_rows:
        with st.expander(f"High-Confidence Errors ({len(hce_rows)} total)"):
            st.dataframe(pd.DataFrame(hce_rows), hide_index=True, use_container_width=True)


def _render_evaluation_section(
    report_path: Path = LATEST_COMPARISON_PATH,
    reliability_path: Path = LATEST_RELIABILITY_PATH,
) -> None:
    """Display the latest saved Baseline vs. Improved evaluation summary."""
    st.header("Latest Evaluation Summary")
    report, error = load_latest_comparison(report_path)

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
    with st.container(border=True):
        st.dataframe(summary_df, hide_index=True)

        chart_df = pd.DataFrame(
            {
                "Baseline": summary_df.set_index("field_name")["baseline_accuracy"],
                "Improved": summary_df.set_index("field_name")["improved_accuracy"],
            }
        )
        st.bar_chart(chart_df, color=["#3B82F6", "#8B5CF6"])
    st.caption(f"Report generated at: {report.generated_at}")
    _render_reliability_summary(reliability_path)


def main() -> None:
    """Render the Lensify Streamlit demo application."""
    st.set_page_config(
        page_title="Lensify — Baseline vs. Improved",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    allowed_types = sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)
    _inject_theme_css()
    _render_sidebar(allowed_types)
    _render_hero()

    st.header("Upload & Compare Document")
    with st.container(border=True):
        uploaded = st.file_uploader(
            "Upload an invoice or receipt (image or PDF)",
            type=allowed_types,
        )

        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            suffix = Path(uploaded.name).suffix.lower()
            if not file_bytes:
                st.error("Uploaded file is empty.")
            elif suffix == ".pdf":
                st.caption(f"PDF uploaded: `{uploaded.name}` ({len(file_bytes):,} bytes)")
            else:
                try:
                    preview_uri = _build_image_data_uri(uploaded.name, file_bytes)
                    st.image(preview_uri, caption=f"Uploaded: {uploaded.name}", width=360)
                except (UnidentifiedImageError, OSError):
                    logger.warning("Could not preview uploaded image '%s'", uploaded.name)
                    st.error("Uploaded image is corrupted or unreadable.")

            run_clicked = st.button("Run Baseline vs. Improved", type="primary")
        else:
            file_bytes = b""
            run_clicked = False

    if uploaded is not None and run_clicked:
        if not file_bytes:
            st.error("Uploaded file is empty.")
        else:
            try:
                pipeline = get_pipeline()
                with st.spinner("Running Baseline and Improved modes..."):
                    comparison = _run_comparison(
                        uploaded.name,
                        file_bytes,
                        pipeline,
                    )
                _render_invoice_section(comparison)
                _render_confidence_section(comparison)
                _render_validation_section(comparison)
                _render_conflicts_section(comparison)
            except NotImplementedError as exc:
                detail = str(exc).rstrip(".")
                st.warning(
                    f"Pipeline modules are not ready yet: `{detail}`. "
                    "No placeholder or fake results are shown."
                )
            except ValueError:
                logger.warning(
                    "Unreadable upload '%s' in Streamlit UI",
                    uploaded.name,
                    exc_info=True,
                )
                st.error("Uploaded image or PDF is corrupted or unreadable.")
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
    _render_evaluation_section()
    _render_footer()


if __name__ == "__main__":
    main()
