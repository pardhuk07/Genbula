"""Streamlit demo interface for Lensify.

Owner: Member 3
Backlog: M3-06

Run locally with:
    streamlit run src/veridoc/frontend/app.py
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import logging
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import fitz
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
THEME_CSS_PATH: Path = Path(__file__).with_name("theme.css")

_SESSION_UPLOAD_KEY = "veridoc_upload_fingerprint"
_SESSION_COMPARISON_KEY = "veridoc_last_comparison"
_SESSION_ERROR_KEY = "veridoc_last_error"

_COLOR_BASELINE = "#4CC9F0"
_COLOR_IMPROVED = "#A78BFA"
_COLOR_PASS = "#34D399"
_COLOR_WARN = "#FBBF24"
_COLOR_FAIL = "#FB7185"
_COLOR_MUTED = "#AAB6D3"

_INLINE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

_SCALAR_FIELDS: tuple[str, ...] = (
    "merchant",
    "invoice_number",
    "date",
    "subtotal",
    "tax",
    "total",
)

_LENSIFY_LOGO_SVG = (
    '<svg width="30" height="30" viewBox="0 0 36 36" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="1.5" y="1.5" width="33" height="33" rx="10" '
    'fill="rgba(76,201,240,0.10)" stroke="rgba(76,201,240,0.55)" stroke-width="1.3"/>'
    '<path d="M18 8L28 18L18 28L8 18L18 8Z" stroke="#A78BFA" '
    'stroke-width="1.4" fill="rgba(167,139,250,0.12)"/>'
    '<circle cx="18" cy="18" r="3.6" fill="#4CC9F0"/>'
    '<circle cx="18" cy="18" r="1.4" fill="#F4F7FF"/>'
    '</svg>'
)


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


def _build_pdf_first_page_preview(file_bytes: bytes) -> tuple[str, int]:
    """Render the first page of a PDF to a base64 PNG ``data:`` URI.

    Uses a ``data:`` URI to stay compatible with the Starlette gzip workaround.

    Args:
        file_bytes: Raw uploaded PDF bytes.

    Returns:
        Tuple of ``(data_uri, page_count)``.

    Raises:
        ValueError: If the PDF is empty, encrypted, has no pages, or is unreadable.
    """
    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("Uploaded PDF is password-protected and cannot be previewed.")
            page_count = doc.page_count
            if page_count <= 0:
                raise ValueError("Uploaded PDF contains no pages.")
            page = doc[0]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1.4, 1.4), alpha=False)
            png_bytes = pixmap.tobytes("png")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Uploaded PDF is corrupted or unreadable.") from exc

    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}", page_count


def _upload_fingerprint(filename: str, file_bytes: bytes) -> str:
    """Return a deterministic fingerprint identifying one uploaded file."""
    digest = hashlib.sha256(file_bytes).hexdigest()
    return f"{filename}:{len(file_bytes)}:{digest}"


def _sync_upload_session_state(uploaded_name: Optional[str], file_bytes: bytes) -> None:
    """Clear cached comparison results whenever the uploaded file changes or clears."""
    if uploaded_name is None:
        st.session_state.pop(_SESSION_UPLOAD_KEY, None)
        st.session_state.pop(_SESSION_COMPARISON_KEY, None)
        st.session_state.pop(_SESSION_ERROR_KEY, None)
        return

    fingerprint = _upload_fingerprint(uploaded_name, file_bytes)
    if st.session_state.get(_SESSION_UPLOAD_KEY) != fingerprint:
        st.session_state[_SESSION_UPLOAD_KEY] = fingerprint
        st.session_state.pop(_SESSION_COMPARISON_KEY, None)
        st.session_state.pop(_SESSION_ERROR_KEY, None)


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


def _inject_theme_css(css_path: Path = THEME_CSS_PATH) -> None:
    """Inject the Lensify glassmorphism stylesheet into the active page."""
    if not css_path.exists():
        logger.warning("Theme stylesheet not found at '%s'", css_path)
        return
    raw_css = css_path.read_text(encoding="utf-8")
    # Flush-left single-line rules avoid CommonMark treating indented lines as code.
    compact_css = "\n".join(line.strip() for line in raw_css.splitlines() if line.strip())
    st.markdown(f"<style>\n{compact_css}\n</style>", unsafe_allow_html=True)


def _render_sidebar(allowed_types: list[str]) -> None:
    """Render navigation sidebar with valid anchors and live report badges."""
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
        '<div class="lf-brand-tag">Lens over every document</div></div></div>'
        '<div class="lf-side-label">Navigation</div>'
        '<a class="lf-nav-link" href="#upload-compare-document">'
        '<span class="lf-nav-dot"></span>Upload &amp; Compare</a>'
        '<a class="lf-nav-link" href="#comparison-results">'
        '<span class="lf-nav-dot lf-nav-dot-imp"></span>Comparison Results</a>'
        '<a class="lf-nav-link" href="#latest-evaluation-summary">'
        '<span class="lf-nav-dot"></span>Evaluation Summary</a>'
        '<div class="lf-side-label">Saved Reports</div>'
        '<div class="lf-status-card">'
        f'<div class="lf-status-row"><span>Comparison JSON</span>{cmp_badge}</div>'
        f'<div class="lf-status-row"><span>Reliability JSON</span>{rel_badge}</div>'
        '</div>'
        '<div class="lf-side-label">Comparison Modes</div>'
        '<div class="lf-status-card">'
        '<div style="margin-bottom:0.28rem;">'
        '<span class="lf-mode-base">● Baseline</span> — Raw input to OCR</div>'
        '<div><span class="lf-mode-imp">● Improved</span> — OpenCV preprocessing to OCR</div>'
        '</div>'
        '<div class="lf-side-label">Supported Formats</div>'
        f'<div class="lf-chip-wrap">{fmt_chips}</div>'
    )
    with st.sidebar:
        st.markdown(sidebar_html, unsafe_allow_html=True)


def _render_hero() -> None:
    """Render a compact Lensify hero card so the uploader fits on 1366x768."""
    hero_row = (
        f'<div class="lf-hero-row">{_LENSIFY_LOGO_SVG}'
        '<span class="lf-eyebrow">A Lens Over a Document</span>'
        '<span class="lf-hero-pill">Same OCR &amp; Validation</span>'
        '<span class="lf-hero-pill">Local Open-Source Stack</span>'
        '</div>'
    )
    with st.container(border=True):
        st.markdown(hero_row, unsafe_allow_html=True)
        st.title("Lensify — Document Intelligence Engine")
        st.caption(
            "Compare Baseline (raw input) vs. Improved (OpenCV preprocessing) side by side "
            "with neutral conflict evidence and ground-truth-free confidence signals."
        )


def _render_footer() -> None:
    """Render minimal contributors footer at the bottom of the page."""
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
    on_stage: Optional[Callable[[str], None]] = None,
) -> PipelineComparisonResult:
    """Save upload to a temporary directory, call compare() once, and clean up."""
    safe_name = Path(filename).name
    with tempfile.TemporaryDirectory(prefix="veridoc_ui_") as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        if on_stage is not None:
            on_stage("Saving uploaded file to temporary workspace...")
        tmp_path.write_bytes(file_bytes)
        if on_stage is not None:
            on_stage(
                "Running pipeline.compare() (Baseline & Improved OCR, extraction, "
                "validation, confidence, and conflict detection)..."
            )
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


def _format_ocr_conf(value: Optional[float]) -> str:
    """Format OCR mean confidence as a percentage string or ``N/A``."""
    return f"{value * 100:.1f}%" if value is not None else "N/A"


def _render_summary_strip(comparison: PipelineComparisonResult) -> None:
    """Render glass summary strip above tabs for Baseline vs. Improved."""
    base = comparison.baseline
    imp = comparison.improved
    conflict_count = comparison.conflicts.conflict_count
    total_compared = len(comparison.conflicts.fields)

    base_failures = _collect_validation_failures(base, comparison.baseline_confidence)
    imp_failures = _collect_validation_failures(imp, comparison.improved_confidence)

    conflict_color = _COLOR_PASS if conflict_count == 0 else _COLOR_WARN
    conflict_label = (
        f"✓ {conflict_count}" if conflict_count == 0 else f"⚠ {conflict_count}"
    )

    def _val_html(failures: list[tuple[str, str]]) -> str:
        if failures:
            return (
                f'<span style="color:{_COLOR_FAIL};font-weight:700;">'
                f'✕ FAIL ({len(failures)})</span>'
            )
        return f'<span style="color:{_COLOR_PASS};font-weight:700;">✓ PASS</span>'

    base_conf = _format_ocr_conf(base.ocr_mean_confidence)
    imp_conf = _format_ocr_conf(imp.ocr_mean_confidence)
    strip_html = (
        '<div class="lf-summary-grid">'
        '<div class="lf-summary-card">'
        '<div class="lf-summary-label">Conflicts</div>'
        f'<div class="lf-summary-value" style="color:{conflict_color};">{conflict_label}</div>'
        f'<div class="lf-summary-sub">of {total_compared} fields compared</div>'
        '</div>'
        '<div class="lf-summary-card">'
        '<div class="lf-summary-label">Validation Status</div>'
        f'<div class="lf-summary-pair">'
        f'<span style="color:{_COLOR_BASELINE};">Base</span>{_val_html(base_failures)}</div>'
        f'<div class="lf-summary-pair">'
        f'<span style="color:{_COLOR_IMPROVED};">Imp</span>{_val_html(imp_failures)}</div>'
        '</div>'
        '<div class="lf-summary-card">'
        '<div class="lf-summary-label">OCR Confidence</div>'
        f'<div class="lf-summary-pair">'
        f'<span style="color:{_COLOR_BASELINE};">Base</span>'
        f'<span style="color:var(--lf-text);font-weight:600;">{base_conf}</span></div>'
        f'<div class="lf-summary-pair">'
        f'<span style="color:{_COLOR_IMPROVED};">Imp</span>'
        f'<span style="color:var(--lf-text);font-weight:600;">{imp_conf}</span></div>'
        '</div>'
        '<div class="lf-summary-card">'
        '<div class="lf-summary-label">Processing Time</div>'
        f'<div class="lf-summary-pair">'
        f'<span style="color:{_COLOR_BASELINE};">Base</span>'
        f'<span style="color:var(--lf-text);font-weight:600;">'
        f'{base.processing_time_ms:.1f} ms</span></div>'
        f'<div class="lf-summary-pair">'
        f'<span style="color:{_COLOR_IMPROVED};">Imp</span>'
        f'<span style="color:var(--lf-text);font-weight:600;">'
        f'{imp.processing_time_ms:.1f} ms</span></div>'
        '</div>'
        '</div>'
    )
    st.markdown(strip_html, unsafe_allow_html=True)


def _build_extraction_comparison_df(comparison: PipelineComparisonResult) -> pd.DataFrame:
    """Build the unified Field | Baseline | Improved | Status extraction table."""
    base_doc = comparison.baseline.extracted
    imp_doc = comparison.improved.extracted
    conflict_map = {
        fc.field_name: fc.conflict_detected for fc in comparison.conflicts.fields
    }

    rows: list[dict[str, str]] = []
    for name in _SCALAR_FIELDS:
        base_raw = getattr(base_doc, name)
        imp_raw = getattr(imp_doc, name)
        base_txt = _format_value(base_raw)
        imp_txt = _format_value(imp_raw)
        base_missing = base_raw is None
        imp_missing = imp_raw is None

        if base_missing and imp_missing:
            status = "⊘ Both missing"
        elif base_missing or imp_missing:
            status = "○ Missing"
        elif conflict_map.get(name, base_txt != imp_txt):
            status = "⚠ Changed"
        else:
            status = "✓ Match"
        rows.append(
            {
                "Field": name,
                "Baseline": base_txt,
                "Improved": imp_txt,
                "Status": status,
            }
        )

    base_items_count = len(base_doc.items)
    imp_items_count = len(imp_doc.items)
    base_items_txt = f"{base_items_count} item(s)"
    imp_items_txt = f"{imp_items_count} item(s)"
    if base_items_count == 0 and imp_items_count == 0:
        items_status = "⊘ Both missing"
    elif base_items_count == 0 or imp_items_count == 0:
        items_status = "○ Missing"
    elif conflict_map.get("items", base_items_count != imp_items_count):
        items_status = "⚠ Changed"
    else:
        items_status = "✓ Match"

    rows.append(
        {
            "Field": "items",
            "Baseline": base_items_txt,
            "Improved": imp_items_txt,
            "Status": items_status,
        }
    )
    return pd.DataFrame(rows)


def _style_status_cell(val: object) -> str:
    """Return high-contrast text and subtle background tint for extraction status."""
    text = str(val)
    if text.startswith("✓"):
        return (
            f"color: {_COLOR_PASS}; "
            "background-color: rgba(52, 211, 153, 0.12); font-weight: 600;"
        )
    if text.startswith("⚠"):
        return (
            f"color: {_COLOR_FAIL}; "
            "background-color: rgba(251, 113, 133, 0.14); font-weight: 600;"
        )
    if text.startswith("○"):
        return (
            f"color: {_COLOR_WARN}; "
            "background-color: rgba(251, 191, 36, 0.14); font-weight: 600;"
        )
    return f"color: {_COLOR_MUTED}; background-color: rgba(170, 182, 211, 0.08);"


def _render_mode_details(title: str, result: PipelineResult) -> None:
    """Render metrics, preprocessing steps, line items, raw OCR, and raw JSON."""
    st.subheader(title)
    m1, m2, m3 = st.columns(3)
    m1.metric("OCR Mean Confidence", _format_ocr_conf(result.ocr_mean_confidence))
    m2.metric("Time (ms)", f"{result.processing_time_ms:.1f}")
    m3.metric("Pages", str(result.page_count))

    st.markdown("**Preprocessing Steps Applied**")
    if result.preprocessing_applied:
        st.write(" -> ".join(f"`{step}`" for step in result.preprocessing_applied))
    else:
        st.write("None (raw input)")

    st.markdown("**Line Items**")
    if result.extracted.items:
        item_rows = [
            {
                "name": item.name,
                "quantity": item.quantity,
                "price": item.price,
            }
            for item in result.extracted.items
        ]
        st.dataframe(pd.DataFrame(item_rows), hide_index=True, use_container_width=True)
    else:
        st.write("No line items extracted (`[]`).")

    with st.expander("Raw OCR Text"):
        if result.raw_text.strip():
            st.text(result.raw_text)
        else:
            st.write("No text detected.")

    with st.expander("Raw Extracted JSON"):
        st.json(result.extracted.model_dump())


def _render_invoice_section(
    comparison: PipelineComparisonResult,
    *,
    show_header: bool = True,
) -> None:
    """Section 1: Unified extraction comparison table plus mode details."""
    if show_header:
        st.header("1. Invoice")

    st.markdown("**Extracted Fields (7/7) — Baseline vs. Improved**")
    extraction_df = _build_extraction_comparison_df(comparison)
    styled_df = (
        extraction_df.style
        .map(_style_status_cell, subset=["Status"])
        .set_properties(subset=["Baseline"], **{"color": _COLOR_BASELINE})
        .set_properties(subset=["Improved"], **{"color": _COLOR_IMPROVED})
    )
    st.dataframe(styled_df, hide_index=True, use_container_width=True)

    col_base, col_imp = st.columns(2)
    with col_base:
        with st.container(border=True):
            _render_mode_details("Baseline (No Preprocessing)", comparison.baseline)
    with col_imp:
        with st.container(border=True):
            _render_mode_details("Improved (OpenCV Preprocessing)", comparison.improved)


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


def _render_confidence_section(
    comparison: PipelineComparisonResult,
    *,
    show_header: bool = True,
) -> None:
    """Section 2: Per-field confidence scores and measurable signals."""
    if show_header:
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


def _render_validation_section(
    comparison: PipelineComparisonResult,
    *,
    show_header: bool = True,
) -> None:
    """Section 3: Validation pass/fail, failed rules, and missing fields."""
    if show_header:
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
    status = "⚠ CONFLICT" if field_conflict.conflict_detected else "✓ AGREES"
    header = f"`{field_conflict.field_name}` — {status}"
    with st.expander(header, expanded=field_conflict.conflict_detected):
        st.caption(field_conflict.explanation)
        col_base, col_imp = st.columns(2)
        with col_base:
            st.markdown(
                f'<span class="lf-mode-base">● Baseline</span>',
                unsafe_allow_html=True,
            )
            st.write(f"Value: `{_format_value(field_conflict.baseline_value)}`")
            base_ev = field_conflict.evidence.baseline
            st.write(
                f"Page: {_format_pages(base_ev.page_numbers, base_ev.page_count)} "
                f"| Source: `{base_ev.matched_from}`"
            )
            st.text(base_ev.matched_text or "(no matching OCR text)")
        with col_imp:
            st.markdown(
                f'<span class="lf-mode-imp">● Improved</span>',
                unsafe_allow_html=True,
            )
            st.write(f"Value: `{_format_value(field_conflict.improved_value)}`")
            imp_ev = field_conflict.evidence.improved
            st.write(
                f"Page: {_format_pages(imp_ev.page_numbers, imp_ev.page_count)} "
                f"| Source: `{imp_ev.matched_from}`"
            )
            st.text(imp_ev.matched_text or "(no matching OCR text)")


def _render_conflicts_section(
    comparison: PipelineComparisonResult,
    *,
    show_header: bool = True,
) -> None:
    """Section 4: Side-by-side conflicts with source OCR text and page numbers."""
    if show_header:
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


def _render_download_buttons(
    report_path: Path,
    reliability_path: Path,
) -> None:
    """Render download buttons for saved JSON reports when the files exist."""
    available: list[tuple[str, Path, str]] = []
    if report_path.exists():
        available.append(("Download Comparison JSON", report_path, "comparison_report.json"))
    if reliability_path.exists():
        available.append(("Download Reliability JSON", reliability_path, "reliability_report.json"))
    if not available:
        return

    cols = st.columns(len(available))
    for col, (label, path, download_name) in zip(cols, available):
        try:
            payload = path.read_bytes()
        except OSError:
            logger.exception("Failed to read downloadable report at '%s'", path)
            col.warning(f"Could not read `{download_name}`.")
            continue
        col.download_button(
            label=label,
            data=payload,
            file_name=download_name,
            mime="application/json",
            key=f"download_{download_name}",
            use_container_width=True,
        )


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
    _render_download_buttons(report_path, reliability_path)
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
        st.dataframe(summary_df, hide_index=True, use_container_width=True)
        chart_df = pd.DataFrame(
            {
                "Baseline": summary_df.set_index("field_name")["baseline_accuracy"],
                "Improved": summary_df.set_index("field_name")["improved_accuracy"],
            }
        )
        st.bar_chart(chart_df, color=[_COLOR_BASELINE, _COLOR_IMPROVED])
    st.caption(f"Report generated at: {report.generated_at}")
    _render_reliability_summary(reliability_path)


def _render_upload_preview(filename: str, file_bytes: bytes) -> bool:
    """Preview an uploaded image or first PDF page; return True if previewable."""
    suffix = Path(filename).suffix.lower()
    if not file_bytes:
        st.error("Uploaded file is empty. Please choose a valid image or PDF document.")
        return False

    if suffix == ".pdf":
        try:
            preview_uri, page_count = _build_pdf_first_page_preview(file_bytes)
            st.image(
                preview_uri,
                caption=f"Page 1 of {page_count} — {filename} ({len(file_bytes):,} bytes)",
                width=280,
            )
            return True
        except ValueError as exc:
            logger.warning("Could not preview uploaded PDF '%s': %s", filename, exc)
            st.error(str(exc))
            return False

    try:
        preview_uri = _build_image_data_uri(filename, file_bytes)
        st.image(
            preview_uri,
            caption=f"Preview: {filename} ({len(file_bytes):,} bytes)",
            width=280,
        )
        return True
    except (UnidentifiedImageError, OSError):
        logger.warning("Could not preview uploaded image '%s'", filename)
        st.error("Uploaded image is corrupted or unreadable.")
        return False


def _render_comparison_results(comparison: PipelineComparisonResult) -> None:
    """Render summary strip and tabbed comparison results."""
    st.markdown('<div id="comparison-results"></div>', unsafe_allow_html=True)
    _render_summary_strip(comparison)

    tab_ext, tab_conf, tab_val, tab_con = st.tabs(
        ["Extraction", "Confidence", "Validation", "Conflicts"]
    )
    with tab_ext:
        _render_invoice_section(comparison, show_header=False)
    with tab_conf:
        _render_confidence_section(comparison, show_header=False)
    with tab_val:
        _render_validation_section(comparison, show_header=False)
    with tab_con:
        _render_conflicts_section(comparison, show_header=False)


def _render_empty_state(title: str, body: str) -> None:
    """Render a subtle glass empty-state card with accessible contrast."""
    safe_title = html.escape(title)
    safe_body = html.escape(body)
    st.markdown(
        f'<div class="lf-empty-state">'
        f'<div class="lf-empty-title">{safe_title}</div>'
        f'<div>{safe_body}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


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
        up_col, preview_col = st.columns([1.45, 1.0], gap="medium")
        with up_col:
            uploaded = st.file_uploader(
                "Upload an invoice or receipt (image or PDF)",
                type=allowed_types,
            )
            file_bytes = uploaded.getvalue() if uploaded is not None else b""
            _sync_upload_session_state(uploaded.name if uploaded is not None else None, file_bytes)

            run_clicked = False
            if uploaded is not None:
                run_clicked = st.button("Run Baseline vs. Improved", type="primary")
            else:
                st.caption("Select a receipt or invoice to preview and run both modes.")

        with preview_col:
            if uploaded is not None:
                preview_ok = _render_upload_preview(uploaded.name, file_bytes)
            else:
                preview_ok = False
                _render_empty_state(
                    "No document selected yet",
                    "Drop an image or PDF on the left to inspect its preview before running OCR.",
                )

    if uploaded is not None and run_clicked:
        if not file_bytes:
            st.session_state.pop(_SESSION_COMPARISON_KEY, None)
            st.session_state[_SESSION_ERROR_KEY] = (
                "error",
                "Uploaded file is empty. Please choose a valid image or PDF document.",
            )
        elif not preview_ok:
            st.session_state.pop(_SESSION_COMPARISON_KEY, None)
            st.session_state[_SESSION_ERROR_KEY] = (
                "error",
                "Fix the unreadable upload above before running comparison.",
            )
        else:
            st.session_state.pop(_SESSION_ERROR_KEY, None)
            try:
                pipeline = get_pipeline()
                with st.status("Running Baseline vs. Improved...", expanded=True) as status:
                    comparison = _run_comparison(
                        uploaded.name,
                        file_bytes,
                        pipeline,
                        on_stage=status.write,
                    )
                    status.update(label="Comparison complete", state="complete", expanded=False)
                st.session_state[_SESSION_COMPARISON_KEY] = comparison
            except NotImplementedError as exc:
                st.session_state.pop(_SESSION_COMPARISON_KEY, None)
                detail = str(exc).rstrip(".")
                st.session_state[_SESSION_ERROR_KEY] = (
                    "warning",
                    f"Pipeline modules are not ready yet: `{detail}`. "
                    "No placeholder or fake results are shown.",
                )
            except ValueError:
                st.session_state.pop(_SESSION_COMPARISON_KEY, None)
                logger.warning(
                    "Unreadable upload '%s' in Streamlit UI",
                    uploaded.name,
                    exc_info=True,
                )
                st.session_state[_SESSION_ERROR_KEY] = (
                    "error",
                    "Uploaded image or PDF is corrupted or unreadable.",
                )
            except Exception:
                st.session_state.pop(_SESSION_COMPARISON_KEY, None)
                logger.exception(
                    "Unexpected error while processing '%s' in Streamlit UI",
                    uploaded.name,
                )
                st.session_state[_SESSION_ERROR_KEY] = (
                    "error",
                    "An unexpected error occurred while processing the document. "
                    "Check server logs for details.",
                )

    last_error = st.session_state.get(_SESSION_ERROR_KEY)
    if last_error is not None:
        level, message = last_error
        if level == "warning":
            st.warning(message)
        else:
            st.error(message)

    cached_comparison: Optional[PipelineComparisonResult] = st.session_state.get(
        _SESSION_COMPARISON_KEY
    )
    if cached_comparison is not None:
        _render_comparison_results(cached_comparison)
    elif uploaded is not None and preview_ok and last_error is None:
        _render_empty_state(
            "Ready to compare",
            "Click 'Run Baseline vs. Improved' to execute both modes on this document.",
        )

    st.divider()
    _render_evaluation_section()
    _render_footer()


if __name__ == "__main__":
    main()
