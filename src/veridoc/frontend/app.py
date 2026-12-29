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
        _render_invoice_column("Baseline (No Preprocessing)", comparison.baseline)
    with col_imp:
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
        _render_confidence_column(
            "Baseline Confidence",
            comparison.baseline_confidence,
        )
    with col_imp:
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
        _render_validation_column(
            "Baseline Validation",
            comparison.baseline,
            comparison.baseline_confidence,
        )
    with col_imp:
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
    st.dataframe(summary_df, hide_index=True)

    chart_df = pd.DataFrame(
        {
            "Baseline": summary_df.set_index("field_name")["baseline_accuracy"],
            "Improved": summary_df.set_index("field_name")["improved_accuracy"],
        }
    )
    st.bar_chart(chart_df)
    st.caption(f"Report generated at: {report.generated_at}")
    _render_reliability_summary(reliability_path)


def main() -> None:
    """Render the Lensify Streamlit demo application."""
    st.set_page_config(page_title="Lensify — Baseline vs. Improved", layout="wide")
    st.title("Lensify — Document Intelligence Engine")
    st.caption(
        "Compare Baseline (raw input) vs. Improved (OpenCV preprocessing) extraction "
        "using the exact same OCR engine and validation schema."
    )

    st.header("Upload & Compare Document")
    allowed_types = sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)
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

        if st.button("Run Baseline vs. Improved", type="primary"):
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


if __name__ == "__main__":
    main()
