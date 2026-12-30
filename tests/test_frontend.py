"""Focused unit and rendering tests for the Streamlit frontend (Member 3 / M3-06)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, UnidentifiedImageError
from streamlit.testing.v1 import AppTest

from veridoc.api.app import app as api_app
from veridoc.api.app import get_pipeline
from veridoc.confidence import DocumentConfidence, score_document_confidence
from veridoc.conflict_detection import (
    ConflictReport,
    FieldConflict,
    FieldEvidence,
    ModeEvidence,
    detect_conflicts,
)
from veridoc.evaluation import (
    ConflictDetectionSummary,
    HighConfidenceError,
    ModeReliabilityMetrics,
    ReliabilityReport,
    compare_modes,
    evaluate_mode,
)
from veridoc.frontend import app as frontend_app
from veridoc.pipeline import PipelineComparisonResult
from veridoc.schemas import (
    ExecutionMode,
    ExtractedDocument,
    InputType,
    LineItem,
    OCRResult,
    OCRToken,
    PipelineResult,
)


def _make_image_bytes(fmt: str, color: str = "white") -> bytes:
    """Create a tiny valid in-memory image encoded in ``fmt``."""
    img = Image.new("RGB", (8, 8), color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _build_sample_comparison(
    *,
    with_confidence: bool = True,
    with_mismatch_and_conflicts: bool = True,
) -> PipelineComparisonResult:
    """Construct a deterministic PipelineComparisonResult with all 7 fields."""
    base_doc = ExtractedDocument(
        merchant="FreshMart",
        invoice_number="INV-101",
        date="2026-12-01",
        items=[
            LineItem(name="Whole Milk 1L", quantity=2.0, price=10.0),
            LineItem(name="Bread", quantity=1.0, price=5.0),
        ],
        subtotal=15.0,
        tax=1.5,
        total=16.5,
    )
    if with_mismatch_and_conflicts:
        imp_doc = ExtractedDocument(
            merchant="FreshMart Plus",
            invoice_number=None,
            date="2026-12-01",
            items=[],
            subtotal=15.0,
            tax=1.5,
            total=18.5,
        )
        imp_warnings = [
            "Arithmetic mismatch: subtotal (15.00) + tax (1.50) = 16.50, "
            "but total is 18.50 (diff=2.00)."
        ]
        imp_missing = ["invoice_number", "items"]
    else:
        imp_doc = base_doc.model_copy(deep=True)
        imp_warnings = []
        imp_missing = []

    base_ocr = [
        OCRResult(
            page_number=1,
            raw_text="FreshMart\nINV-101\n2026-12-01\nWhole Milk 1L 10.00\nBread 5.00",
            tokens=[
                OCRToken(text="FreshMart", confidence=0.96),
                OCRToken(text="INV-101", confidence=0.94),
                OCRToken(text="2026-12-01", confidence=0.95),
                OCRToken(text="Whole Milk 1L", confidence=0.91),
                OCRToken(text="10.00", confidence=0.92),
                OCRToken(text="Bread", confidence=0.90),
                OCRToken(text="5.00", confidence=0.90),
            ],
            mean_confidence=0.93,
            engine_version="fake",
        ),
        OCRResult(
            page_number=2,
            raw_text="Subtotal 15.00\nTax 1.50\nTotal 16.50",
            tokens=[
                OCRToken(text="Subtotal 15.00", confidence=0.95),
                OCRToken(text="Tax 1.50", confidence=0.93),
                OCRToken(text="Total 16.50", confidence=0.97),
            ],
            mean_confidence=0.95,
            engine_version="fake",
        ),
    ]
    imp_ocr = [
        OCRResult(
            page_number=1,
            raw_text="FreshMart Plus\n2026-12-01",
            tokens=[
                OCRToken(text="FreshMart Plus", confidence=0.88),
                OCRToken(text="2026-12-01", confidence=0.91),
            ],
            mean_confidence=0.895,
            engine_version="fake",
        ),
        OCRResult(
            page_number=2,
            raw_text="Subtotal 15.00\nTax 1.50\nTotal 18.50"
            if with_mismatch_and_conflicts
            else "Subtotal 15.00\nTax 1.50\nTotal 16.50",
            tokens=[
                OCRToken(text="Subtotal 15.00", confidence=0.89),
                OCRToken(text="Tax 1.50", confidence=0.85),
                OCRToken(
                    text="Total 18.50" if with_mismatch_and_conflicts else "Total 16.50",
                    confidence=0.82,
                ),
            ],
            mean_confidence=0.85,
            engine_version="fake",
        ),
    ]

    base_res = PipelineResult(
        document_id="sample",
        source_filename="sample.pdf",
        mode=ExecutionMode.BASELINE,
        input_type=InputType.PDF,
        page_count=2,
        ocr_mean_confidence=0.94,
        extracted=base_doc,
        missing_fields=[],
        warnings=[],
        processing_time_ms=11.2,
        preprocessing_applied=[],
        raw_text="\n".join(r.raw_text for r in base_ocr),
    )
    imp_res = PipelineResult(
        document_id="sample",
        source_filename="sample.pdf",
        mode=ExecutionMode.IMPROVED,
        input_type=InputType.PDF,
        page_count=2,
        ocr_mean_confidence=0.87,
        extracted=imp_doc,
        missing_fields=imp_missing,
        warnings=imp_warnings,
        processing_time_ms=19.8,
        preprocessing_applied=["grayscale", "deskew"],
        raw_text="\n".join(r.raw_text for r in imp_ocr),
    )
    conflicts = detect_conflicts(
        base_res,
        imp_res,
        baseline_ocr_results=base_ocr,
        improved_ocr_results=imp_ocr,
    )
    base_conf = (
        score_document_confidence(base_doc, ocr_results=base_ocr, warnings=base_res.warnings)
        if with_confidence
        else None
    )
    imp_conf = (
        score_document_confidence(imp_doc, ocr_results=imp_ocr, warnings=imp_res.warnings)
        if with_confidence
        else None
    )
    return PipelineComparisonResult(
        baseline=base_res,
        improved=imp_res,
        conflicts=conflicts,
        baseline_confidence=base_conf,
        improved_confidence=imp_conf,
    )


def _render_sections_script() -> None:
    """AppTest entrypoint rendering all four comparison sections."""
    import streamlit as st

    from veridoc.frontend import app as fe

    comparison = st.session_state["comparison"]
    fe._render_invoice_section(comparison)
    fe._render_confidence_section(comparison)
    fe._render_validation_section(comparison)
    fe._render_conflicts_section(comparison)


def _render_eval_script() -> None:
    """AppTest entrypoint rendering the evaluation section with custom paths."""
    import streamlit as st

    from veridoc.frontend import app as fe

    fe._render_evaluation_section(
        st.session_state["report_path"],
        st.session_state["reliability_path"],
    )


@pytest.mark.parametrize(
    ("filename", "fmt", "expected_prefix"),
    [
        ("a.png", "PNG", "data:image/png;base64,"),
        ("b.jpg", "JPEG", "data:image/jpeg;base64,"),
        ("c.jpeg", "JPEG", "data:image/jpeg;base64,"),
        ("d.webp", "WEBP", "data:image/webp;base64,"),
        ("e.gif", "GIF", "data:image/gif;base64,"),
        ("f.bmp", "BMP", "data:image/png;base64,"),
        ("g.tif", "TIFF", "data:image/png;base64,"),
        ("h.tiff", "TIFF", "data:image/png;base64,"),
    ],
)
def test_build_image_data_uri_supported_formats(
    filename: str,
    fmt: str,
    expected_prefix: str,
) -> None:
    raw = _make_image_bytes(fmt)
    uri = frontend_app._build_image_data_uri(filename, raw)
    assert uri.startswith(expected_prefix)
    decoded = base64.b64decode(uri.split(",", 1)[1])
    with Image.open(io.BytesIO(decoded)) as img:
        assert img.size == (8, 8)
    if filename.endswith((".bmp", ".tif", ".tiff")):
        assert decoded.startswith(b"\x89PNG\r\n\x1a\n")
    else:
        assert decoded == raw


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("empty.png", b""),
        ("empty.tiff", b""),
        ("corrupt.png", b"not-a-valid-png"),
        ("corrupt.jpg", b"not-a-valid-jpeg"),
        ("corrupt.webp", b"not-a-valid-webp"),
        ("corrupt.tiff", b"not-a-valid-tiff"),
    ],
)
def test_build_image_data_uri_rejects_empty_and_corrupt_images(
    filename: str,
    payload: bytes,
) -> None:
    with pytest.raises((UnidentifiedImageError, OSError)):
        frontend_app._build_image_data_uri(filename, payload)


def test_format_value_and_pages_handle_missing_zero_and_dicts() -> None:
    assert frontend_app._format_value(None) == "null (missing)"
    assert frontend_app._format_value([]) == "[] (no items)"
    assert frontend_app._format_value(0.0) == "0.00"
    assert frontend_app._format_value(42.5) == "42.50"
    assert frontend_app._format_value("FreshMart") == "FreshMart"
    assert frontend_app._format_value([LineItem(name="Tea", quantity=0.0, price=0.0)]) == (
        "Tea (qty: 0.0, price: 0.0)"
    )
    assert frontend_app._format_value([{"name": "Milk", "quantity": None, "price": 12.5}]) == (
        "Milk (qty: null, price: 12.5)"
    )
    assert frontend_app._format_pages([], 2) == "unknown (of 2)"
    assert frontend_app._format_pages([1], 1) == "page 1 (of 1)"
    assert frontend_app._format_pages([1, 2], 3) == "page 1, 2 (of 3)"


def test_collect_validation_failures_covers_pass_warnings_and_arithmetic() -> None:
    clean_res = PipelineResult(
        document_id="c",
        source_filename="c.png",
        mode=ExecutionMode.BASELINE,
        input_type=InputType.IMAGE,
        page_count=1,
        ocr_mean_confidence=0.9,
        extracted=ExtractedDocument(merchant="Store"),
        missing_fields=["invoice_number", "date", "items", "subtotal", "tax", "total"],
        warnings=[],
        processing_time_ms=1.0,
        preprocessing_applied=[],
    )
    clean_conf = score_document_confidence(clean_res.extracted, ocr_results=[], warnings=[])
    assert frontend_app._collect_validation_failures(clean_res, clean_conf) == []

    # Warning + matching doc_conf arithmetic mismatch must not duplicate summary failure.
    warn_res = clean_res.model_copy(
        update={
            "extracted": ExtractedDocument(
                items=[LineItem(name="Pen", quantity=1.0, price=20.0)],
                subtotal=10.0,
                tax=1.0,
                total=15.0,
            ),
            "warnings": [
                "Arithmetic mismatch: subtotal (10.00) + tax (1.00) = 11.00, "
                "but total is 15.00 (diff=4.00).",
                "Dropped invalid line item at index 1: Field required",
                "Unexpected notice",
            ],
        }
    )
    warn_conf = score_document_confidence(
        warn_res.extracted,
        ocr_results=[],
        warnings=warn_res.warnings,
    )
    failures = frontend_app._collect_validation_failures(warn_res, warn_conf)
    messages = [msg for msg, _ in failures]
    assert len(messages) == 4
    assert any(m.startswith("Arithmetic mismatch:") for m in messages)
    assert any("line item" in m.lower() for m in messages)
    assert "Unexpected notice" in messages
    assert "Items sum arithmetic check failed" in messages
    assert "Summary arithmetic check failed" not in messages

    # Summary mismatch with no warning string still reports failure via doc_conf.
    no_warn_mismatch = warn_res.model_copy(update={"warnings": []})
    only_summary_fail = frontend_app._collect_validation_failures(no_warn_mismatch, warn_conf)
    assert [msg for msg, _ in only_summary_fail] == [
        "Summary arithmetic check failed",
        "Items sum arithmetic check failed",
    ]


def test_load_latest_comparison_missing_valid_and_corrupt(tmp_path: Path) -> None:
    missing = tmp_path / "comparison_report.json"
    assert frontend_app.load_latest_comparison(missing) == (None, None)

    gt = {"d1": ExtractedDocument(merchant="Shop", total=10.0)}
    base = evaluate_mode(
        {"d1": ExtractedDocument(merchant="Shop", total=None)},
        gt,
        ExecutionMode.BASELINE,
    )
    imp = evaluate_mode(gt, gt, ExecutionMode.IMPROVED)
    report = compare_modes(base, imp)
    missing.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    loaded, err = frontend_app.load_latest_comparison(missing)
    assert err is None
    assert loaded is not None
    assert loaded.exact_match_delta == 1.0

    missing.write_text("{broken json", encoding="utf-8")
    loaded_bad, err_bad = frontend_app.load_latest_comparison(missing)
    assert loaded_bad is None
    assert err_bad is not None
    assert str(tmp_path) not in err_bad


def test_run_comparison_sanitizes_filename_and_cleans_temp_dir() -> None:
    seen: list[Path] = []
    sample = _build_sample_comparison()

    class FakePipe:
        def compare(self, path: Path) -> PipelineComparisonResult:
            seen.append(path)
            assert path.exists()
            return sample

    result = frontend_app._run_comparison("../../nested/receipt.png", b"data", FakePipe())
    assert result.baseline.source_filename == "sample.pdf"
    assert len(seen) == 1
    assert seen[0].name == "receipt.png"
    assert not seen[0].exists()
    assert not seen[0].parent.exists()


def test_fastapi_compare_response_matches_frontend_comparison_model() -> None:
    sample = _build_sample_comparison()

    class FakePipe:
        def compare(self, _path: Path) -> PipelineComparisonResult:
            return sample

    api_app.dependency_overrides[get_pipeline] = lambda: FakePipe()
    try:
        client = TestClient(api_app)
        resp = client.post(
            "/compare",
            files={"file": ("sample.pdf", b"%PDF-1.4 fake", "application/pdf")},
        )
    finally:
        api_app.dependency_overrides.clear()

    assert resp.status_code == 200
    parsed = PipelineComparisonResult.model_validate(resp.json())
    assert parsed.conflicts.conflict_count == sample.conflicts.conflict_count
    assert parsed.baseline_confidence is not None
    assert parsed.improved_confidence is not None
    assert set(parsed.baseline_confidence.fields.keys()) == {
        "merchant",
        "invoice_number",
        "date",
        "items",
        "subtotal",
        "tax",
        "total",
    }


def test_apptest_renders_all_four_sections_with_conflicts_confidence_and_validation() -> None:
    comparison = _build_sample_comparison(
        with_confidence=True,
        with_mismatch_and_conflicts=True,
    )
    at = AppTest.from_function(_render_sections_script, default_timeout=15)
    at.session_state["comparison"] = comparison
    at.run()

    assert not at.exception
    headers = [h.value for h in at.header]
    assert headers == ["1. Invoice", "2. Confidence", "3. Validation", "4. Conflicts"]

    # Invoice section: unified extraction table [0], base items [1] (imp has []).
    # Confidence section: base conf [2], imp conf [3] (7 rows each).
    assert len(at.dataframe) == 4
    extraction_df = at.dataframe[0].value
    base_items_df = at.dataframe[1].value
    assert list(extraction_df.columns) == ["Field", "Baseline", "Improved", "Status"]
    assert list(extraction_df["Field"]) == [
        "merchant",
        "invoice_number",
        "date",
        "subtotal",
        "tax",
        "total",
        "items",
    ]
    assert list(base_items_df.columns) == ["name", "quantity", "price"]
    assert len(base_items_df) == 2
    inv_row = extraction_df.loc[extraction_df["Field"] == "invoice_number"].iloc[0]
    assert inv_row["Improved"] == "null (missing)"
    assert "Missing" in inv_row["Status"]
    items_row = extraction_df.loc[extraction_df["Field"] == "items"].iloc[0]
    assert items_row["Improved"] == "0 item(s)"
    assert "Missing" in items_row["Status"]
    merchant_row = extraction_df.loc[extraction_df["Field"] == "merchant"].iloc[0]
    assert "Changed" in merchant_row["Status"]
    date_row = extraction_df.loc[extraction_df["Field"] == "date"].iloc[0]
    assert "Match" in date_row["Status"]

    # Confidence tables cover all 7 fields with measurable signals.
    conf_df = at.dataframe[2].value
    assert list(conf_df["field"]) == [
        "merchant",
        "invoice_number",
        "date",
        "items",
        "subtotal",
        "tax",
        "total",
    ]
    for col in (
        "score",
        "present",
        "ocr_conf",
        "matched_tokens",
        "token_texts",
        "format_ok",
        "arithmetic",
        "reasons",
        "warning",
    ):
        assert col in conf_df.columns

    # Validation section shows PASS for baseline and FAIL for improved.
    assert any("Status: PASS" in s.value for s in at.success)
    assert any("Status: FAIL" in e.value for e in at.error)
    assert any("Arithmetic mismatch:" in w.value for w in at.warning)

    # Conflicts section shows exact count, values, OCR evidence, and page numbers.
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Fields in Conflict"] == str(comparison.conflicts.conflict_count)
    assert metric_map["Fields Compared"] == "7"
    assert metric_map["Summary Arithmetic"] in {"Agrees", "Mismatch"}
    all_text = " ".join(x.value for x in at.markdown)
    assert "page 2 (of 2)" in all_text
    assert any("Subtotal 15.00" in t.value or "Total 18.50" in t.value for t in at.text)
    assert any("FreshMart Plus" in m.value for m in at.markdown)


def test_apptest_handles_missing_confidence_and_unknown_pages() -> None:
    base_res = PipelineResult(
        document_id="u",
        source_filename="u.pdf",
        mode=ExecutionMode.BASELINE,
        input_type=InputType.PDF,
        page_count=2,
        ocr_mean_confidence=None,
        extracted=ExtractedDocument(),
        missing_fields=["merchant", "invoice_number", "date", "items", "subtotal", "tax", "total"],
        warnings=[],
        processing_time_ms=1.0,
        preprocessing_applied=[],
    )
    imp_res = base_res.model_copy(update={"mode": ExecutionMode.IMPROVED})
    conflicts = ConflictReport(
        document_id="u",
        source_filename="u.pdf",
        has_conflicts=True,
        conflict_count=1,
        fields=[
            FieldConflict(
                field_name="merchant",
                conflict_detected=True,
                baseline_value=None,
                improved_value="Unknown Store",
                explanation="Merchant differs.",
                evidence=FieldEvidence(
                    baseline=ModeEvidence(matched_text="", matched_from="none", page_count=2),
                    improved=ModeEvidence(
                        matched_text="Unknown Store",
                        matched_from="raw_text",
                        page_numbers=[],
                        page_count=2,
                    ),
                ),
            )
        ],
    )
    comparison = PipelineComparisonResult(
        baseline=base_res,
        improved=imp_res,
        conflicts=conflicts,
        baseline_confidence=None,
        improved_confidence=None,
    )
    at = AppTest.from_function(_render_sections_script, default_timeout=15)
    at.session_state["comparison"] = comparison
    at.run()

    assert not at.exception
    assert sum("Confidence scores are unavailable" in i.value for i in at.info) == 2
    assert any("unknown (of 2)" in m.value for m in at.markdown)
    assert any("(no matching OCR text)" in t.value for t in at.text)
    assert any("N/A" == m.value for m in at.metric)


def test_apptest_evaluation_section_missing_and_valid_report(tmp_path: Path) -> None:
    report_path = tmp_path / "comparison_report.json"
    rel_path = tmp_path / "reliability_report.json"

    at_missing = AppTest.from_function(_render_eval_script, default_timeout=15)
    at_missing.session_state["report_path"] = report_path
    at_missing.session_state["reliability_path"] = rel_path
    at_missing.run()
    assert not at_missing.exception
    assert any("No evaluation report found yet" in i.value for i in at_missing.info)

    gt = {"d1": ExtractedDocument(merchant="Shop", total=10.0)}
    base = evaluate_mode(
        {"d1": ExtractedDocument(merchant="Shop", total=None)},
        gt,
        ExecutionMode.BASELINE,
    )
    imp = evaluate_mode(gt, gt, ExecutionMode.IMPROVED)
    report_path.write_text(compare_modes(base, imp).model_dump_json(indent=2), encoding="utf-8")

    # Missing reliability report shows info note without breaking comparison summary.
    at_valid = AppTest.from_function(_render_eval_script, default_timeout=15)
    at_valid.session_state["report_path"] = report_path
    at_valid.session_state["reliability_path"] = rel_path
    at_valid.run()
    assert not at_valid.exception
    metrics = {m.label: (m.value, m.delta) for m in at_valid.metric}
    assert metrics["Documents"] == ("1", "")
    assert metrics["Baseline Exact Match"] == ("0.0%", "")
    assert metrics["Improved Exact Match"] == ("100.0%", "+100.0%")
    assert len(at_valid.dataframe) == 1
    assert len(at_valid.dataframe[0].value) == 8
    assert any("No reliability report found yet" in i.value for i in at_valid.info)

    # Present reliability report renders VF, HCE, conflicts metrics and HCE table.
    rel_report = ReliabilityReport(
        baseline=ModeReliabilityMetrics(
            mode=ExecutionMode.BASELINE,
            total_documents=1,
            validation_failure_count=1,
            validation_failure_documents=["d1"],
            high_confidence_error_count=1,
            high_confidence_errors=[
                HighConfidenceError(document_id="d1", field_name="merchant", score=0.95)
            ],
        ),
        improved=ModeReliabilityMetrics(
            mode=ExecutionMode.IMPROVED,
            total_documents=1,
            validation_failure_count=0,
            validation_failure_documents=[],
            high_confidence_error_count=0,
            high_confidence_errors=[],
        ),
        conflict_detection=ConflictDetectionSummary(
            conflict_detection_count=2,
            documents_affected_count=1,
            affected_documents=["d1"],
        ),
    )
    rel_path.write_text(rel_report.model_dump_json(indent=2), encoding="utf-8")
    at_rel = AppTest.from_function(_render_eval_script, default_timeout=15)
    at_rel.session_state["report_path"] = report_path
    at_rel.session_state["reliability_path"] = rel_path
    at_rel.run()
    assert not at_rel.exception
    rel_metrics = {m.label: m.value for m in at_rel.metric}
    assert rel_metrics["Validation Failures (Base -> Imp)"] == "1 -> 0"
    assert rel_metrics["High-Conf. Errors >= 0.80 (Base -> Imp)"] == "1 -> 0"
    assert rel_metrics["Conflicts (Affected Docs)"] == "2 (1)"
    assert len(at_rel.dataframe) == 2
    assert list(at_rel.dataframe[1].value.columns) == [
        "mode",
        "document_id",
        "field_name",
        "score",
    ]


def test_load_latest_reliability_missing_and_corrupt(tmp_path: Path) -> None:
    missing = tmp_path / "reliability_report.json"
    assert frontend_app.load_latest_reliability(missing) == (None, None)

    missing.write_text("{corrupt", encoding="utf-8")
    loaded, err = frontend_app.load_latest_reliability(missing)
    assert loaded is None
    assert err is not None
    assert str(tmp_path) not in err


def test_apptest_main_loads_cleanly() -> None:
    at = AppTest.from_file(
        str(Path(frontend_app.__file__).resolve()),
        default_timeout=15,
    )
    at.run()
    assert not at.exception
    assert [t.value for t in at.title] == ["Lensify — Document Intelligence Engine"]
    assert "Upload & Compare Document" in [h.value for h in at.header]
    assert "Latest Evaluation Summary" in [h.value for h in at.header]
    sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
    for dead_anchor in ("#1-invoice", "#2-confidence", "#3-validation", "#4-conflicts"):
        assert dead_anchor not in sidebar_md
    assert "#upload-compare-document" in sidebar_md
    assert "#comparison-results" in sidebar_md
    assert "#latest-evaluation-summary" in sidebar_md


def test_build_pdf_first_page_preview_valid_empty_and_corrupt() -> None:
    import fitz

    with fitz.open() as doc:
        doc.new_page(width=200, height=100).insert_text((20, 40), "Page 1")
        doc.new_page(width=200, height=100).insert_text((20, 40), "Page 2")
        pdf_bytes = doc.tobytes()

    data_uri, page_count = frontend_app._build_pdf_first_page_preview(pdf_bytes)
    assert page_count == 2
    assert data_uri.startswith("data:image/png;base64,")
    decoded = base64.b64decode(data_uri.split(",", 1)[1])
    assert decoded.startswith(b"\x89PNG\r\n\x1a\n")

    with pytest.raises(ValueError, match="empty"):
        frontend_app._build_pdf_first_page_preview(b"")
    with pytest.raises(ValueError, match="corrupted"):
        frontend_app._build_pdf_first_page_preview(b"not-a-pdf")


def test_sync_upload_session_state_clears_on_change_and_removal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_state: dict[str, object] = {}
    monkeypatch.setattr(frontend_app.st, "session_state", fake_state)

    frontend_app._sync_upload_session_state("a.png", b"bytes-1")
    fake_state[frontend_app._SESSION_COMPARISON_KEY] = "cmp-1"
    fake_state[frontend_app._SESSION_ERROR_KEY] = ("error", "boom")

    # Identical file preserves cached comparison and error state across reruns.
    frontend_app._sync_upload_session_state("a.png", b"bytes-1")
    assert fake_state[frontend_app._SESSION_COMPARISON_KEY] == "cmp-1"

    # Different file clears cached comparison and error state.
    frontend_app._sync_upload_session_state("b.png", b"bytes-2")
    assert frontend_app._SESSION_COMPARISON_KEY not in fake_state
    assert frontend_app._SESSION_ERROR_KEY not in fake_state

    # Clearing the uploader clears all keys.
    fake_state[frontend_app._SESSION_COMPARISON_KEY] = "cmp-2"
    frontend_app._sync_upload_session_state(None, b"")
    assert fake_state == {}


def _render_tabbed_results_script() -> None:
    """AppTest entrypoint rendering the summary strip and tabbed results."""
    import streamlit as st

    from veridoc.frontend import app as fe

    fe._render_comparison_results(st.session_state["comparison"])


def test_apptest_tabbed_results_and_summary_strip() -> None:
    comparison = _build_sample_comparison(
        with_confidence=True,
        with_mismatch_and_conflicts=True,
    )
    at = AppTest.from_function(_render_tabbed_results_script, default_timeout=15)
    at.session_state["comparison"] = comparison
    at.run()

    assert not at.exception
    assert [t.label for t in at.tabs] == ["Extraction", "Confidence", "Validation", "Conflicts"]
    all_md = " ".join(m.value for m in at.markdown)
    assert "Conflicts" in all_md
    assert "Validation Status" in all_md
    assert "OCR Confidence" in all_md
    assert "Processing Time" in all_md
    assert "94.0%" in all_md
    assert "87.0%" in all_md

