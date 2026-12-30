"""Unit tests for conflict detection (Member 3 / M3-09)."""

from __future__ import annotations

import pytest

from veridoc.conflict_detection import (
    ConflictReport,
    FieldConflict,
    detect_conflicts,
)
from veridoc.schemas import (
    ExecutionMode,
    ExtractedDocument,
    InputType,
    LineItem,
    OCRResult,
    OCRToken,
    PipelineResult,
)


def _make_result(
    mode: ExecutionMode,
    extracted: ExtractedDocument,
    raw_text: str = "",
    page_count: int = 1,
    warnings: list[str] | None = None,
    input_type: InputType = InputType.IMAGE,
) -> PipelineResult:
    """Build a synthetic PipelineResult for offline conflict tests."""
    return PipelineResult(
        document_id="doc_test",
        source_filename="doc_test.png" if input_type == InputType.IMAGE else "doc_test.pdf",
        mode=mode,
        input_type=input_type,
        page_count=page_count,
        ocr_mean_confidence=0.85,
        extracted=extracted,
        missing_fields=[],
        warnings=list(warnings or []),
        processing_time_ms=10.0,
        preprocessing_applied=["grayscale"] if mode == ExecutionMode.IMPROVED else [],
        raw_text=raw_text,
    )


def _field_map(report: ConflictReport) -> dict[str, FieldConflict]:
    return {item.field_name: item for item in report.fields}


def test_detects_invoice_number_conflict_and_never_picks_value() -> None:
    base = _make_result(
        ExecutionMode.BASELINE,
        ExtractedDocument(invoice_number="INV-105"),
        raw_text="Shop Header\nInvoice No: INV-105\nFooter",
    )
    imp = _make_result(
        ExecutionMode.IMPROVED,
        ExtractedDocument(invoice_number="INV-150"),
        raw_text="Shop Header\nInvoice No: INV-150\nFooter",
    )

    report = detect_conflicts(base, imp)
    fmap = _field_map(report)
    inv = fmap["invoice_number"]

    assert report.has_conflicts is True
    assert report.conflict_count == 1
    assert inv.conflict_detected is True
    assert inv.baseline_value == "INV-105"
    assert inv.improved_value == "INV-150"
    assert "INV-105" in inv.explanation and "INV-150" in inv.explanation

    # Matched lines isolated instead of full raw_text, with page number for single page.
    assert inv.evidence.baseline.matched_text == "Invoice No: INV-105"
    assert inv.evidence.baseline.matched_from == "line"
    assert inv.evidence.baseline.page_numbers == [1]
    assert inv.evidence.improved.matched_text == "Invoice No: INV-150"
    assert inv.evidence.improved.matched_from == "line"
    assert inv.evidence.improved.page_numbers == [1]

    # Ensure no field on FieldConflict or ConflictReport chooses a winning value.
    forbidden = {"resolved_value", "selected_value", "winner", "chosen_value", "preferred"}
    assert forbidden.isdisjoint(set(ConflictReport.model_fields.keys()))
    assert forbidden.isdisjoint(set(FieldConflict.model_fields.keys()))


def test_equal_after_normalization_reports_no_conflict() -> None:
    base = _make_result(
        ExecutionMode.BASELINE,
        ExtractedDocument(
            merchant="  Corner   Store  ",
            invoice_number=" inv-001 ",
            date="2026-01-15",
            items=[
                LineItem(name="  Green   Tea ", quantity=2.0, price=10.0),
                LineItem(name="BROWN rice", quantity=1.0, price=5.0),
            ],
            subtotal=15.0,
            tax=1.5,
            total=16.5,
        ),
    )
    imp = _make_result(
        ExecutionMode.IMPROVED,
        ExtractedDocument(
            merchant="corner store",
            invoice_number="INV-001",
            date="2026-01-15",
            items=[
                LineItem(name="brown   rice", quantity=1.0, price=5.0),
                LineItem(name="green tea", quantity=2.0, price=10.0),
            ],
            subtotal=15.0,
            tax=1.5,
            total=16.5,
        ),
    )

    report = detect_conflicts(base, imp)

    assert report.has_conflicts is False
    assert report.conflict_count == 0
    assert all(not f.conflict_detected for f in report.fields)


def test_numeric_tolerance_matches_evaluation_rules() -> None:
    from veridoc.evaluation import _values_match_number

    base = _make_result(
        ExecutionMode.BASELINE,
        ExtractedDocument(subtotal=205.00, tax=10.25, total=105.00),
    )
    imp = _make_result(
        ExecutionMode.IMPROVED,
        ExtractedDocument(subtotal=205.009, tax=10.26, total=105.02),
    )

    report = detect_conflicts(base, imp)
    fmap = _field_map(report)

    assert fmap["subtotal"].conflict_detected is False
    assert fmap["tax"].conflict_detected is False
    assert fmap["total"].conflict_detected is True
    assert fmap["total"].baseline_value == 105.00
    assert fmap["total"].improved_value == 105.02
    assert report.conflict_count == 1

    # Also verify exact parity with evaluation.py at IEEE-754 boundary (100.00 vs 100.01).
    edge_base = _make_result(ExecutionMode.BASELINE, ExtractedDocument(subtotal=100.00))
    edge_imp = _make_result(ExecutionMode.IMPROVED, ExtractedDocument(subtotal=100.01))
    edge_report = detect_conflicts(edge_base, edge_imp)
    assert _field_map(edge_report)["subtotal"].conflict_detected is (
        not _values_match_number(100.00, 100.01)
    )


def test_null_handling_both_null_vs_one_null() -> None:
    base = _make_result(
        ExecutionMode.BASELINE,
        ExtractedDocument(merchant=None, invoice_number=None, tax=None, total=50.0),
    )
    imp = _make_result(
        ExecutionMode.IMPROVED,
        ExtractedDocument(merchant=None, invoice_number="REF-9", tax=5.0, total=None),
    )

    report = detect_conflicts(base, imp)
    fmap = _field_map(report)

    assert fmap["merchant"].conflict_detected is False
    assert fmap["invoice_number"].conflict_detected is True
    assert fmap["invoice_number"].baseline_value is None
    assert fmap["invoice_number"].improved_value == "REF-9"
    assert fmap["tax"].conflict_detected is True
    assert fmap["total"].conflict_detected is True
    assert report.conflict_count == 3


def test_items_conflict_detected_when_items_differ() -> None:
    base = _make_result(
        ExecutionMode.BASELINE,
        ExtractedDocument(items=[LineItem(name="Notebook", quantity=2.0, price=12.0)]),
        raw_text="Notebook 2 12.00\nEnd",
    )
    imp = _make_result(
        ExecutionMode.IMPROVED,
        ExtractedDocument(
            items=[
                LineItem(name="Notebook", quantity=2.0, price=12.0),
                LineItem(name="Pen", quantity=1.0, price=3.0),
            ]
        ),
        raw_text="Notebook 2 12.00\nPen 1 3.00\nEnd",
    )

    report = detect_conflicts(base, imp)
    items_conflict = _field_map(report)["items"]

    assert items_conflict.conflict_detected is True
    assert len(items_conflict.baseline_value) == 1
    assert len(items_conflict.improved_value) == 2
    assert "Notebook 2 12.00" in items_conflict.evidence.baseline.matched_text
    assert "Pen 1 3.00" in items_conflict.evidence.improved.matched_text


def test_token_level_multipage_evidence_and_raw_text_fallback_and_warnings() -> None:
    base_pages = [
        OCRResult(
            page_number=1,
            raw_text="Header Line",
            tokens=[OCRToken(text="Header", confidence=0.9)],
        ),
        OCRResult(
            page_number=2,
            raw_text="Grand Total: 1,250.00",
            tokens=[OCRToken(text="1,250.00", confidence=0.72)],
        ),
    ]
    imp_pages = [
        OCRResult(
            page_number=1,
            raw_text="Header Line",
            tokens=[OCRToken(text="Header", confidence=0.95)],
        ),
        OCRResult(
            page_number=2,
            raw_text="Unrelated noisy line",
            tokens=[OCRToken(text="Unrelated", confidence=0.60)],
        ),
    ]

    base = _make_result(
        ExecutionMode.BASELINE,
        ExtractedDocument(total=1250.0),
        raw_text="Header Line\nGrand Total: 1,250.00",
        page_count=2,
        warnings=["Arithmetic mismatch from validator."],
        input_type=InputType.PDF,
    )
    imp = _make_result(
        ExecutionMode.IMPROVED,
        ExtractedDocument(total=1280.0),
        raw_text="Header Line\nUnrelated noisy line",
        page_count=2,
        warnings=["Improved warning preserved."],
        input_type=InputType.PDF,
    )

    report = detect_conflicts(
        base,
        imp,
        baseline_ocr_results=base_pages,
        improved_ocr_results=imp_pages,
    )
    total_ev = _field_map(report)["total"].evidence

    # Baseline matched exact token on page 2.
    assert total_ev.baseline.matched_from == "token"
    assert total_ev.baseline.matched_text == "1,250.00"
    assert total_ev.baseline.page_numbers == [2]
    assert total_ev.baseline.page_count == 2

    # Improved had no matching token or line, so it fell back to full raw_text.
    assert total_ev.improved.matched_from == "raw_text"
    assert total_ev.improved.matched_text == "Header Line\nUnrelated noisy line"
    assert total_ev.improved.page_numbers == [1, 2]

    # Existing validation warnings are surfaced verbatim without recomputing validation.
    assert report.baseline_warnings == ["Arithmetic mismatch from validator."]
    assert report.improved_warnings == ["Improved warning preserved."]


def test_multipage_without_ocr_results_does_not_fabricate_page_number() -> None:
    base = _make_result(
        ExecutionMode.BASELINE,
        ExtractedDocument(invoice_number="ID-1"),
        raw_text="Ref: ID-1\nDone",
        page_count=2,
        input_type=InputType.PDF,
    )
    imp = _make_result(
        ExecutionMode.IMPROVED,
        ExtractedDocument(invoice_number="ID-2"),
        raw_text="Ref: ID-2\nDone",
        page_count=2,
        input_type=InputType.PDF,
    )

    report = detect_conflicts(base, imp)
    inv_ev = _field_map(report)["invoice_number"].evidence

    assert inv_ev.baseline.matched_text == "Ref: ID-1"
    assert inv_ev.baseline.page_numbers == []
    assert inv_ev.baseline.page_count == 2


def test_detect_conflicts_rejects_wrong_modes() -> None:
    base = _make_result(ExecutionMode.BASELINE, ExtractedDocument())
    imp = _make_result(ExecutionMode.IMPROVED, ExtractedDocument())

    with pytest.raises(ValueError, match="mode='baseline'"):
        detect_conflicts(imp, imp)
    with pytest.raises(ValueError, match="mode='improved'"):
        detect_conflicts(base, base)


def test_numeric_evidence_respects_digit_boundaries() -> None:
    """Regression: subtotal=8.0 or item price=18.0 must not match dates/phones/18.00."""
    base_pages = [
        OCRResult(
            page_number=1,
            raw_text="Date:2026-12-08\nPh:555-0189\n18.00\ne8.00\n8.00\nTotal: 52.00.",
            tokens=[
                OCRToken(text="Date:2026-12-08", confidence=0.95),
                OCRToken(text="Ph:555-0189", confidence=0.95),
                OCRToken(text="18.00", confidence=0.95),
                OCRToken(text="e8.00", confidence=0.95),
                OCRToken(text="8.00", confidence=0.95),
                OCRToken(text="52.00.", confidence=0.95),
            ],
        )
    ]
    base = _make_result(
        ExecutionMode.BASELINE,
        ExtractedDocument(
            subtotal=8.0,
            total=52.0,
            items=[LineItem(name="Part A", quantity=1.0, price=18.0)],
        ),
        raw_text=base_pages[0].raw_text,
    )
    imp = _make_result(ExecutionMode.IMPROVED, ExtractedDocument(), raw_text="")

    report = detect_conflicts(base, imp, baseline_ocr_results=base_pages)
    fmap = _field_map(report)

    assert fmap["subtotal"].evidence.baseline.matched_text == "e8.00\n8.00"
    assert fmap["items"].evidence.baseline.matched_text == "18.00"
    assert fmap["total"].evidence.baseline.matched_text == "52.00."
