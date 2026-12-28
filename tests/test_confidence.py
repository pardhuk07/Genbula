"""Unit tests for Member 2 per-field heuristic confidence scoring."""

from __future__ import annotations

import pytest

from veridoc.confidence import (
    SEVEN_FIELDS,
    FieldConfidence,
    score_document_fields,
    score_field,
)
from veridoc.schemas import ExtractedDocument, LineItem, OCRResult, OCRToken


def test_scores_all_seven_fields_with_all_four_signals() -> None:
    doc = ExtractedDocument(
        merchant="FreshMart Grocery",
        invoice_number="INV-2026-0042",
        date="2026-12-10",
        items=[LineItem(name="Whole Milk 1L", quantity=2.0, price=120.0)],
        subtotal=120.0,
        tax=6.0,
        total=126.0,
    )
    ocr = OCRResult(
        page_number=1,
        raw_text="FreshMart Grocery\nINV-2026-0042\n2026-12-10\nWhole Milk 1L\n120.00\n6.00\n126.00",
        tokens=[
            OCRToken(text="FreshMart Grocery", confidence=0.90),
            OCRToken(text="INV-2026-0042", confidence=0.80),
            OCRToken(text="2026-12-10", confidence=0.96),
            OCRToken(text="Whole Milk 1L", confidence=0.84),
            OCRToken(text="120.00", confidence=0.92),
            OCRToken(text="6.00", confidence=0.88),
            OCRToken(text="126.00", confidence=0.94),
        ],
    )
    agreement = {f: 1.0 for f in SEVEN_FIELDS}

    scores = score_document_fields(
        doc,
        ocr_result=ocr,
        multi_pass_agreement=agreement,
        input_quality=0.80,
    )

    assert tuple(scores.keys()) == SEVEN_FIELDS
    for fc in scores.values():
        assert isinstance(fc, FieldConfidence)
        assert fc.is_missing is False
        assert fc.available_signal_count == 4
        assert fc.score is not None and 0.0 <= fc.score <= 1.0

    # Merchant: (0.90 + 1.0 + 1.0 + 0.80) / 4 = 0.925
    assert scores["merchant"].score == pytest.approx(0.925)
    assert scores["merchant"].signals["ocr_confidence"] == pytest.approx(0.90)
    assert scores["merchant"].signals["format_match"] == 1.0
    assert scores["merchant"].signals["multi_pass_agreement"] == 1.0
    assert scores["merchant"].signals["input_quality"] == 0.80


def test_missing_signals_are_excluded_never_treated_as_zero() -> None:
    fc = score_field(
        "total",
        value=215.25,
        ocr_tokens=[],
        multi_pass_agreement=None,
        input_quality=None,
    )
    assert fc.is_missing is False
    assert fc.available_signal_count == 1
    assert fc.signals["ocr_confidence"] is None
    assert fc.signals["format_match"] == 1.0
    assert fc.signals["multi_pass_agreement"] is None
    assert fc.signals["input_quality"] is None
    # Only format_match contributes -> 1.0 / 1 = 1.0 (not 1.0 / 4).
    assert fc.score == 1.0


def test_missing_field_with_no_signals_returns_none_score() -> None:
    fc = score_field("tax", value=None)
    assert fc.is_missing is True
    assert fc.available_signal_count == 0
    assert fc.score is None
    assert all(v is None for v in fc.signals.values())


def test_missing_field_with_external_signal_still_flagged_missing() -> None:
    fc = score_field("invoice_number", value="", multi_pass_agreement=0.5, input_quality=0.9)
    assert fc.is_missing is True
    assert fc.available_signal_count == 2
    assert fc.score == pytest.approx(0.7)


def test_invalid_and_out_of_range_optional_signals_handled_safely() -> None:
    fc = score_field(
        "merchant",
        value="Corner Shop",
        multi_pass_agreement=float("nan"),
        input_quality=1.4,
    )
    assert fc.signals["multi_pass_agreement"] is None
    assert fc.signals["input_quality"] == 1.0
    assert fc.available_signal_count == 2
    assert fc.score == 1.0


def test_format_scores_distinguish_valid_partial_and_invalid_values() -> None:
    bad_date = score_field("date", value="2026-13-45")
    assert bad_date.signals["format_match"] == 0.0

    non_iso_date = score_field("date", value="12 Dec 2026")
    assert non_iso_date.signals["format_match"] == 0.7

    partial_item = score_field(
        "items", value=[{"name": "Bread", "quantity": None, "price": 85.0}]
    )
    assert partial_item.signals["format_match"] == pytest.approx(0.8)

    neg_total = score_field("total", value=-10.0)
    assert neg_total.signals["format_match"] == 0.0


def test_score_document_fields_accepts_dict_and_rejects_bad_input() -> None:
    scores = score_document_fields({"merchant": "Bakery"})
    assert scores["merchant"].is_missing is False
    assert scores["total"].is_missing is True
    assert scores["total"].score is None

    with pytest.raises(ValueError, match="ExtractedDocument or mapping"):
        score_document_fields("not-a-doc")  # type: ignore[arg-type]
