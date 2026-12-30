"""Unit tests for ground-truth-free field confidence scoring (M3-10b)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from veridoc.confidence import (
    ARITHMETIC_UNAVAILABLE_SCORE,
    NO_TOKEN_MATCH_CAP,
    W_ARITHMETIC,
    W_FORMAT,
    W_OCR,
    DocumentConfidence,
    FieldConfidence,
    HeuristicFieldConfidence,
    normalize_image_quality,
    score_document_confidence,
    score_document_fields,
    score_field,
)
from veridoc.pipeline import VeriDocPipeline
from veridoc.schemas import (
    ExtractedDocument,
    IngestedDocument,
    IngestedPage,
    InputType,
    LineItem,
    OCRResult,
    OCRToken,
)
from veridoc.validation import TOP_LEVEL_FIELDS


def _tok(text: str, conf: float, y: float = 10.0) -> OCRToken:
    return OCRToken(
        text=text,
        confidence=conf,
        bbox=[[0.0, y], [100.0, y], [100.0, y + 12.0], [0.0, y + 12.0]],
    )


def _sample_doc() -> ExtractedDocument:
    return ExtractedDocument(
        merchant="Acme Coffee",
        invoice_number="INV-1001",
        date="2025-03-15",
        items=[
            LineItem(name="Espresso", quantity=1.0, price=60.0),
            LineItem(name="Bagel", quantity=1.0, price=40.0),
        ],
        subtotal=100.0,
        tax=10.0,
        total=110.0,
    )


def _sample_ocr(
    merchant_conf: float = 0.96,
    inv_conf: float = 0.95,
    date_conf: float = 0.94,
    item_conf: float = 0.92,
    subtotal_conf: float = 0.93,
    tax_conf: float = 0.91,
    total_conf: float = 0.98,
) -> OCRResult:
    tokens = [
        _tok("Acme Coffee", merchant_conf, y=10.0),
        _tok("Invoice No: INV-1001", inv_conf, y=30.0),
        _tok("Date: 2025-03-15", date_conf, y=50.0),
        _tok("Espresso 1 60.00", item_conf, y=80.0),
        _tok("Bagel 1 40.00", item_conf, y=100.0),
        _tok("Subtotal: 100.00", subtotal_conf, y=130.0),
        _tok("Tax 10%: 10.00", tax_conf, y=150.0),
        _tok("Total: 110.00", total_conf, y=170.0),
    ]
    mean_conf = sum(t.confidence for t in tokens) / len(tokens)
    return OCRResult(
        page_number=1,
        raw_text="\n".join(t.text for t in tokens),
        tokens=tokens,
        mean_confidence=mean_conf,
    )


def test_scores_all_seven_fields_with_exact_formula() -> None:
    doc = _sample_doc()
    ocr = _sample_ocr()
    result = score_document_confidence(doc, ocr_results=ocr)

    assert isinstance(result, DocumentConfidence)
    assert tuple(result.fields.keys()) == TOP_LEVEL_FIELDS
    assert result.arithmetic_agrees is True

    merchant = result.fields["merchant"]
    assert isinstance(merchant, FieldConfidence)
    expected_merchant = round((W_OCR * 0.96 + W_FORMAT * 1.0) / (W_OCR + W_FORMAT), 4)
    assert merchant.score == pytest.approx(expected_merchant, abs=1e-4)
    assert merchant.signals.present is True
    assert merchant.signals.ocr_token_confidence == pytest.approx(0.96, abs=1e-4)
    assert merchant.signals.format_match is True
    assert merchant.signals.arithmetic_agrees is None
    assert merchant.signals.matched_token_count == 1

    total = result.fields["total"]
    expected_total = round(W_OCR * 0.98 + W_FORMAT * 1.0 + W_ARITHMETIC * 1.0, 4)
    assert total.score == pytest.approx(expected_total, abs=1e-4)
    assert total.signals.arithmetic_agrees is True
    assert total.signals.arithmetic_score == 1.0
    assert total.signals.matched_token_texts == ["Total: 110.00"]

    items = result.fields["items"]
    expected_items = round(W_OCR * 0.92 + W_FORMAT * 1.0 + W_ARITHMETIC * 1.0, 4)
    assert items.score == pytest.approx(expected_items, abs=1e-4)
    assert items.signals.arithmetic_agrees is True

    expected_mean = round(sum(f.score for f in result.fields.values()) / 7.0, 4)
    assert result.mean_score == pytest.approx(expected_mean, abs=1e-4)


def test_uses_matching_token_confidence_not_document_mean() -> None:
    doc = _sample_doc()
    ocr = _sample_ocr(
        merchant_conf=0.99,
        inv_conf=0.99,
        date_conf=0.99,
        item_conf=0.99,
        subtotal_conf=0.99,
        tax_conf=0.99,
        total_conf=0.30,
    )
    assert ocr.mean_confidence > 0.85

    result = score_document_confidence(doc, ocr_results=ocr)
    total = result.fields["total"]
    assert total.signals.ocr_token_confidence == pytest.approx(0.30, abs=1e-4)
    expected_total = round(W_OCR * 0.30 + W_FORMAT * 1.0 + W_ARITHMETIC * 1.0, 4)
    assert total.score == pytest.approx(expected_total, abs=1e-4)
    assert result.fields["merchant"].score > total.score


def test_missing_fields_score_zero_and_record_reason() -> None:
    empty = ExtractedDocument()
    result = score_document_confidence(empty, ocr_results=_sample_ocr())

    assert result.mean_score == 0.0
    assert result.arithmetic_agrees is None
    for name in TOP_LEVEL_FIELDS:
        fc = result.fields[name]
        assert fc.score == 0.0
        assert fc.signals.present is False
        assert fc.signals.ocr_token_confidence is None
        assert fc.signals.matched_token_count == 0
        assert "missing_value" in fc.signals.reasons


def test_no_matching_token_caps_score_and_records_reason() -> None:
    doc = _sample_doc()
    unrelated_ocr = OCRResult(
        page_number=1,
        raw_text="Unrelated text 999.99",
        tokens=[_tok("Unrelated text 999.99", 0.99)],
        mean_confidence=0.99,
    )
    result = score_document_confidence(doc, ocr_results=unrelated_ocr)

    for name in TOP_LEVEL_FIELDS:
        fc = result.fields[name]
        assert fc.score <= NO_TOKEN_MATCH_CAP
        assert fc.signals.ocr_token_confidence is None
        assert fc.signals.matched_token_count == 0
        assert "no_matching_ocr_token" in fc.signals.reasons


def test_no_ocr_tokens_available_caps_score_and_records_reason() -> None:
    result = score_document_confidence(_sample_doc(), ocr_results=None)
    for name in TOP_LEVEL_FIELDS:
        fc = result.fields[name]
        assert fc.score <= NO_TOKEN_MATCH_CAP
        assert "no_ocr_tokens_available" in fc.signals.reasons


def test_arithmetic_mismatch_penalizes_summary_and_items_and_records_warning() -> None:
    doc = _sample_doc().model_copy(update={"total": 125.0, "subtotal": 90.0})
    ocr = OCRResult(
        page_number=1,
        raw_text="test",
        tokens=[
            _tok("Acme Coffee", 0.95, y=10.0),
            _tok("Invoice No: INV-1001", 0.95, y=30.0),
            _tok("Date: 2025-03-15", 0.95, y=50.0),
            _tok("Espresso 1 60.00", 0.95, y=80.0),
            _tok("Bagel 1 40.00", 0.95, y=100.0),
            _tok("Subtotal: 90.00", 0.95, y=130.0),
            _tok("Tax: 10.00", 0.95, y=150.0),
            _tok("Total: 125.00", 0.95, y=170.0),
        ],
        mean_confidence=0.95,
    )
    warning_msg = (
        "Arithmetic mismatch: subtotal (90.00) + tax (10.00) = 100.00, "
        "but total is 125.00."
    )
    result = score_document_confidence(doc, ocr_results=ocr, warnings=[warning_msg])

    assert result.arithmetic_agrees is False
    for name in ("subtotal", "tax", "total"):
        fc = result.fields[name]
        assert fc.signals.arithmetic_agrees is False
        assert fc.signals.arithmetic_score == 0.0
        assert fc.signals.validation_warning == warning_msg
        assert "arithmetic_mismatch" in fc.signals.reasons
        expected = round(W_OCR * 0.95 + W_FORMAT * 1.0 + W_ARITHMETIC * 0.0, 4)
        assert fc.score == pytest.approx(expected, abs=1e-4)

    items_fc = result.fields["items"]
    assert items_fc.signals.arithmetic_agrees is False
    assert "items_sum_mismatch" in items_fc.signals.reasons


def test_arithmetic_unavailable_uses_neutral_score() -> None:
    doc = ExtractedDocument(total=110.0)
    ocr = OCRResult(page_number=1, raw_text="Total: 110.00", tokens=[_tok("Total: 110.00", 0.90)])
    result = score_document_confidence(doc, ocr_results=ocr)

    total = result.fields["total"]
    assert total.signals.arithmetic_agrees is None
    assert total.signals.arithmetic_score == ARITHMETIC_UNAVAILABLE_SCORE
    assert "arithmetic_check_unavailable" in total.signals.reasons
    expected = round(W_OCR * 0.90 + W_FORMAT * 1.0 + W_ARITHMETIC * ARITHMETIC_UNAVAILABLE_SCORE, 4)
    assert total.score == pytest.approx(expected, abs=1e-4)


def test_format_checks_and_non_iso_date() -> None:
    doc = ExtractedDocument(
        merchant="INVOICE",
        invoice_number="ABCDEF",
        date="15/03/2025",
        total=10.123,
    )
    ocr = OCRResult(
        page_number=1,
        raw_text="INVOICE\nABCDEF\n15/03/2025\nTotal 10.123",
        tokens=[
            _tok("INVOICE", 0.90, y=10.0),
            _tok("ABCDEF", 0.90, y=30.0),
            _tok("15/03/2025", 0.90, y=50.0),
            _tok("Total 10.123", 0.90, y=70.0),
        ],
    )
    result = score_document_confidence(doc, ocr_results=ocr)

    assert result.fields["merchant"].signals.format_match is False
    assert "format_mismatch" in result.fields["merchant"].signals.reasons
    assert result.fields["invoice_number"].signals.format_match is False
    assert "format_mismatch" in result.fields["invoice_number"].signals.reasons
    assert result.fields["date"].signals.format_match is True
    assert result.fields["date"].signals.format_score == 0.75
    assert "non_iso_date_format" in result.fields["date"].signals.reasons
    assert result.fields["total"].signals.format_match is False
    assert "format_mismatch" in result.fields["total"].signals.reasons


def test_summary_label_disambiguation_and_separate_label_amount_tokens() -> None:
    doc = ExtractedDocument(subtotal=100.0, tax=10.0, total=100.0)
    ocr = OCRResult(
        page_number=1,
        raw_text="",
        tokens=[
            _tok("Subtotal", 0.99, y=10.0),
            _tok("100.00", 0.97, y=10.0),
            _tok("Tax 10%", 0.99, y=30.0),
            _tok("10.00", 0.88, y=30.0),
            _tok("Total", 0.99, y=50.0),
            _tok("100.00", 0.52, y=50.0),
        ],
    )
    result = score_document_confidence(doc, ocr_results=ocr)

    assert result.fields["subtotal"].signals.ocr_token_confidence == pytest.approx(0.97, abs=1e-4)
    assert result.fields["tax"].signals.ocr_token_confidence == pytest.approx(0.88, abs=1e-4)
    assert result.fields["total"].signals.ocr_token_confidence == pytest.approx(0.52, abs=1e-4)


def test_percentage_token_not_matched_as_tax_amount() -> None:
    doc = ExtractedDocument(tax=18.0)
    ocr = OCRResult(
        page_number=1,
        raw_text="GST 18%",
        tokens=[_tok("GST 18%", 0.99)],
    )
    result = score_document_confidence(doc, ocr_results=ocr)

    assert result.fields["tax"].signals.matched_token_count == 0
    assert result.fields["tax"].score <= NO_TOKEN_MATCH_CAP
    assert "no_matching_ocr_token" in result.fields["tax"].signals.reasons


def test_ocr_digit_confusion_and_multipage_tokens_supported() -> None:
    doc = ExtractedDocument(merchant="Cafe Luna", total=100.0)
    page1 = OCRResult(page_number=1, raw_text="Cafe Luna", tokens=[_tok("Cafe Luna", 0.92)])
    page2 = OCRResult(page_number=2, raw_text="Total 1OO.00", tokens=[_tok("Total 1OO.00", 0.65)])

    result = score_document_confidence(doc, ocr_results=[page1, page2])
    assert result.fields["merchant"].signals.ocr_token_confidence == pytest.approx(0.92, abs=1e-4)
    assert result.fields["total"].signals.ocr_token_confidence == pytest.approx(0.65, abs=1e-4)
    assert "ocr_digit_confusion_normalized" in result.fields["total"].signals.reasons


def test_does_not_mutate_extracted_document() -> None:
    doc = _sample_doc()
    before = doc.model_dump()
    score_document_confidence(doc, ocr_results=_sample_ocr())
    assert doc.model_dump() == before


def test_invoice_number_word_boundary_prevents_substring_false_match() -> None:
    doc = ExtractedDocument(invoice_number="123")
    ocr = OCRResult(
        page_number=1,
        raw_text="Invoice No: INV-12345",
        tokens=[_tok("Invoice No: INV-12345", 0.99)],
    )
    result = score_document_confidence(doc, ocr_results=ocr)
    assert result.fields["invoice_number"].signals.matched_token_count == 0
    assert result.fields["invoice_number"].score <= NO_TOKEN_MATCH_CAP


def test_pipeline_compare_exposes_per_mode_confidence() -> None:
    class _FakeLoader:
        def load_document(self, file_path: Path) -> IngestedDocument:
            img = np.full((10, 10, 3), 255, dtype=np.uint8)
            return IngestedDocument(
                source_path=str(file_path),
                input_type=InputType.IMAGE,
                pages=[IngestedPage(page_number=1, image=img, source_path=str(file_path))],
            )

    class _FakePreprocessor:
        def preprocess_image(
            self,
            image: Any,
            config: dict[str, Any] | None = None,
        ) -> tuple[Any, list[str]]:
            return np.full_like(image, 128), ["grayscale"]

    class _FakeOCR:
        def run(self, image: Any, page_number: int = 1) -> OCRResult:
            is_improved = int(image[0, 0, 0]) == 128
            return _sample_ocr(total_conf=0.97 if is_improved else 0.55)

    pipeline = VeriDocPipeline(
        document_loader=_FakeLoader(),
        preprocessor=_FakePreprocessor(),
        ocr_engine=_FakeOCR(),
    )
    comparison = pipeline.compare(Path("sample_receipt.png"))

    assert comparison.baseline_confidence is not None
    assert comparison.improved_confidence is not None
    base_total_conf = comparison.baseline_confidence.fields["total"].signals.ocr_token_confidence
    imp_total_conf = comparison.improved_confidence.fields["total"].signals.ocr_token_confidence
    assert base_total_conf == pytest.approx(0.55, abs=1e-4)
    assert imp_total_conf == pytest.approx(0.97, abs=1e-4)
    assert (
        comparison.improved_confidence.fields["total"].score
        > comparison.baseline_confidence.fields["total"].score
    )


def test_footer_note_with_prefix_ignored_for_total_evidence() -> None:
    note_line = "Note: Deliberate wrong printed total sample (45.00 + 3.60 != 58.60)."
    doc = ExtractedDocument(subtotal=45.0, tax=3.6, total=58.6)

    # Split label/value tokens plus a high-confidence Note line.
    ocr_split = OCRResult(
        page_number=1,
        raw_text=note_line,
        tokens=[
            _tok("Total", 0.99, y=50.0),
            _tok("$58.60", 0.62, y=50.0),
            _tok(note_line, 0.98, y=90.0),
        ],
    )
    res_split = score_document_confidence(doc, ocr_results=ocr_split)
    assert res_split.fields["total"].signals.matched_token_texts == ["$58.60"]
    assert res_split.fields["total"].signals.ocr_token_confidence == pytest.approx(0.62, abs=1e-4)

    # Combined real label/value token plus the Note line.
    ocr_combined = OCRResult(
        page_number=1,
        raw_text=note_line,
        tokens=[
            _tok("Total $58.60", 0.71, y=50.0),
            _tok(note_line, 0.98, y=90.0),
        ],
    )
    res_combined = score_document_confidence(doc, ocr_results=ocr_combined)
    assert res_combined.fields["total"].signals.matched_token_texts == ["Total $58.60"]

    # Note line alone must not match at all.
    ocr_note_only = OCRResult(
        page_number=1,
        raw_text=note_line,
        tokens=[_tok(note_line, 0.98, y=90.0)],
    )
    res_note_only = score_document_confidence(doc, ocr_results=ocr_note_only)
    assert res_note_only.fields["total"].signals.matched_token_count == 0
    assert "no_matching_ocr_token" in res_note_only.fields["total"].signals.reasons


def test_footer_equations_without_note_prefix_ignored_for_summary_fields() -> None:
    subtotal_footer = "Deliberate item-to-subtotal mismatch (items sum 1200.00 != 1100.00)."
    total_footer = "Missing invoice number and wrong printed total (40+8 != 52)."
    tax_footer = "Estimated tax difference explained (5.00 + 3.00 != 8.00)."
    doc = ExtractedDocument(subtotal=1100.0, tax=8.0, total=52.0)

    # Footer lines alone produce zero matches across subtotal, tax, and total.
    ocr_footers_only = OCRResult(
        page_number=1,
        raw_text="",
        tokens=[
            _tok(subtotal_footer, 0.99, y=100.0),
            _tok(total_footer, 0.99, y=120.0),
            _tok(tax_footer, 0.99, y=140.0),
            _tok("Note: wrong printed total", 0.99, y=160.0),
            _tok("(40+8 != 52)", 0.99, y=160.0),
        ],
    )
    res_only = score_document_confidence(doc, ocr_results=ocr_footers_only)
    for field_name in ("subtotal", "tax", "total"):
        assert res_only.fields[field_name].signals.matched_token_count == 0
        assert "no_matching_ocr_token" in res_only.fields[field_name].signals.reasons

    # Real summary lines win and footers are excluded even with higher OCR conf.
    ocr_with_real = OCRResult(
        page_number=1,
        raw_text="",
        tokens=[
            _tok("Subtotal: ₹1,100.00", 0.70, y=20.0),
            _tok("Tax (8%) $8.00", 0.72, y=40.0),
            _tok("Total: €52.00", 0.74, y=60.0),
            _tok(subtotal_footer, 0.99, y=100.0),
            _tok(tax_footer, 0.99, y=120.0),
            _tok(total_footer, 0.99, y=140.0),
        ],
    )
    res_real = score_document_confidence(doc, ocr_results=ocr_with_real)
    assert res_real.fields["subtotal"].signals.matched_token_texts == ["Subtotal: ₹1,100.00"]
    assert res_real.fields["tax"].signals.matched_token_texts == ["Tax (8%) $8.00"]
    assert res_real.fields["total"].signals.matched_token_texts == ["Total: €52.00"]


def test_merchant_punctuation_artifacts_and_no_arithmetic_check_signal() -> None:
    for bad_merchant in ("Redwood Office Essentials.", "Pinewood Hardware Co.."):
        doc = ExtractedDocument(merchant=bad_merchant)
        ocr = OCRResult(page_number=1, raw_text=bad_merchant, tokens=[_tok(bad_merchant, 0.99)])
        res = score_document_confidence(doc, ocr_results=ocr)
        m = res.fields["merchant"]
        assert m.signals.format_match is False
        assert m.score < 0.80
        assert "format_mismatch" in m.signals.reasons
        assert "ocr_punctuation_artifact" in m.signals.reasons
        assert "no_arithmetic_check" in m.signals.reasons

    # Legitimate business abbreviation ending with a single dot remains valid.
    valid_doc = ExtractedDocument(
        merchant="Pinewood Hardware Co.",
        invoice_number="PW-618",
        date="2026-12-01",
    )
    valid_ocr = OCRResult(
        page_number=1,
        raw_text="",
        tokens=[
            _tok("Pinewood Hardware Co.", 0.96, y=10.0),
            _tok("Invoice: PW-618", 0.95, y=30.0),
            _tok("Date: 2026-12-01", 0.95, y=50.0),
        ],
    )
    valid_res = score_document_confidence(valid_doc, ocr_results=valid_ocr)
    assert valid_res.fields["merchant"].signals.format_match is True
    for name in ("merchant", "invoice_number", "date"):
        assert "no_arithmetic_check" in valid_res.fields[name].signals.reasons


def test_item_ocr_artifacts_and_table_header_noise_penalized() -> None:
    bad_doc = ExtractedDocument(
        items=[
            LineItem(name="Greek.Yogurt Cup", quantity=1.0, price=6.2),
            LineItem(name="Ceramic Food Bow!", quantity=1.0, price=12.0),
            LineItem(name="Item Description 3", quantity=1.0, price=180.0),
        ],
        subtotal=198.2,
    )
    bad_ocr = OCRResult(
        page_number=1,
        raw_text="",
        tokens=[
            _tok("Greek.Yogurt Cup 6.20", 0.99, y=10.0),
            _tok("Ceramic Food Bow! 12.00", 0.99, y=30.0),
            _tok("Item Description 3 180.00", 0.99, y=50.0),
        ],
    )
    bad_res = score_document_confidence(bad_doc, ocr_results=bad_ocr)
    items_fc = bad_res.fields["items"]
    assert items_fc.signals.format_match is False
    assert items_fc.signals.format_score == 0.0
    assert items_fc.score < 0.80
    assert "format_mismatch" in items_fc.signals.reasons
    assert "ocr_punctuation_artifact" in items_fc.signals.reasons
    assert "table_header_noise" in items_fc.signals.reasons

    # Legitimate numeric decimal and unit abbreviation stay valid.
    good_doc = ExtractedDocument(
        items=[
            LineItem(name="Whole Milk 1.5L", quantity=1.0, price=5.0),
            LineItem(name="Basmati Rice 5 lb.", quantity=1.0, price=10.0),
        ],
        subtotal=15.0,
    )
    good_ocr = OCRResult(
        page_number=1,
        raw_text="",
        tokens=[
            _tok("Whole Milk 1.5L 5.00", 0.96, y=10.0),
            _tok("Basmati Rice 5 lb. 10.00", 0.96, y=30.0),
        ],
    )
    good_res = score_document_confidence(good_doc, ocr_results=good_ocr)
    assert good_res.fields["items"].signals.format_match is True

# --- Member 2 heuristic scoring & image-quality normalization tests ---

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
    agreement = {f: 1.0 for f in TOP_LEVEL_FIELDS}

    scores = score_document_fields(
        doc,
        ocr_result=ocr,
        multi_pass_agreement=agreement,
        input_quality=0.80,
    )

    assert tuple(scores.keys()) == TOP_LEVEL_FIELDS
    for fc in scores.values():
        assert isinstance(fc, HeuristicFieldConfidence)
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


def test_normalize_image_quality_all_four_metrics_object_and_dict() -> None:
    ideal = SimpleNamespace(
        blur_variance=200.0,
        skew_degrees=0.0,
        contrast_stddev=75.0,
        brightness_mean=200.0,
    )
    assert normalize_image_quality(ideal) == 1.0

    # Partial known values:
    # blur=75/150=0.5, skew=3/15=0.2 -> 0.8, contrast=30/60=0.5, brightness=70/140=0.5
    # mean = (0.5 + 0.8 + 0.5 + 0.5) / 4 = 0.575
    typical = {
        "blur_variance": 75.0,
        "skew_degrees": -3.0,
        "contrast_stddev": 30.0,
        "brightness_mean": 70.0,
    }
    assert normalize_image_quality(typical) == pytest.approx(0.575)


def test_normalize_image_quality_excludes_missing_metrics_and_handles_all_missing() -> None:
    # Only skew=0 (1.0) and blur=75 (0.5) available -> mean = 0.75 (not 0.375).
    partial = {"blur_variance": 75.0, "skew_degrees": 0.0}
    assert normalize_image_quality(partial) == pytest.approx(0.75)

    assert normalize_image_quality(None) is None
    assert normalize_image_quality({}) is None
    assert (
        normalize_image_quality(
            {
                "blur_variance": None,
                "skew_degrees": None,
                "contrast_stddev": None,
                "brightness_mean": None,
            }
        )
        is None
    )


def test_normalize_image_quality_rejects_invalid_non_finite_and_out_of_domain() -> None:
    bad = {
        "blur_variance": float("nan"),
        "skew_degrees": float("inf"),
        "contrast_stddev": -5.0,
        "brightness_mean": 300.0,
    }
    assert normalize_image_quality(bad) is None

    mixed = {
        "blur_variance": True,
        "skew_degrees": "bad",
        "contrast_stddev": -1.0,
        "brightness_mean": 180.0,  # valid -> 1.0
    }
    assert normalize_image_quality(mixed) == 1.0


def test_normalize_image_quality_boundaries_always_in_unit_interval() -> None:
    samples = [
        {"blur_variance": 0.0, "skew_degrees": 45.0, "contrast_stddev": 0.0, "brightness_mean": 0.0},
        {"blur_variance": 0.0, "skew_degrees": -15.0, "contrast_stddev": 0.0, "brightness_mean": 255.0},
        {"blur_variance": 150.0, "skew_degrees": 0.0, "contrast_stddev": 60.0, "brightness_mean": 140.0},
        {"blur_variance": 5000.0, "skew_degrees": 0.0, "contrast_stddev": 128.0, "brightness_mean": 235.0},
    ]
    assert normalize_image_quality(samples[0]) == 0.0
    assert normalize_image_quality(samples[1]) == 0.0
    assert normalize_image_quality(samples[2]) == 1.0
    assert normalize_image_quality(samples[3]) == 1.0

    # Integrate cleanly into score_field without breaking existing API.
    quality_score = normalize_image_quality({"blur_variance": 150.0, "skew_degrees": 0.0})
    fc = score_field("total", value=100.0, input_quality=quality_score)
    assert fc.signals["input_quality"] == 1.0
    assert fc.score == 1.0
