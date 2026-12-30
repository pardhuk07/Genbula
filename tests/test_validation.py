"""Unit tests for Pydantic validation layer (Member 2 / M2-06, M2-07)."""

from __future__ import annotations

from veridoc.schemas import ExtractionResult
from veridoc.validation import run_validation_checks, validate_extracted_data


def test_valid_complete_document_passes_all_checks() -> None:
    raw = {
        "merchant": "FreshMart Grocery",
        "invoice_number": "INV-2026-0042",
        "date": "2026-12-10",
        "items": [
            {"name": "Whole Milk 1L", "quantity": 2.0, "price": 120.0},
            {"name": "Sourdough Bread", "quantity": 1.0, "price": 85.0},
        ],
        "subtotal": 205.0,
        "tax": 10.25,
        "total": 215.25,
    }
    result, checks = run_validation_checks(raw)
    wrapped = validate_extracted_data(raw, raw_text="sample ocr")

    assert isinstance(wrapped, ExtractionResult)
    assert wrapped.document.total == 215.25
    assert wrapped.missing_fields == []
    assert wrapped.warnings == []
    assert wrapped.raw_text == "sample ocr"
    assert result.missing_fields == []
    assert all(checks.values())


def test_arithmetic_tolerance_passes_within_0_05_and_fails_above() -> None:
    within_res, within_checks = run_validation_checks(
        {
            "merchant": "Shop",
            "invoice_number": "INV-1",
            "date": "2026-12-10",
            "subtotal": 100.0,
            "tax": 5.0,
            "total": 105.04,
        }
    )
    assert within_checks["subtotal_plus_tax_matches_total"] is True
    assert within_res.warnings == []
    assert within_res.document.total == 105.04

    mismatch_res, mismatch_checks = run_validation_checks(
        {
            "merchant": "Shop",
            "invoice_number": "INV-1",
            "date": "2026-12-10",
            "subtotal": 100.0,
            "tax": 5.0,
            "total": 110.0,
        }
    )
    assert mismatch_checks["subtotal_plus_tax_matches_total"] is False
    assert any("Arithmetic mismatch" in w for w in mismatch_res.warnings)
    # Never overwrite extracted values.
    assert mismatch_res.document.subtotal == 100.0
    assert mismatch_res.document.tax == 5.0
    assert mismatch_res.document.total == 110.0


def test_missing_optional_fields_are_not_type_errors() -> None:
    result, checks = run_validation_checks(
        {"merchant": "Daily Bakery", "invoice_number": "B-1", "date": "2026-12-10"}
    )
    assert checks["valid_amount_types"] is True
    assert checks["non_negative_amounts"] is True
    assert checks["subtotal_plus_tax_matches_total"] is True
    assert checks["required_identity_fields_present"] is True
    assert checks["line_items_valid"] is True
    assert result.missing_fields == ["items", "subtotal", "tax", "total"]
    assert result.warnings == []


def test_missing_identity_fields_reported_separately_from_invalid_values() -> None:
    result, checks = run_validation_checks({"merchant": "   ", "total": 105.0})
    assert checks["required_identity_fields_present"] is False
    assert checks["valid_amount_types"] is True
    assert checks["non_negative_amounts"] is True
    assert result.document.merchant is None
    assert "merchant" in result.missing_fields
    assert "invoice_number" in result.missing_fields
    assert "date" in result.missing_fields
    assert any("required_identity_fields_present" in w for w in result.warnings)


def test_invalid_types_bool_nan_and_negative_values_caught() -> None:
    raw = {
        "merchant": "Corner Shop",
        "invoice_number": "CS-1",
        "date": "2026-12-10",
        "subtotal": "not-a-number",
        "tax": True,
        "total": -50.0,
        "items": [
            {"name": "Valid Tea", "quantity": 1.0, "price": 20.0},
            {"name": "   ", "quantity": 1.0, "price": 10.0},
            {"name": "Bad Price", "quantity": 1.0, "price": -5.0},
            {"name": "NaN Qty", "quantity": float("nan"), "price": 5.0},
        ],
    }
    result, checks = run_validation_checks(raw)

    assert checks["valid_amount_types"] is False
    assert checks["non_negative_amounts"] is False
    assert checks["line_items_valid"] is False
    assert result.document.subtotal is None
    assert result.document.tax is None
    assert result.document.total is None
    assert [i.name for i in result.document.items] == ["Valid Tea"]
    assert any("valid_amount_types" in w for w in result.warnings)
    assert any("non_negative_amounts" in w for w in result.warnings)
    assert any("line_items_valid" in w for w in result.warnings)


def test_non_dict_and_non_list_items_handled_safely() -> None:
    non_dict = validate_extracted_data("invalid")  # type: ignore[arg-type]
    assert non_dict.document.merchant is None
    assert non_dict.document.items == []
    assert len(non_dict.missing_fields) == 7

    bad_items, checks = run_validation_checks(
        {
            "merchant": "Bookshop",
            "invoice_number": "BK-1",
            "date": "2026-12-10",
            "items": "invalid-items",
            "subtotal": 50.0,
            "total": 55.0,
        }
    )
    assert checks["line_items_valid"] is False
    assert checks["subtotal_plus_tax_matches_total"] is True
    assert bad_items.document.items == []
    assert "items" in bad_items.missing_fields
    assert "tax" in bad_items.missing_fields
    assert any("expected list" in w for w in bad_items.warnings)
