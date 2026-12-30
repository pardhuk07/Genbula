"""Pydantic validation, missing-field detection, and consistency checks.

Owner: Member 2
Backlog: M2-06
"""

from __future__ import annotations

import logging
import math
from typing import Any

from pydantic import ValidationError

from veridoc.schemas import ExtractedDocument, ExtractionResult, LineItem

logger = logging.getLogger(__name__)

ARITHMETIC_TOLERANCE = 0.05
TOP_LEVEL_FIELDS: tuple[str, ...] = (
    "merchant",
    "invoice_number",
    "date",
    "items",
    "subtotal",
    "tax",
    "total",
)
MONETARY_FIELDS: tuple[str, ...] = ("subtotal", "tax", "total")
REQUIRED_IDENTITY_FIELDS: tuple[str, ...] = ("merchant", "invoice_number", "date")


def _is_valid_number(value: Any) -> bool:
    """Return True if value is a finite int/float (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _find_missing_fields(document: ExtractedDocument) -> list[str]:
    """Return top-level schema field names whose values are None or empty."""
    missing: list[str] = []
    for field_name in TOP_LEVEL_FIELDS:
        value = getattr(document, field_name)
        if field_name == "items":
            if not value:
                missing.append(field_name)
        elif value is None:
            missing.append(field_name)
    return missing


def _validate_items_safely(
    raw_items: Any,
    warnings: list[str],
) -> tuple[list[LineItem], bool]:
    """Validate line items individually, reporting invalid entries without crashing."""
    if raw_items is None:
        return [], True
    if not isinstance(raw_items, list):
        warnings.append(
            f"[line_items_valid] Invalid type for 'items': expected list, "
            f"got {type(raw_items).__name__}."
        )
        return [], False

    valid_items: list[LineItem] = []
    all_valid = True
    for idx, entry in enumerate(raw_items):
        if isinstance(entry, LineItem):
            entry_dict = entry.model_dump()
        elif isinstance(entry, dict):
            entry_dict = entry
        else:
            all_valid = False
            warnings.append(
                f"[line_items_valid] Dropped invalid line item at index {idx}: "
                f"expected dict, got {type(entry).__name__}."
            )
            continue

        # Reject bools and non-finite numbers before Pydantic coercion.
        item_invalid = False
        for num_field in ("quantity", "price"):
            val = entry_dict.get(num_field)
            if val is None:
                continue
            if not _is_valid_number(val):
                item_invalid = True
                warnings.append(
                    f"[valid_amount_types] Line item {idx} '{num_field}' must be finite "
                    f"numeric, got {val!r}."
                )
            elif float(val) < 0:
                item_invalid = True
                warnings.append(
                    f"[non_negative_amounts] Line item {idx} '{num_field}' cannot be "
                    f"negative ({val!r})."
                )

        if item_invalid:
            all_valid = False
            continue

        try:
            valid_items.append(LineItem.model_validate(entry_dict))
        except ValidationError as exc:
            all_valid = False
            first_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            warnings.append(
                f"[line_items_valid] Dropped invalid line item at index {idx}: {first_msg}"
            )
    return valid_items, all_valid


def _sanitize_document(
    raw_data: dict[str, Any],
    warnings: list[str],
) -> tuple[ExtractedDocument, dict[str, bool]]:
    """Validate raw dict field-by-field and track independent check results."""
    valid_amount_types = True
    non_negative_amounts = True
    sanitized: dict[str, Any] = {}

    for field_name in TOP_LEVEL_FIELDS:
        if field_name == "items":
            items, items_ok = _validate_items_safely(raw_data.get("items"), warnings)
            sanitized["items"] = items
            continue

        value = raw_data.get(field_name)
        if value is None:
            sanitized[field_name] = None
            continue

        if field_name in MONETARY_FIELDS:
            if not _is_valid_number(value):
                valid_amount_types = False
                warnings.append(
                    f"[valid_amount_types] Field '{field_name}' must be a finite number, "
                    f"got {value!r}."
                )
                sanitized[field_name] = None
                continue
            if float(value) < 0:
                non_negative_amounts = False
                warnings.append(
                    f"[non_negative_amounts] Field '{field_name}' cannot be negative ({value!r})."
                )
                sanitized[field_name] = None
                continue
            sanitized[field_name] = float(value)
            continue

        # Identity / string fields: treat empty whitespace-only strings as missing.
        if isinstance(value, str) and not value.strip():
            sanitized[field_name] = None
            continue

        try:
            validated = ExtractedDocument.model_validate({field_name: value})
            sanitized[field_name] = getattr(validated, field_name)
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            warnings.append(f"Invalid value for '{field_name}' ({value!r}): {first_msg}")
            sanitized[field_name] = None

    document = ExtractedDocument(**sanitized)
    check_flags = {
        "valid_amount_types": valid_amount_types,
        "non_negative_amounts": non_negative_amounts,
        "line_items_valid": items_ok,
    }
    return document, check_flags


def _check_arithmetic_consistency(
    document: ExtractedDocument,
    warnings: list[str],
) -> bool:
    """Check subtotal + tax against total within ARITHMETIC_TOLERANCE (0.05).

    Never overwrites extracted values or calculates missing subtotal/tax/total.
    """
    if document.subtotal is None or document.tax is None or document.total is None:
        return True

    expected_total = document.subtotal + document.tax
    diff = abs(expected_total - document.total)
    if diff > ARITHMETIC_TOLERANCE:
        warnings.append(
            f"[subtotal_plus_tax_matches_total] Arithmetic mismatch: "
            f"subtotal ({document.subtotal:.2f}) + tax ({document.tax:.2f}) = "
            f"{expected_total:.2f}, but total is {document.total:.2f} (diff={diff:.2f})."
        )
        return False
    return True


def _check_required_identity_fields(
    document: ExtractedDocument,
    warnings: list[str],
) -> bool:
    """Report missing required identity fields without fabricating values."""
    missing_identity = [
        name for name in REQUIRED_IDENTITY_FIELDS if getattr(document, name) is None
    ]
    if missing_identity:
        warnings.append(
            "[required_identity_fields_present] Missing required identity field(s): "
            + ", ".join(missing_identity)
            + "."
        )
        return False
    return True


def run_validation_checks(
    raw_data: dict[str, Any],
) -> tuple[ExtractionResult, dict[str, bool]]:
    """Run all five independent validation checks and return (result, check_status).

    Check keys returned:
        - ``valid_amount_types``
        - ``non_negative_amounts``
        - ``subtotal_plus_tax_matches_total``
        - ``required_identity_fields_present``
        - ``line_items_valid``
    """
    warnings: list[str] = []
    if not isinstance(raw_data, dict):
        warnings.append(
            f"Invalid raw_data type: expected dict, got {type(raw_data).__name__}."
        )
        empty_doc = ExtractedDocument()
        checks = {
            "valid_amount_types": False,
            "non_negative_amounts": True,
            "subtotal_plus_tax_matches_total": True,
            "required_identity_fields_present": False,
            "line_items_valid": True,
        }
        return (
            ExtractionResult(
                document=empty_doc,
                missing_fields=list(TOP_LEVEL_FIELDS),
                warnings=warnings,
                raw_text="",
            ),
            checks,
        )

    document, flags = _sanitize_document(raw_data, warnings)
    arithmetic_ok = _check_arithmetic_consistency(document, warnings)
    identity_ok = _check_required_identity_fields(document, warnings)
    missing_fields = _find_missing_fields(document)

    checks = {
        "valid_amount_types": flags["valid_amount_types"],
        "non_negative_amounts": flags["non_negative_amounts"],
        "subtotal_plus_tax_matches_total": arithmetic_ok,
        "required_identity_fields_present": identity_ok,
        "line_items_valid": flags["line_items_valid"],
    }
    return (
        ExtractionResult(
            document=document,
            missing_fields=missing_fields,
            warnings=warnings,
            raw_text="",
        ),
        checks,
    )


def validate_extracted_data(
    raw_data: dict[str, Any],
    raw_text: str = "",
) -> ExtractionResult:
    """Validate raw extracted fields against ExtractedDocument.

    Never overwrites valid extracted values or fabricates missing fields.

    Args:
        raw_data: Dictionary returned by extraction.extract_fields().
        raw_text: Original OCR text kept for traceability.

    Returns:
        ExtractionResult containing validated document, missing fields, and warnings.
    """
    result, _ = run_validation_checks(raw_data)
    return ExtractionResult(
        document=result.document,
        missing_fields=result.missing_fields,
        warnings=result.warnings,
        raw_text=raw_text,
    )
