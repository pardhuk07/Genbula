"""Conflict detection between Baseline and Improved PipelineResult outputs.

Owner: Member 3
Backlog: M3-09

Compares all 7 top-level ``ExtractedDocument`` fields (including ``items``)
using the exact same normalization and numeric tolerance rules defined in
``veridoc.evaluation``. Never selects or resolves a winning value, and never
recomputes validation — existing validation warnings are surfaced verbatim.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from veridoc.evaluation import (
    EVALUATED_FIELDS,
    ITEMS_COMPARISON_RULE,
    NUMERIC_TOLERANCE,
    _items_match,
    _normalize_string,
    _values_match_number,
    _values_match_string,
)
from veridoc.schemas import (
    ExecutionMode,
    ExtractedDocument,
    LineItem,
    OCRResult,
    PipelineResult,
)

logger = logging.getLogger(__name__)

_STRING_FIELDS: frozenset[str] = frozenset({"merchant", "invoice_number", "date"})
_NUMERIC_TERM_RE = re.compile(r"^\d+(?:\.\d+)?$")


class ModeEvidence(BaseModel):
    """OCR evidence snippet and page metadata captured for one mode and field."""

    matched_text: str = ""
    matched_from: str = Field(
        default="none",
        description="Evidence source: 'token', 'line', 'raw_text', or 'none'.",
    )
    page_numbers: list[int] = Field(
        default_factory=list,
        description="1-indexed page numbers containing the evidence, when known.",
    )
    page_count: int = Field(
        ...,
        ge=0,
        description="Total page count reported by the corresponding PipelineResult.",
    )


class FieldEvidence(BaseModel):
    """Paired Baseline and Improved OCR evidence for a single schema field."""

    baseline: ModeEvidence
    improved: ModeEvidence


class FieldConflict(BaseModel):
    """Comparison outcome for one top-level ExtractedDocument field."""

    field_name: str
    conflict_detected: bool
    baseline_value: Any = None
    improved_value: Any = None
    explanation: str
    evidence: FieldEvidence


class ConflictReport(BaseModel):
    """Full side-by-side conflict report between Baseline and Improved runs."""

    document_id: str
    source_filename: str
    has_conflicts: bool
    conflict_count: int = Field(..., ge=0)
    fields: list[FieldConflict] = Field(default_factory=list)
    baseline_warnings: list[str] = Field(default_factory=list)
    improved_warnings: list[str] = Field(default_factory=list)


def _normalize_for_search(text: str) -> str:
    """Normalize text for substring matching, removing thousands commas."""
    return _normalize_string(text).replace(",", "")


def _build_search_terms(field_name: str, value: Any) -> list[str]:
    """Build normalized search terms for locating a field value in OCR output."""
    if value is None:
        return []

    terms: list[str] = []
    if field_name in _STRING_FIELDS and isinstance(value, str):
        norm = _normalize_for_search(value)
        if norm:
            terms.append(norm)
    elif field_name == "items" and isinstance(value, list):
        for item in value:
            if not isinstance(item, LineItem):
                continue
            item_name = _normalize_for_search(item.name)
            if item_name and item_name not in terms:
                terms.append(item_name)
            if item.price is not None:
                for variant in _numeric_terms(item.price):
                    if variant not in terms:
                        terms.append(variant)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        terms.extend(_numeric_terms(float(value)))

    return terms


def _numeric_terms(amount: float) -> list[str]:
    """Return canonical decimal string variants for matching numbers in text."""
    variants = [f"{amount:.2f}"]
    compact = f"{amount:g}"
    if compact not in variants:
        variants.append(compact)
    return variants


def _text_matches_any(candidate: str, terms: list[str]) -> bool:
    """Return True if normalized candidate text contains any search term.

    Numeric terms use digit/decimal boundaries so values like ``8`` or ``18``
    do not falsely match dates, phone numbers, or larger amounts (e.g., ``18.00``).
    """
    if not terms:
        return False
    norm = _normalize_for_search(candidate)
    for term in terms:
        if _NUMERIC_TERM_RE.match(term):
            pattern = rf"(?<![0-9.]){re.escape(term)}(?![0-9]|\.[0-9])"
            if re.search(pattern, norm):
                return True
        elif term in norm:
            return True
    return False


def _extract_mode_evidence(
    field_name: str,
    value: Any,
    result: PipelineResult,
    ocr_results: Optional[list[OCRResult]],
) -> ModeEvidence:
    """Locate the OCR tokens or lines containing ``value``, with page numbers.

    Prefers matching ``OCRToken`` entries when per-page ``ocr_results`` are
    provided, then matching lines in per-page or combined ``raw_text``. Falls
    back to full ``raw_text`` only when no line or token matches.
    """
    terms = _build_search_terms(field_name, value)
    raw_text = result.raw_text
    if not raw_text and ocr_results:
        raw_text = "\n".join(page.raw_text for page in ocr_results if page.raw_text)

    if ocr_results and terms:
        matched_tokens: list[str] = []
        token_pages: set[int] = set()
        for page in ocr_results:
            for token in page.tokens:
                if _text_matches_any(token.text, terms):
                    if token.text not in matched_tokens:
                        matched_tokens.append(token.text)
                    token_pages.add(page.page_number)
        if matched_tokens:
            return ModeEvidence(
                matched_text="\n".join(matched_tokens),
                matched_from="token",
                page_numbers=sorted(token_pages),
                page_count=result.page_count,
            )

        matched_lines: list[str] = []
        line_pages: set[int] = set()
        for page in ocr_results:
            for line in page.raw_text.splitlines():
                stripped = line.strip()
                if stripped and _text_matches_any(stripped, terms):
                    if stripped not in matched_lines:
                        matched_lines.append(stripped)
                    line_pages.add(page.page_number)
        if matched_lines:
            return ModeEvidence(
                matched_text="\n".join(matched_lines),
                matched_from="line",
                page_numbers=sorted(line_pages),
                page_count=result.page_count,
            )

    if raw_text and terms:
        matched_lines = []
        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped and _text_matches_any(stripped, terms):
                if stripped not in matched_lines:
                    matched_lines.append(stripped)
        if matched_lines:
            pages = [1] if result.page_count == 1 else []
            return ModeEvidence(
                matched_text="\n".join(matched_lines),
                matched_from="line",
                page_numbers=pages,
                page_count=result.page_count,
            )

    fallback_pages: list[int] = []
    if ocr_results:
        fallback_pages = sorted({p.page_number for p in ocr_results if p.raw_text or p.tokens})
    elif result.page_count == 1 and raw_text:
        fallback_pages = [1]

    return ModeEvidence(
        matched_text=raw_text,
        matched_from="raw_text" if raw_text else "none",
        page_numbers=fallback_pages,
        page_count=result.page_count,
    )


def _compare_field_values(
    field_name: str,
    base_val: Any,
    imp_val: Any,
) -> tuple[bool, str]:
    """Compare a single field using ``evaluation.py`` normalization rules.

    Returns:
        Tuple of ``(conflict_detected, explanation)``.
    """
    if field_name == "items":
        base_items: list[LineItem] = base_val
        imp_items: list[LineItem] = imp_val
        if _items_match(base_items, imp_items):
            if not base_items and not imp_items:
                return False, "Both modes returned empty items lists."
            return (
                False,
                f"Items match after normalization ({ITEMS_COMPARISON_RULE}).",
            )
        if not base_items or not imp_items:
            return (
                True,
                f"Items conflict: baseline has {len(base_items)} item(s) and "
                f"improved has {len(imp_items)} item(s).",
            )
        return (
            True,
            f"Items differ after normalization ({ITEMS_COMPARISON_RULE}): "
            f"baseline has {len(base_items)} item(s), improved has {len(imp_items)}.",
        )

    if base_val is None and imp_val is None:
        return False, "Both modes returned null."
    if base_val is None or imp_val is None:
        missing_mode = "baseline" if base_val is None else "improved"
        present_mode = "improved" if base_val is None else "baseline"
        return (
            True,
            f"Missing in {missing_mode} (null) while {present_mode} extracted a value.",
        )

    if field_name in _STRING_FIELDS:
        if _values_match_string(base_val, imp_val):
            return False, "Values match after string normalization."
        return (
            True,
            f"Values differ after string normalization: "
            f"baseline='{base_val}' vs improved='{imp_val}'.",
        )

    if _values_match_number(base_val, imp_val):
        return (
            False,
            f"Numeric values match within tolerance ({NUMERIC_TOLERANCE}).",
        )
    return (
        True,
        f"Numeric values differ beyond tolerance ({NUMERIC_TOLERANCE}): "
        f"baseline={base_val} vs improved={imp_val}.",
    )


def _serialize_field_value(field_name: str, doc: ExtractedDocument) -> Any:
    """Extract raw field value (or list of item dicts) without modifying it."""
    value = getattr(doc, field_name)
    if field_name == "items":
        return [item.model_dump() for item in value]
    return value


def detect_conflicts(
    baseline: PipelineResult,
    improved: PipelineResult,
    baseline_ocr_results: Optional[list[OCRResult]] = None,
    improved_ocr_results: Optional[list[OCRResult]] = None,
) -> ConflictReport:
    """Detect conflicts between a Baseline and an Improved PipelineResult.

    Compares all 7 top-level ``ExtractedDocument`` fields (including ``items``)
    using the exact normalization rules in ``veridoc.evaluation``. Never selects
    a winning value and surfaces existing validation warnings without
    recomputing validation.

    Args:
        baseline: PipelineResult produced in ``ExecutionMode.BASELINE``.
        improved: PipelineResult produced in ``ExecutionMode.IMPROVED``.
        baseline_ocr_results: Optional per-page OCRResult list from the baseline
            run for token-level evidence and exact page numbers.
        improved_ocr_results: Optional per-page OCRResult list from the improved
            run for token-level evidence and exact page numbers.

    Returns:
        ConflictReport containing per-field conflict flags, both values,
        explanations, OCR/page evidence, and surfaced warnings.

    Raises:
        ValueError: If modes are not ``BASELINE`` and ``IMPROVED`` respectively.
    """
    if baseline.mode != ExecutionMode.BASELINE:
        raise ValueError(
            f"Expected baseline result with mode='baseline', got '{baseline.mode.value}'."
        )
    if improved.mode != ExecutionMode.IMPROVED:
        raise ValueError(
            f"Expected improved result with mode='improved', got '{improved.mode.value}'."
        )

    fields: list[FieldConflict] = []
    conflict_count = 0

    for field_name in EVALUATED_FIELDS:
        base_raw = getattr(baseline.extracted, field_name)
        imp_raw = getattr(improved.extracted, field_name)
        conflict_detected, explanation = _compare_field_values(
            field_name,
            base_raw,
            imp_raw,
        )
        if conflict_detected:
            conflict_count += 1

        evidence = FieldEvidence(
            baseline=_extract_mode_evidence(
                field_name,
                base_raw,
                baseline,
                baseline_ocr_results,
            ),
            improved=_extract_mode_evidence(
                field_name,
                imp_raw,
                improved,
                improved_ocr_results,
            ),
        )

        fields.append(
            FieldConflict(
                field_name=field_name,
                conflict_detected=conflict_detected,
                baseline_value=_serialize_field_value(field_name, baseline.extracted),
                improved_value=_serialize_field_value(field_name, improved.extracted),
                explanation=explanation,
                evidence=evidence,
            )
        )

    logger.info(
        "Detected %d conflict(s) for document_id='%s'",
        conflict_count,
        baseline.document_id,
    )

    return ConflictReport(
        document_id=baseline.document_id,
        source_filename=baseline.source_filename,
        has_conflicts=conflict_count > 0,
        conflict_count=conflict_count,
        fields=fields,
        baseline_warnings=list(baseline.warnings),
        improved_warnings=list(improved.warnings),
    )
