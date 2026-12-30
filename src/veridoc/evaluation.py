"""Evaluation metrics and Baseline vs. Improved comparison reports.

Owner: Member 3
Backlog: M3-04, M3-08

Implements fair comparison scoring rules from SPEC.md Section 9:
- Strings are trimmed, internal whitespace is collapsed, and compared
  case-insensitively.
- Numeric fields are compared with absolute tolerance ``0.01``.
- ``None`` vs ``None`` counts as a match (not missing).
- ``items`` lists are sorted by normalized ``name`` (with deterministic
  quantity/price tie-breakers) so OCR ordering jitter does not penalize
  matching items.
- ``missing_field_rate`` is defined as::

      missed_fields / non_null_ground_truth_fields

  where an empty ``items`` list (``[]``) does **not** count as non-null in
  the denominator, and a non-empty ground-truth ``items`` list paired with an
  empty predicted list counts as missed. If the denominator is ``0``,
  ``missing_field_rate`` returns ``0.0``.

Companion reliability metrics (keeping ``EvaluationReport`` and
``ComparisonReport`` keys unchanged):
- ``validation_failure_count`` (per mode): documents with ``>= 1`` validation
  warning (``PipelineResult.warnings``) or failed arithmetic check
  (``arithmetic_agrees is False`` on summary or ``items`` when confidence is
  provided). Format heuristics and missing fields alone are excluded.
- ``conflict_detection_count`` (once, not per mode): total fields in conflict
  and count of documents affected across Baseline vs. Improved pairs.
- ``high_confidence_error_count`` (per mode): wrong fields (per
  ``_score_field``) with confidence ``>= HIGH_CONFIDENCE_ERROR_THRESHOLD``
  (``0.80``), listed with ``document_id``, ``field_name``, and ``score``.
  Because ``veridoc.confidence`` applies ``W_ARITHMETIC = 0.25``, an arithmetic
  mismatch sets ``arithmetic_score = 0.0`` and lowers money-field scores
  (``subtotal``, ``tax``, ``total``, and ``items`` when item prices disagree
  with subtotal or ``total - tax``), dropping an otherwise-perfect ``1.00``
  field to ``0.75`` (below ``0.80``).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from veridoc.ingestion import SUPPORTED_EXTENSIONS
from veridoc.interfaces import PipelineProtocol
from veridoc.schemas import (
    ComparisonReport,
    EvaluationReport,
    ExecutionMode,
    ExtractedDocument,
    FieldMetric,
    LineItem,
    PipelineResult,
)

if TYPE_CHECKING:
    from veridoc.confidence import DocumentConfidence
    from veridoc.conflict_detection import ConflictReport
    from veridoc.pipeline import PipelineComparisonResult

logger = logging.getLogger(__name__)

EVALUATED_FIELDS: tuple[str, ...] = (
    "merchant",
    "invoice_number",
    "date",
    "items",
    "subtotal",
    "tax",
    "total",
)
NUMERIC_TOLERANCE: float = 0.01
NUMERIC_EPSILON: float = 1e-9
ITEMS_COMPARISON_RULE: str = "sorted_by_normalized_name"
DEFAULT_RAW_DIR: Path = Path("data") / "raw"
DEFAULT_GROUND_TRUTH_DIR: Path = Path("data") / "ground_truth"
DEFAULT_OUTPUT_DIR: Path = Path("data") / "outputs"
HIGH_CONFIDENCE_ERROR_THRESHOLD: float = 0.80
HIGH_CONFIDENCE_THRESHOLD_NOTE: str = (
    "High-confidence errors are wrong fields (per _score_field matching rules) with "
    "confidence >= 0.80. Arithmetic mismatches lower money-field confidence scores "
    "(subtotal, tax, total, and items when item prices disagree with subtotal or "
    "total - tax) via W_ARITHMETIC = 0.25 in confidence.py, reducing a field with "
    "OCR=1.0 and format=1.0 from 1.00 to 0.75 (below the 0.80 threshold)."
)


class HighConfidenceError(BaseModel):
    """A wrong extracted field whose confidence score met or exceeded the threshold."""

    document_id: str
    field_name: str
    score: float = Field(..., ge=0.0, le=1.0)


class ConflictDetectionSummary(BaseModel):
    """Conflict detection counts computed once across Baseline vs. Improved pairs."""

    conflict_detection_count: int = Field(..., ge=0)
    documents_affected_count: int = Field(..., ge=0)
    affected_documents: list[str] = Field(default_factory=list)


class ModeReliabilityMetrics(BaseModel):
    """Per-mode validation failure and high-confidence error metrics."""

    mode: ExecutionMode
    total_documents: int = Field(..., ge=0)
    validation_failure_count: int = Field(..., ge=0)
    validation_failure_documents: list[str] = Field(default_factory=list)
    high_confidence_threshold: float = Field(
        default=HIGH_CONFIDENCE_ERROR_THRESHOLD,
        ge=0.0,
        le=1.0,
    )
    high_confidence_error_count: int = Field(..., ge=0)
    high_confidence_errors: list[HighConfidenceError] = Field(default_factory=list)


class ReliabilityReport(BaseModel):
    """Companion reliability report leaving EvaluationReport/ComparisonReport unchanged."""

    baseline: ModeReliabilityMetrics
    improved: ModeReliabilityMetrics
    conflict_detection: ConflictDetectionSummary
    high_confidence_threshold: float = Field(
        default=HIGH_CONFIDENCE_ERROR_THRESHOLD,
        ge=0.0,
        le=1.0,
    )
    threshold_note: str = Field(default=HIGH_CONFIDENCE_THRESHOLD_NOTE)


class PerDocumentModeDiagnostic(BaseModel):
    """Per-document extraction and signal snapshot for failure triage."""

    extracted: ExtractedDocument
    field_matches: dict[str, bool] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    preprocessing_applied: list[str] = Field(default_factory=list)
    ocr_mean_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_scores: dict[str, float] = Field(default_factory=dict)
    confidence_reasons: dict[str, list[str]] = Field(default_factory=dict)


class PerDocumentDiagnostic(BaseModel):
    """Paired Baseline/Improved diagnostic record for one evaluated document."""

    document_id: str
    ground_truth: ExtractedDocument
    conflict_fields: list[str] = Field(default_factory=list)
    baseline: PerDocumentModeDiagnostic
    improved: PerDocumentModeDiagnostic


class PerDocumentDiagnosticsReport(BaseModel):
    """Companion per-document diagnostic export for root-cause analysis."""

    generated_at: str
    total_documents: int = Field(..., ge=0)
    documents: list[PerDocumentDiagnostic] = Field(default_factory=list)


def _normalize_string(value: str) -> str:
    """Trim whitespace, collapse internal spaces, and lowercase a string."""
    return " ".join(value.split()).lower()


def _values_match_string(pred: Optional[str], gt: Optional[str]) -> bool:
    """Compare optional string fields using SPEC.md Section 9 normalization."""
    if pred is None and gt is None:
        return True
    if pred is None or gt is None:
        return False
    return _normalize_string(pred) == _normalize_string(gt)


def _values_match_number(pred: Optional[float], gt: Optional[float]) -> bool:
    """Compare optional numeric fields with ``NUMERIC_TOLERANCE``."""
    if pred is None and gt is None:
        return True
    if pred is None or gt is None:
        return False
    return abs(pred - gt) <= NUMERIC_TOLERANCE + NUMERIC_EPSILON


def _item_sort_key(item: LineItem) -> tuple[str, bool, float, bool, float]:
    """Return a deterministic sort key for line items."""
    return (
        _normalize_string(item.name),
        item.quantity is None,
        0.0 if item.quantity is None else float(item.quantity),
        item.price is None,
        0.0 if item.price is None else float(item.price),
    )


def _items_match(pred_items: list[LineItem], gt_items: list[LineItem]) -> bool:
    """Compare two line-item lists sorted by normalized name."""
    if len(pred_items) != len(gt_items):
        return False
    sorted_pred = sorted(pred_items, key=_item_sort_key)
    sorted_gt = sorted(gt_items, key=_item_sort_key)
    return all(
        _values_match_string(p.name, g.name)
        and _values_match_number(p.quantity, g.quantity)
        and _values_match_number(p.price, g.price)
        for p, g in zip(sorted_pred, sorted_gt)
    )


def _score_field(
    field_name: str,
    pred_doc: ExtractedDocument,
    gt_doc: ExtractedDocument,
) -> tuple[bool, bool, bool]:
    """Score a single top-level field.

    Returns:
        Tuple of ``(is_match, is_gt_present, is_missing)`` where:
        - ``is_gt_present`` is True when ground truth is non-null (or non-empty
          list for ``items``).
        - ``is_missing`` is True when ``is_gt_present`` is True and the
          prediction is ``None`` (or ``[]`` for ``items``).
    """
    if field_name == "items":
        pred_items = pred_doc.items
        gt_items = gt_doc.items
        gt_present = len(gt_items) > 0
        is_missing = gt_present and len(pred_items) == 0
        is_match = _items_match(pred_items, gt_items)
        return is_match, gt_present, is_missing

    pred_val = getattr(pred_doc, field_name)
    gt_val = getattr(gt_doc, field_name)
    gt_present = gt_val is not None
    is_missing = gt_present and pred_val is None

    if field_name in {"merchant", "invoice_number", "date"}:
        is_match = _values_match_string(pred_val, gt_val)
    else:
        is_match = _values_match_number(pred_val, gt_val)

    return is_match, gt_present, is_missing


def evaluate_mode(
    predictions: dict[str, ExtractedDocument],
    ground_truth: dict[str, ExtractedDocument],
    mode: ExecutionMode,
) -> EvaluationReport:
    """Evaluate predictions for one execution mode against ground truth.

    Computes field-level accuracy, document-level exact-match accuracy, and
    ``missing_field_rate`` across all 7 top-level ``ExtractedDocument`` fields.

    ``missing_field_rate`` rule:
        ``total_missing / non_null_gt_fields``, where an empty ``items`` list
        does not count toward ``non_null_gt_fields``. Returns ``0.0`` if
        ``non_null_gt_fields`` is ``0``.

    Args:
        predictions: Mapping of document_id -> predicted ExtractedDocument.
        ground_truth: Mapping of document_id -> expected ExtractedDocument.
        mode: Execution mode being scored.

    Returns:
        EvaluationReport with field-level accuracy, exact-match, and missing rate.

    Raises:
        ValueError: If ``predictions`` and ``ground_truth`` document IDs differ.
    """
    gt_ids = set(ground_truth.keys())
    pred_ids = set(predictions.keys())
    missing_ids = sorted(gt_ids - pred_ids)
    extra_ids = sorted(pred_ids - gt_ids)
    if missing_ids or extra_ids:
        parts: list[str] = []
        if missing_ids:
            parts.append(f"missing prediction(s): {missing_ids}")
        if extra_ids:
            parts.append(f"unexpected prediction(s): {extra_ids}")
        raise ValueError(
            "Prediction and ground-truth document IDs must match exactly ("
            + "; ".join(parts)
            + ")."
        )

    total_docs = len(ground_truth)
    correct_counts = {field: 0 for field in EVALUATED_FIELDS}
    missing_counts = {field: 0 for field in EVALUATED_FIELDS}
    non_null_gt_total = 0
    total_missing = 0
    exact_match_count = 0
    per_document: list[dict[str, Any]] = []

    for doc_id in sorted(ground_truth.keys()):
        gt_doc = ground_truth[doc_id]
        pred_doc = predictions[doc_id]

        field_matches: dict[str, bool] = {}
        doc_missing: list[str] = []
        for field_name in EVALUATED_FIELDS:
            is_match, gt_present, is_missing = _score_field(field_name, pred_doc, gt_doc)
            field_matches[field_name] = is_match
            if is_match:
                correct_counts[field_name] += 1
            if gt_present:
                non_null_gt_total += 1
            if is_missing:
                missing_counts[field_name] += 1
                total_missing += 1
                doc_missing.append(field_name)

        is_exact = all(field_matches.values())
        if is_exact:
            exact_match_count += 1

        per_document.append(
            {
                "document_id": doc_id,
                "exact_match": is_exact,
                "field_matches": field_matches,
                "missing_fields": doc_missing,
                "items_comparison_rule": ITEMS_COMPARISON_RULE,
            }
        )

    field_metrics: dict[str, FieldMetric] = {}
    for field_name in EVALUATED_FIELDS:
        accuracy = correct_counts[field_name] / total_docs if total_docs > 0 else 0.0
        field_metrics[field_name] = FieldMetric(
            field_name=field_name,
            correct=correct_counts[field_name],
            total=total_docs,
            missing=missing_counts[field_name],
            accuracy=round(accuracy, 6),
        )

    exact_match_accuracy = exact_match_count / total_docs if total_docs > 0 else 0.0
    missing_field_rate = (
        total_missing / non_null_gt_total if non_null_gt_total > 0 else 0.0
    )

    logger.info(
        "Evaluated mode=%s docs=%d exact_match=%.4f missing_rate=%.4f",
        mode.value,
        total_docs,
        exact_match_accuracy,
        missing_field_rate,
    )

    return EvaluationReport(
        mode=mode,
        total_documents=total_docs,
        exact_match_count=exact_match_count,
        exact_match_accuracy=round(exact_match_accuracy, 6),
        missing_field_rate=round(missing_field_rate, 6),
        field_metrics=field_metrics,
        per_document=per_document,
    )


def _check_matching_doc_ids(
    expected_ids: set[str],
    actual_ids: set[str],
    label: str,
) -> None:
    """Raise ValueError if ``actual_ids`` does not match ``expected_ids``."""
    missing_ids = sorted(expected_ids - actual_ids)
    extra_ids = sorted(actual_ids - expected_ids)
    if missing_ids or extra_ids:
        parts: list[str] = []
        if missing_ids:
            parts.append(f"missing {label}: {missing_ids}")
        if extra_ids:
            parts.append(f"unexpected {label}: {extra_ids}")
        raise ValueError(
            f"Document IDs for {label} and ground truth must match exactly ("
            + "; ".join(parts)
            + ")."
        )


def _has_validation_failure(
    result: PipelineResult,
    confidence: Optional[DocumentConfidence] = None,
) -> bool:
    """Return True if a document has >= 1 validation warning or failed arithmetic rule.

    Format heuristics and missing fields alone are intentionally excluded so
    ``validation_failure_count`` captures explicit rule/warning failures.
    """
    if result.warnings:
        return True
    if confidence is not None:
        if confidence.arithmetic_agrees is False:
            return True
        for field_conf in confidence.fields.values():
            if field_conf.signals.arithmetic_agrees is False:
                return True
    return False


def evaluate_mode_reliability(
    results: Mapping[str, PipelineResult],
    ground_truth: Mapping[str, ExtractedDocument],
    confidences: Mapping[str, DocumentConfidence],
    mode: ExecutionMode,
    high_confidence_threshold: float = HIGH_CONFIDENCE_ERROR_THRESHOLD,
) -> ModeReliabilityMetrics:
    """Compute per-mode validation failure and high-confidence error metrics.

    Counts:
    - ``validation_failure_count``: documents with ``>= 1`` warning in
      ``PipelineResult.warnings`` or ``arithmetic_agrees is False`` on the
      summary or ``items`` confidence signals.
    - ``high_confidence_error_count``: wrong fields (via ``_score_field``) with
      confidence ``>= high_confidence_threshold`` (default ``0.80``), listed
      with ``document_id``, ``field_name``, and ``score``. Note that in
      ``veridoc.confidence``, arithmetic mismatches lower money-field scores
      via ``W_ARITHMETIC = 0.25`` (e.g., ``1.00`` drops to ``0.75``).

    Args:
        results: Mapping of document_id -> PipelineResult for ``mode``.
        ground_truth: Mapping of document_id -> expected ExtractedDocument.
        confidences: Mapping of document_id -> DocumentConfidence for ``mode``.
        mode: Execution mode represented by ``results`` and ``confidences``.
        high_confidence_threshold: Inclusive threshold in ``[0.0, 1.0]``.

    Returns:
        ModeReliabilityMetrics for ``mode``.

    Raises:
        ValueError: If threshold is out of bounds, document IDs do not match,
            a result mode mismatches, or a field confidence entry is missing.
    """
    if not (0.0 <= high_confidence_threshold <= 1.0):
        raise ValueError(
            "high_confidence_threshold must be between 0.0 and 1.0, "
            f"got {high_confidence_threshold}."
        )
    gt_ids = set(ground_truth.keys())
    _check_matching_doc_ids(gt_ids, set(results.keys()), "pipeline result(s)")
    _check_matching_doc_ids(gt_ids, set(confidences.keys()), "confidence result(s)")

    validation_failure_docs: list[str] = []
    high_conf_errors: list[HighConfidenceError] = []

    for doc_id in sorted(gt_ids):
        result = results[doc_id]
        if result.mode != mode:
            raise ValueError(
                f"Expected mode='{mode.value}' for document '{doc_id}', "
                f"got '{result.mode.value}'."
            )
        doc_conf = confidences[doc_id]
        gt_doc = ground_truth[doc_id]

        if _has_validation_failure(result, doc_conf):
            validation_failure_docs.append(doc_id)

        for field_name in EVALUATED_FIELDS:
            is_match, _, _ = _score_field(field_name, result.extracted, gt_doc)
            if is_match:
                continue
            field_conf = doc_conf.fields.get(field_name)
            if field_conf is None:
                raise ValueError(
                    f"Missing confidence score for field '{field_name}' "
                    f"in document '{doc_id}' ({mode.value})."
                )
            if field_conf.score >= high_confidence_threshold:
                high_conf_errors.append(
                    HighConfidenceError(
                        document_id=doc_id,
                        field_name=field_name,
                        score=field_conf.score,
                    )
                )

    return ModeReliabilityMetrics(
        mode=mode,
        total_documents=len(gt_ids),
        validation_failure_count=len(validation_failure_docs),
        validation_failure_documents=validation_failure_docs,
        high_confidence_threshold=high_confidence_threshold,
        high_confidence_error_count=len(high_conf_errors),
        high_confidence_errors=high_conf_errors,
    )


def summarize_conflicts(
    conflict_reports: Mapping[str, ConflictReport],
) -> ConflictDetectionSummary:
    """Summarize field conflict counts once across Baseline vs. Improved pairs.

    Args:
        conflict_reports: Mapping of document_id -> ConflictReport.

    Returns:
        ConflictDetectionSummary with total fields in conflict and affected docs.
    """
    total_conflicts = 0
    affected_docs: list[str] = []
    for doc_id in sorted(conflict_reports.keys()):
        report = conflict_reports[doc_id]
        count = int(report.conflict_count)
        total_conflicts += count
        if count > 0 or report.has_conflicts:
            affected_docs.append(doc_id)

    return ConflictDetectionSummary(
        conflict_detection_count=total_conflicts,
        documents_affected_count=len(affected_docs),
        affected_documents=affected_docs,
    )


def evaluate_reliability(
    comparisons: Mapping[str, PipelineComparisonResult],
    ground_truth: Mapping[str, ExtractedDocument],
    high_confidence_threshold: float = HIGH_CONFIDENCE_ERROR_THRESHOLD,
) -> ReliabilityReport:
    """Compute companion reliability metrics from ``VeriDocPipeline.compare()`` outputs.

    Leaves ``EvaluationReport`` and ``ComparisonReport`` schemas and keys
    unchanged. Computes validation failures and high-confidence errors per mode,
    and conflict detection counts once across Baseline vs. Improved pairs.

    Args:
        comparisons: Mapping of document_id -> PipelineComparisonResult.
        ground_truth: Mapping of document_id -> expected ExtractedDocument.
        high_confidence_threshold: Inclusive threshold in ``[0.0, 1.0]``
            (default ``0.80``).

    Returns:
        ReliabilityReport for both modes plus single conflict summary.

    Raises:
        ValueError: If document IDs do not match or confidence scores are missing.
    """
    gt_ids = set(ground_truth.keys())
    _check_matching_doc_ids(gt_ids, set(comparisons.keys()), "comparison result(s)")

    baseline_results: dict[str, PipelineResult] = {}
    improved_results: dict[str, PipelineResult] = {}
    baseline_confs: dict[str, DocumentConfidence] = {}
    improved_confs: dict[str, DocumentConfidence] = {}
    conflict_reports: dict[str, ConflictReport] = {}

    for doc_id in sorted(gt_ids):
        comp = comparisons[doc_id]
        if comp.baseline_confidence is None or comp.improved_confidence is None:
            raise ValueError(
                f"Document '{doc_id}' is missing baseline_confidence or "
                "improved_confidence on PipelineComparisonResult."
            )
        baseline_results[doc_id] = comp.baseline
        improved_results[doc_id] = comp.improved
        baseline_confs[doc_id] = comp.baseline_confidence
        improved_confs[doc_id] = comp.improved_confidence
        conflict_reports[doc_id] = comp.conflicts

    baseline_metrics = evaluate_mode_reliability(
        baseline_results,
        ground_truth,
        baseline_confs,
        ExecutionMode.BASELINE,
        high_confidence_threshold=high_confidence_threshold,
    )
    improved_metrics = evaluate_mode_reliability(
        improved_results,
        ground_truth,
        improved_confs,
        ExecutionMode.IMPROVED,
        high_confidence_threshold=high_confidence_threshold,
    )
    conflict_summary = summarize_conflicts(conflict_reports)

    return ReliabilityReport(
        baseline=baseline_metrics,
        improved=improved_metrics,
        conflict_detection=conflict_summary,
        high_confidence_threshold=high_confidence_threshold,
    )


def export_reliability_report(
    report: ReliabilityReport,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Write a companion ``reliability_report.json`` without altering existing reports.

    Args:
        report: ReliabilityReport produced by ``evaluate_reliability``.
        output_dir: Directory where ``reliability_report.json`` will be written.

    Returns:
        Path to the written JSON file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "reliability_report.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Exported reliability report to %s", out_path)
    return out_path


def _build_mode_diagnostic(
    result: PipelineResult,
    gt_doc: ExtractedDocument,
    doc_conf: Optional[DocumentConfidence],
) -> PerDocumentModeDiagnostic:
    """Build per-mode diagnostic snapshot without altering extracted values."""
    field_matches: dict[str, bool] = {}
    missing_fields: list[str] = []
    for field_name in EVALUATED_FIELDS:
        is_match, _, is_missing = _score_field(field_name, result.extracted, gt_doc)
        field_matches[field_name] = is_match
        if is_missing:
            missing_fields.append(field_name)

    confidence_scores = (
        {name: fc.score for name, fc in doc_conf.fields.items()}
        if doc_conf is not None
        else {}
    )
    confidence_reasons = (
        {name: list(fc.signals.reasons) for name, fc in doc_conf.fields.items()}
        if doc_conf is not None
        else {}
    )
    return PerDocumentModeDiagnostic(
        extracted=result.extracted,
        field_matches=field_matches,
        missing_fields=missing_fields,
        warnings=list(result.warnings),
        preprocessing_applied=list(result.preprocessing_applied),
        ocr_mean_confidence=result.ocr_mean_confidence,
        confidence_scores=confidence_scores,
        confidence_reasons=confidence_reasons,
    )


def build_per_document_diagnostics(
    comparisons: Mapping[str, PipelineComparisonResult],
    ground_truth: Mapping[str, ExtractedDocument],
) -> PerDocumentDiagnosticsReport:
    """Build companion per-document diagnostics from ``compare()`` outputs."""
    gt_ids = set(ground_truth.keys())
    _check_matching_doc_ids(gt_ids, set(comparisons.keys()), "comparison result(s)")

    documents: list[PerDocumentDiagnostic] = []
    for doc_id in sorted(gt_ids):
        comp = comparisons[doc_id]
        gt_doc = ground_truth[doc_id]
        conflict_fields = [
            fc.field_name for fc in comp.conflicts.fields if fc.conflict_detected
        ]
        documents.append(
            PerDocumentDiagnostic(
                document_id=doc_id,
                ground_truth=gt_doc,
                conflict_fields=conflict_fields,
                baseline=_build_mode_diagnostic(
                    comp.baseline,
                    gt_doc,
                    comp.baseline_confidence,
                ),
                improved=_build_mode_diagnostic(
                    comp.improved,
                    gt_doc,
                    comp.improved_confidence,
                ),
            )
        )

    return PerDocumentDiagnosticsReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        total_documents=len(documents),
        documents=documents,
    )


def export_per_document_diagnostics(
    report: PerDocumentDiagnosticsReport,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Write companion ``per_document_diagnostics.json`` for failure triage."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "per_document_diagnostics.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Exported per-document diagnostics to %s", out_path)
    return out_path


def compare_modes(
    baseline: EvaluationReport,
    improved: EvaluationReport,
) -> ComparisonReport:
    """Compare Baseline and Improved evaluation reports.

    Args:
        baseline: EvaluationReport from ExecutionMode.BASELINE.
        improved: EvaluationReport from ExecutionMode.IMPROVED.

    Returns:
        ComparisonReport with exact-match and per-field accuracy deltas.

    Raises:
        ValueError: If modes are not BASELINE/IMPROVED or document counts differ.
    """
    if baseline.mode != ExecutionMode.BASELINE:
        raise ValueError(
            f"Expected baseline report with mode='baseline', got '{baseline.mode.value}'."
        )
    if improved.mode != ExecutionMode.IMPROVED:
        raise ValueError(
            f"Expected improved report with mode='improved', got '{improved.mode.value}'."
        )
    if baseline.total_documents != improved.total_documents:
        raise ValueError(
            "Fair comparison requires identical document counts "
            f"(baseline={baseline.total_documents}, improved={improved.total_documents})."
        )

    field_accuracy_deltas: dict[str, float] = {}
    for field_name in EVALUATED_FIELDS:
        base_acc = (
            baseline.field_metrics[field_name].accuracy
            if field_name in baseline.field_metrics
            else 0.0
        )
        imp_acc = (
            improved.field_metrics[field_name].accuracy
            if field_name in improved.field_metrics
            else 0.0
        )
        field_accuracy_deltas[field_name] = round(imp_acc - base_acc, 6)

    exact_match_delta = round(
        improved.exact_match_accuracy - baseline.exact_match_accuracy,
        6,
    )
    generated_at = datetime.now(timezone.utc).isoformat()

    return ComparisonReport(
        baseline=baseline,
        improved=improved,
        exact_match_delta=exact_match_delta,
        field_accuracy_deltas=field_accuracy_deltas,
        generated_at=generated_at,
    )


def build_field_summary_dataframe(comparison: ComparisonReport) -> pd.DataFrame:
    """Build a pandas DataFrame summarizing per-field and exact-match results.

    Args:
        comparison: ComparisonReport produced by ``compare_modes``.

    Returns:
        DataFrame with one row per evaluated field plus a final ``exact_match`` row.
    """
    rows: list[dict[str, Any]] = []
    for field_name in EVALUATED_FIELDS:
        base_m = comparison.baseline.field_metrics[field_name]
        imp_m = comparison.improved.field_metrics[field_name]
        rows.append(
            {
                "field_name": field_name,
                "baseline_correct": base_m.correct,
                "baseline_total": base_m.total,
                "baseline_missing": base_m.missing,
                "baseline_accuracy": base_m.accuracy,
                "improved_correct": imp_m.correct,
                "improved_total": imp_m.total,
                "improved_missing": imp_m.missing,
                "improved_accuracy": imp_m.accuracy,
                "accuracy_delta": comparison.field_accuracy_deltas.get(field_name, 0.0),
            }
        )

    rows.append(
        {
            "field_name": "exact_match",
            "baseline_correct": comparison.baseline.exact_match_count,
            "baseline_total": comparison.baseline.total_documents,
            "baseline_missing": None,
            "baseline_accuracy": comparison.baseline.exact_match_accuracy,
            "improved_correct": comparison.improved.exact_match_count,
            "improved_total": comparison.improved.total_documents,
            "improved_missing": None,
            "improved_accuracy": comparison.improved.exact_match_accuracy,
            "accuracy_delta": comparison.exact_match_delta,
        }
    )

    return pd.DataFrame(rows)


def export_evaluation_report(
    report: EvaluationReport,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Write a single mode's EvaluationReport to ``evaluation_<mode>.json``.

    Args:
        report: EvaluationReport to serialize.
        output_dir: Directory where the JSON file will be written.

    Returns:
        Path to the written JSON file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"evaluation_{report.mode.value}.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Exported evaluation report to %s", out_path)
    return out_path


def export_comparison_report(
    comparison: ComparisonReport,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    """Write ``comparison_report.json`` and ``field_summary.csv`` via pandas.

    Args:
        comparison: ComparisonReport produced by ``compare_modes``.
        output_dir: Directory where report files will be written.

    Returns:
        Tuple of ``(comparison_json_path, field_summary_csv_path)``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "comparison_report.json"
    csv_path = output_dir / "field_summary.csv"

    json_path.write_text(comparison.model_dump_json(indent=2), encoding="utf-8")
    summary_df = build_field_summary_dataframe(comparison)
    summary_df.to_csv(csv_path, index=False, encoding="utf-8")

    logger.info("Exported comparison reports to %s and %s", json_path, csv_path)
    return json_path, csv_path


def export_all_reports(
    comparison: ComparisonReport,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Export baseline JSON, improved JSON, comparison JSON, and CSV summary.

    Args:
        comparison: ComparisonReport containing both baseline and improved reports.
        output_dir: Directory where report files will be written.

    Returns:
        Mapping of logical report name to written file Path.
    """
    baseline_path = export_evaluation_report(comparison.baseline, output_dir)
    improved_path = export_evaluation_report(comparison.improved, output_dir)
    comparison_path, csv_path = export_comparison_report(comparison, output_dir)
    return {
        "evaluation_baseline": baseline_path,
        "evaluation_improved": improved_path,
        "comparison_report": comparison_path,
        "field_summary": csv_path,
    }


def discover_raw_samples(raw_dir: Path = DEFAULT_RAW_DIR) -> list[Path]:
    """Recursively discover supported input files under ``raw_dir``.

    Args:
        raw_dir: Root directory containing raw invoice/receipt samples.

    Returns:
        Sorted list of Paths whose lowercase suffix is in ``SUPPORTED_EXTENSIONS``.

    Raises:
        FileNotFoundError: If ``raw_dir`` does not exist or is not a directory.
        ValueError: If no supported samples exist or two samples share a stem.
    """
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: '{raw_dir}'.")

    samples = sorted(
        (
            path
            for path in raw_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda p: p.as_posix(),
    )
    if not samples:
        raise ValueError(f"No supported invoice/receipt samples found in '{raw_dir}'.")

    seen: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in samples:
        if path.stem in seen:
            duplicates.append(f"{path.stem} ({seen[path.stem]}, {path})")
        else:
            seen[path.stem] = path
    if duplicates:
        raise ValueError(
            "Duplicate document stems found under raw directory (would collide on "
            "ground-truth JSON lookup): " + "; ".join(duplicates)
        )

    return samples


def load_ground_truth(
    sample_paths: list[Path],
    ground_truth_dir: Path = DEFAULT_GROUND_TRUTH_DIR,
) -> dict[str, ExtractedDocument]:
    """Load and validate ground-truth JSON files for every discovered sample.

    Checks all expected files upfront so batch evaluation fails fast before
    running OCR or writing any report files.

    Args:
        sample_paths: Discovered raw sample file paths.
        ground_truth_dir: Directory containing ``<sample_stem>.json`` files.

    Returns:
        Mapping of ``document_id`` (file stem) -> validated ``ExtractedDocument``.

    Raises:
        FileNotFoundError: If ``ground_truth_dir`` or any expected JSON is missing.
        ValueError: If a ground-truth file cannot be read or fails schema validation.
    """
    if not ground_truth_dir.exists() or not ground_truth_dir.is_dir():
        raise FileNotFoundError(
            f"Ground-truth directory not found: '{ground_truth_dir}'."
        )

    missing: list[str] = []
    for sample_path in sample_paths:
        gt_path = ground_truth_dir / f"{sample_path.stem}.json"
        if not gt_path.exists():
            missing.append(gt_path.name)
    if missing:
        preview = ", ".join(missing[:10])
        suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"Missing ground-truth JSON for {len(missing)} sample(s) in "
            f"'{ground_truth_dir}': {preview}{suffix}."
        )

    ground_truth: dict[str, ExtractedDocument] = {}
    for sample_path in sample_paths:
        gt_path = ground_truth_dir / f"{sample_path.stem}.json"
        try:
            raw_json = gt_path.read_text(encoding="utf-8")
            ground_truth[sample_path.stem] = ExtractedDocument.model_validate_json(raw_json)
        except (OSError, ValidationError) as exc:
            raise ValueError(
                f"Invalid ground-truth JSON at '{gt_path}': {exc}"
            ) from exc

    return ground_truth


def run_batch_evaluation(
    raw_dir: Path = DEFAULT_RAW_DIR,
    ground_truth_dir: Path = DEFAULT_GROUND_TRUTH_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    pipeline: Optional[PipelineProtocol] = None,
) -> ComparisonReport:
    """Evaluate all samples in ``raw_dir`` in both modes and export reports.

    Validates all ground-truth files before running OCR and only writes output
    files after every sample finishes in both Baseline and Improved modes.
    When ``pipeline`` implements ``compare()`` (as ``VeriDocPipeline`` does),
    also computes and exports ``reliability_report.json`` without altering the
    existing report schemas or files.

    Args:
        raw_dir: Root directory containing raw sample files.
        ground_truth_dir: Directory containing matching ``<stem>.json`` files.
        output_dir: Directory where JSON and CSV reports will be written.
        pipeline: Optional pre-built pipeline instance (for tests or reuse).

    Returns:
        ComparisonReport comparing Baseline vs. Improved across the dataset.
    """
    sample_paths = discover_raw_samples(raw_dir)
    ground_truth = load_ground_truth(sample_paths, ground_truth_dir)

    if pipeline is None:
        from veridoc.pipeline import VeriDocPipeline

        active_pipeline: PipelineProtocol = VeriDocPipeline()
    else:
        active_pipeline = pipeline

    baseline_preds: dict[str, ExtractedDocument] = {}
    improved_preds: dict[str, ExtractedDocument] = {}
    comparisons: dict[str, PipelineComparisonResult] = {}
    compare_fn = getattr(active_pipeline, "compare", None)
    use_compare = callable(compare_fn)

    for sample_path in sample_paths:
        doc_id = sample_path.stem
        if use_compare:
            comp: PipelineComparisonResult = compare_fn(sample_path)
            comparisons[doc_id] = comp
            baseline_preds[doc_id] = comp.baseline.extracted
            improved_preds[doc_id] = comp.improved.extracted
        else:
            base_res = active_pipeline.run(sample_path, mode=ExecutionMode.BASELINE)
            imp_res = active_pipeline.run(sample_path, mode=ExecutionMode.IMPROVED)
            baseline_preds[doc_id] = base_res.extracted
            improved_preds[doc_id] = imp_res.extracted

    baseline_report = evaluate_mode(baseline_preds, ground_truth, ExecutionMode.BASELINE)
    improved_report = evaluate_mode(improved_preds, ground_truth, ExecutionMode.IMPROVED)
    comparison = compare_modes(baseline_report, improved_report)

    reliability_report: Optional[ReliabilityReport] = None
    diagnostics_report: Optional[PerDocumentDiagnosticsReport] = None
    if use_compare:
        reliability_report = evaluate_reliability(comparisons, ground_truth)
        diagnostics_report = build_per_document_diagnostics(comparisons, ground_truth)

    export_all_reports(comparison, output_dir)
    if reliability_report is not None:
        export_reliability_report(reliability_report, output_dir)
    if diagnostics_report is not None:
        export_per_document_diagnostics(diagnostics_report, output_dir)
    return comparison


def _build_cli_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m veridoc.evaluation``."""
    parser = argparse.ArgumentParser(
        prog="python -m veridoc.evaluation",
        description=(
            "Evaluate all raw samples in both baseline and improved modes and "
            "export comparison_report.json and field_summary.csv."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Root directory of raw invoice/receipt samples (default: data/raw).",
    )
    parser.add_argument(
        "--ground-truth-dir",
        type=Path,
        default=DEFAULT_GROUND_TRUTH_DIR,
        help="Directory of ground-truth JSON files (default: data/ground_truth).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated JSON/CSV reports (default: data/outputs).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for running batch Baseline vs. Improved evaluation."""
    args = _build_cli_parser().parse_args(argv)

    try:
        comparison = run_batch_evaluation(
            raw_dir=args.raw_dir,
            ground_truth_dir=args.ground_truth_dir,
            output_dir=args.output_dir,
        )
    except NotImplementedError as exc:
        sys.stderr.write(
            f"Error: Pipeline modules are not ready yet ({exc}). No report written.\n"
        )
        return 1
    except (FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"Error: {exc} No report written.\n")
        return 1
    except Exception:
        logger.exception("Unexpected error during batch evaluation.")
        sys.stderr.write(
            "Error: Unexpected failure during batch evaluation. "
            "Check logs for details. No report written.\n"
        )
        return 1

    sys.stdout.write(
        f"Evaluated {comparison.baseline.total_documents} document(s).\n"
        f"Baseline exact match: {comparison.baseline.exact_match_accuracy * 100:.1f}% "
        f"(missing rate: {comparison.baseline.missing_field_rate * 100:.1f}%)\n"
        f"Improved exact match: {comparison.improved.exact_match_accuracy * 100:.1f}% "
        f"(missing rate: {comparison.improved.missing_field_rate * 100:.1f}%)\n"
        f"Exact-match delta: {comparison.exact_match_delta * 100:+.1f}%\n"
        f"Reports written to: {args.output_dir}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
