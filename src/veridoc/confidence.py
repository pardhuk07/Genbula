"""Per-field heuristic confidence scoring for VeriDoc.

Owner: Member 2
Status: Standalone module (not yet wired into shared schemas or pipeline;
integrating into ExtractionResult/PipelineResult requires team approval).

Confidence Formula
------------------
For each of the seven invoice fields ``f`` in:
``("merchant", "invoice_number", "date", "items", "subtotal", "tax", "total")``

    C_f = sum(available signal scores) / len(available signal scores)

Signal Definitions (all normalized to [0.0, 1.0])
-------------------------------------------------
1. ``ocr_confidence``:
   Mean recognition confidence of ``OCRToken`` entries whose text matches the
   extracted field value (case-insensitive substring / token overlap; numeric
   string match for amounts). Unavailable (``None``) when ``ocr_result`` is not
   supplied, has no tokens, or no token matches the field.
2. ``format_match``:
   Deterministic format-validity score for the extracted value:
   - ``merchant``: 1.0 if trimmed length >= 2 and contains >= 2 letters, else 0.5.
   - ``invoice_number``: 1.0 if alphanumeric with at least one digit, else 0.5.
   - ``date``: 1.0 for valid ISO ``YYYY-MM-DD``, 0.7 for other non-empty date strings.
   - ``items``: fraction of items having non-empty name, non-negative price, and
     non-negative quantity (1.0 when complete; partial credit when qty is ``None``).
   - ``subtotal`` / ``tax`` / ``total``: 1.0 for finite non-negative numbers.
   Unavailable (``None``) when the field itself is missing.
3. ``multi_pass_agreement`` (optional, supplied by Member 3):
   Per-field agreement score in [0.0, 1.0] across multiple OCR/extraction passes.
4. ``input_quality`` (optional, supplied by Member 1):
   Document-level image quality score in [0.0, 1.0]. Raw metrics from Member 1's
   ``ImageQualityMetrics`` (``blur_variance``, ``skew_degrees``,
   ``contrast_stddev``, ``brightness_mean``) can be converted with
   ``normalize_image_quality()``:
   - ``blur_variance`` (Laplacian variance, >= 0): linear ramp ``[0, 150] -> [0, 1]``,
     clamped to ``1.0`` above ``150.0``.
   - ``skew_degrees`` (tilt angle): linear decay on ``abs(skew)`` from ``1.0`` at
     ``0°`` to ``0.0`` at ``>= 15°``.
   - ``contrast_stddev`` (grayscale std dev, >= 0): linear ramp ``[0, 60] -> [0, 1]``,
     clamped to ``1.0`` above ``60.0``.
   - ``brightness_mean`` (grayscale mean intensity, ``[0, 255]``): ``1.0`` inside
     ``[140, 235]``, linear ramp to ``0.0`` at ``0`` and ``255``.
   Note: ``veridoc.image_quality`` is not present on this branch yet, so these
   normalization bounds are conservative initial heuristics and should be
   re-aligned once Member 1's module is merged.

Unavailable-Signal Handling
---------------------------
- Missing/unavailable signals remain ``None`` and are **excluded** from both
  numerator and denominator; they are never treated as ``0.0``.
- Invalid optional inputs (non-numeric, ``bool``, ``NaN``, ``inf``) are rejected
  and treated as unavailable (``None``) rather than silently coerced.
- Valid out-of-range finite optional scores are clamped to ``[0.0, 1.0]`` with
  a logged warning.
- If zero signals are available for a field, ``score`` is ``None`` (unavailable).

Limitations
-----------
- Scores are **deterministic heuristic indicators**, NOT calibrated
  probabilities of correctness.
- Matching OCR tokens by text overlap can occasionally match repeated numbers
  (e.g., an item price equal to the subtotal).
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from veridoc.schemas import ExtractedDocument, OCRResult, OCRToken

logger = logging.getLogger(__name__)

SEVEN_FIELDS: tuple[str, ...] = (
    "merchant",
    "invoice_number",
    "date",
    "items",
    "subtotal",
    "tax",
    "total",
)

SIGNAL_NAMES: tuple[str, ...] = (
    "ocr_confidence",
    "format_match",
    "multi_pass_agreement",
    "input_quality",
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

IMAGE_QUALITY_METRICS: tuple[str, ...] = (
    "blur_variance",
    "skew_degrees",
    "contrast_stddev",
    "brightness_mean",
)

# Conservative initial normalization references (see module docstring).
_BLUR_SHARP_REF = 150.0
_SKEW_MAX_REF_DEG = 15.0
_CONTRAST_GOOD_REF = 60.0
_BRIGHTNESS_LOW_IDEAL = 140.0
_BRIGHTNESS_HIGH_IDEAL = 235.0


@dataclass(frozen=True)
class FieldConfidence:
    """Confidence score and contributing signals for a single invoice field."""

    field_name: str
    score: Optional[float]
    is_missing: bool
    signals: dict[str, Optional[float]]
    available_signal_count: int


def _extract_finite_metric(metrics: Any, key: str) -> Optional[float]:
    """Read a numeric metric from a mapping or attribute object safely."""
    raw = metrics.get(key) if isinstance(metrics, Mapping) else getattr(metrics, key, None)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("Ignoring invalid image-quality metric '%s': %r", key, raw)
        return None
    if not math.isfinite(value):
        logger.warning("Ignoring non-finite image-quality metric '%s': %r", key, raw)
        return None
    return value


def _normalize_blur_variance(value: float) -> Optional[float]:
    if value < 0.0:
        return None
    return max(0.0, min(1.0, value / _BLUR_SHARP_REF))


def _normalize_skew_degrees(value: float) -> float:
    return max(0.0, min(1.0, 1.0 - abs(value) / _SKEW_MAX_REF_DEG))


def _normalize_contrast_stddev(value: float) -> Optional[float]:
    if value < 0.0:
        return None
    return max(0.0, min(1.0, value / _CONTRAST_GOOD_REF))


def _normalize_brightness_mean(value: float) -> Optional[float]:
    if value < 0.0 or value > 255.0:
        return None
    if _BRIGHTNESS_LOW_IDEAL <= value <= _BRIGHTNESS_HIGH_IDEAL:
        return 1.0
    if value < _BRIGHTNESS_LOW_IDEAL:
        return value / _BRIGHTNESS_LOW_IDEAL
    return (255.0 - value) / (255.0 - _BRIGHTNESS_HIGH_IDEAL)


def normalize_image_quality(metrics: Any) -> Optional[float]:
    """Convert raw Member 1 image-quality metrics into a normalized score in [0.0, 1.0].

    Accepts a mapping or an object (such as ``ImageQualityMetrics``) exposing
    ``blur_variance``, ``skew_degrees``, ``contrast_stddev``, and
    ``brightness_mean``. Unavailable (``None``), non-finite, or out-of-domain
    metrics are excluded rather than treated as zero.

    Returns:
        Mean of available normalized metric scores in ``[0.0, 1.0]``, or
        ``None`` if no usable metrics are present.
    """
    if metrics is None:
        return None

    normalizers = (
        ("blur_variance", _normalize_blur_variance),
        ("skew_degrees", _normalize_skew_degrees),
        ("contrast_stddev", _normalize_contrast_stddev),
        ("brightness_mean", _normalize_brightness_mean),
    )

    scores: list[float] = []
    for key, fn in normalizers:
        raw_val = _extract_finite_metric(metrics, key)
        if raw_val is None:
            continue
        normalized = fn(raw_val)
        if normalized is not None:
            scores.append(normalized)

    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


def _normalize_optional_score(value: Any, label: str) -> Optional[float]:
    """Validate an optional external signal score in [0.0, 1.0]."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        logger.warning("Ignoring invalid %s signal value: %r", label, value)
        return None
    if not math.isfinite(numeric):
        logger.warning("Ignoring non-finite %s signal value: %r", label, value)
        return None
    if numeric < 0.0 or numeric > 1.0:
        clamped = max(0.0, min(1.0, numeric))
        logger.warning(
            "Clamping out-of-range %s signal value %r to %.2f.",
            label,
            value,
            clamped,
        )
        return clamped
    return numeric


def _coerce_doc_dict(extracted: ExtractedDocument | Mapping[str, Any]) -> dict[str, Any]:
    """Accept either an ExtractedDocument or a 7-field mapping."""
    if isinstance(extracted, ExtractedDocument):
        return extracted.model_dump()
    if isinstance(extracted, Mapping):
        return dict(extracted)
    raise ValueError(
        f"extracted must be ExtractedDocument or mapping, got {type(extracted).__name__}."
    )


def _is_field_missing(field_name: str, value: Any) -> bool:
    if field_name == "items":
        return not value
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _token_matches_amount(token_text: str, amount: float) -> bool:
    """Return True if token_text contains a formatted representation of amount."""
    cleaned = token_text.replace(",", "").replace(" ", "")
    candidates = {f"{amount:.2f}"}
    if float(amount).is_integer():
        candidates.add(str(int(amount)))
    return any(cand in cleaned for cand in candidates)


def _compute_ocr_signal(
    field_name: str,
    value: Any,
    tokens: list[OCRToken],
) -> Optional[float]:
    """Compute mean OCR confidence across tokens relevant to the extracted field."""
    if _is_field_missing(field_name, value) or not tokens:
        return None

    matched_confs: list[float] = []
    if field_name in ("merchant", "invoice_number", "date"):
        needle = str(value).strip().lower()
        if not needle:
            return None
        for token in tokens:
            hay = token.text.strip().lower()
            if not hay:
                continue
            if needle in hay or (len(hay) >= 3 and hay in needle):
                matched_confs.append(token.confidence)
    elif field_name in ("subtotal", "tax", "total"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        amount = float(value)
        if not math.isfinite(amount) or amount < 0:
            return None
        for token in tokens:
            if _token_matches_amount(token.text, amount):
                matched_confs.append(token.confidence)
    elif field_name == "items":
        item_needles: list[str] = []
        for item in value:
            name = item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None)
            if name and str(name).strip():
                item_needles.append(str(name).strip().lower())
        if not item_needles:
            return None
        for token in tokens:
            hay = token.text.strip().lower()
            if not hay:
                continue
            if any(n in hay or (len(hay) >= 3 and hay in n) for n in item_needles):
                matched_confs.append(token.confidence)

    if not matched_confs:
        return None
    return round(sum(matched_confs) / len(matched_confs), 4)


def _compute_format_signal(field_name: str, value: Any) -> Optional[float]:
    """Compute deterministic format-match score in [0.0, 1.0] for a present field."""
    if _is_field_missing(field_name, value):
        return None

    if field_name == "merchant":
        text = str(value).strip()
        if len(text) >= 2 and sum(ch.isalpha() for ch in text) >= 2:
            return 1.0
        return 0.5

    if field_name == "invoice_number":
        text = str(value).strip()
        if any(ch.isdigit() for ch in text) and re.match(r"^[A-Za-z0-9\-/_]+$", text):
            return 1.0
        return 0.5

    if field_name == "date":
        text = str(value).strip()
        if _ISO_DATE_RE.match(text):
            try:
                dt.date.fromisoformat(text)
                return 1.0
            except ValueError:
                return 0.0
        return 0.7

    if field_name in ("subtotal", "tax", "total"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0.0
        numeric = float(value)
        if math.isfinite(numeric) and numeric >= 0:
            return 1.0
        return 0.0

    if field_name == "items":
        if not isinstance(value, list) or not value:
            return None
        item_scores: list[float] = []
        for item in value:
            if isinstance(item, Mapping):
                name = item.get("name")
                qty = item.get("quantity")
                price = item.get("price")
            else:
                name = getattr(item, "name", None)
                qty = getattr(item, "quantity", None)
                price = getattr(item, "price", None)

            if not name or not str(name).strip():
                item_scores.append(0.0)
                continue
            price_ok = (
                price is not None
                and not isinstance(price, bool)
                and isinstance(price, (int, float))
                and math.isfinite(float(price))
                and float(price) >= 0
            )
            qty_ok = (
                qty is not None
                and not isinstance(qty, bool)
                and isinstance(qty, (int, float))
                and math.isfinite(float(qty))
                and float(qty) >= 0
            )
            if price_ok and qty_ok:
                item_scores.append(1.0)
            elif price_ok:
                item_scores.append(0.8)
            else:
                item_scores.append(0.4)
        return round(sum(item_scores) / len(item_scores), 4)

    return None


def score_field(
    field_name: str,
    value: Any,
    ocr_tokens: Optional[list[OCRToken]] = None,
    multi_pass_agreement: Optional[float] = None,
    input_quality: Optional[float] = None,
) -> FieldConfidence:
    """Compute an independent heuristic confidence score for a single field.

    Missing signals are excluded from the denominator and never treated as 0.0.
    If no signals are available, ``score`` is returned as ``None``.
    """
    is_missing = _is_field_missing(field_name, value)
    signals: dict[str, Optional[float]] = {
        "ocr_confidence": _compute_ocr_signal(field_name, value, ocr_tokens or []),
        "format_match": _compute_format_signal(field_name, value),
        "multi_pass_agreement": _normalize_optional_score(
            multi_pass_agreement, f"multi_pass_agreement[{field_name}]"
        ),
        "input_quality": _normalize_optional_score(input_quality, "input_quality"),
    }

    available = [val for val in signals.values() if val is not None]
    if not available:
        return FieldConfidence(
            field_name=field_name,
            score=None,
            is_missing=is_missing,
            signals=signals,
            available_signal_count=0,
        )

    final_score = round(sum(available) / len(available), 4)
    return FieldConfidence(
        field_name=field_name,
        score=final_score,
        is_missing=is_missing,
        signals=signals,
        available_signal_count=len(available),
    )


def score_document_fields(
    extracted: ExtractedDocument | Mapping[str, Any],
    ocr_result: Optional[OCRResult] = None,
    multi_pass_agreement: Optional[Mapping[str, Optional[float]]] = None,
    input_quality: Optional[float] = None,
) -> dict[str, FieldConfidence]:
    """Compute independent confidence scores for all seven invoice fields.

    Args:
        extracted: ExtractedDocument or 7-field dictionary.
        ocr_result: Optional OCRResult providing per-token confidence scores.
        multi_pass_agreement: Optional Member 3 per-field agreement scores in [0, 1].
        input_quality: Optional Member 1 image-quality score in [0, 1].

    Returns:
        Mapping of each of the seven field names to its FieldConfidence result.
    """
    data = _coerce_doc_dict(extracted)
    tokens = ocr_result.tokens if ocr_result is not None else []
    agreement_map = multi_pass_agreement or {}

    results: dict[str, FieldConfidence] = {}
    for field_name in SEVEN_FIELDS:
        results[field_name] = score_field(
            field_name=field_name,
            value=data.get(field_name),
            ocr_tokens=tokens,
            multi_pass_agreement=agreement_map.get(field_name),
            input_quality=input_quality,
        )
    return results
