"""Ground-truth-free per-field confidence scoring for VeriDoc.

Owner: Member 3
Backlog: M3-10b

Scoring Formula (identical function and weights for Baseline and Improved):
- Weights: W_OCR = 0.50, W_FORMAT = 0.25, W_ARITHMETIC = 0.25.
- Non-monetary fields (merchant, invoice_number, date): arithmetic is N/A, so
  score = (W_OCR * ocr + W_FORMAT * fmt) / (W_OCR + W_FORMAT).
- Monetary/items fields (items, subtotal, tax, total):
  score = W_OCR * ocr + W_FORMAT * fmt + W_ARITHMETIC * arith, where
  arith = 1.0 (agrees), 0.0 (mismatch), or 0.5 (check unavailable).
- Guards: missing values score 0.0; present values with no matching OCR token
  use ocr = 0.0 and are capped at NO_TOKEN_MATCH_CAP (0.45). Scores are
  clamped to [0.0, 1.0] and rounded to 4 decimals.

Signals used:
1. OCR confidence of the token(s) matching each extracted value (never the
   document-wide mean confidence).
2. Regex/format validity of the extracted value.
3. Arithmetic validation agreement:
   - subtotal, tax, total: abs((subtotal + tax) - total) <= ARITHMETIC_TOLERANCE.
   - items: sum(item.price) vs subtotal (or sum(item.price) + tax vs total
     when subtotal is missing and both tax and total are present).

This module never reads ground truth and never alters extracted values.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from pydantic import BaseModel, Field

from veridoc.schemas import ExtractedDocument, LineItem, OCRResult, OCRToken
from veridoc.validation import ARITHMETIC_TOLERANCE, TOP_LEVEL_FIELDS

logger = logging.getLogger(__name__)

W_OCR: float = 0.50
W_FORMAT: float = 0.25
W_ARITHMETIC: float = 0.25
NO_TOKEN_MATCH_CAP: float = 0.45
ARITHMETIC_UNAVAILABLE_SCORE: float = 0.50

_AMOUNT_MATCH_TOLERANCE = 0.005
_OCR_NUMERIC_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5"})
_OCR_NUMERIC_ALLOWED_RE = re.compile(r"^[0-9OoIlS.,]+$")
_TRAILING_COLON_DECIMAL_RE = re.compile(r"^(\d+):(\d{2})$")

_CURRENCY_PREFIX_END_RE = re.compile(
    r"(?:₹|\$|€|£|<|\brs\.?|\binr|\busd|\beur|\bgbp|\be(?=\s*$))\s*$",
    re.I,
)
_NUMERIC_RUN_RE = re.compile(
    r"[0-9OoIlS]+(?:[.,:][0-9OoIlS]+)*"
)

_BOILERPLATE_MERCHANT_RE = re.compile(
    r"^(?:tax\s+invoice|invoice|receipt|cash\s+memo|bill|original(?:\s+copy)?|"
    r"duplicate(?:\s+copy)?|welcome|thank\s+you|customer\s+copy|store\s+copy|"
    r"gst\s+invoice|retail\s+invoice|item|items|item\s+description|qty|quantity|"
    r"price|rate|amount|description|particulars|code)$",
    re.IGNORECASE,
)
_NON_MERCHANT_RE = re.compile(
    r"(?:\b(?:gstin|gst\s*no|gst|cgst|sgst|igst|vat|tax|pan|tin|phone|ph|tel|"
    r"mob|mobile|email|www|http|pin|pincode|zip|address|addr|road|street|"
    r"invoice|inv\s*no|bill\s*no|receipt\s*no|order\s*no|date|time|"
    r"sub[\s\-]*total|total|qty|quantity|items?|amount|balance|discount)\b|@)",
    re.IGNORECASE,
)
_REPEATED_PUNCT_RE = re.compile(r"[.,;:!?]{2,}")
_TRAILING_STRAY_PUNCT_RE = re.compile(r"[!?;:'\"]$")
_INTERNAL_DOT_ARTIFACT_RE = re.compile(r"[A-Za-z]{2,}\.[A-Za-z]{2,}")
_ALLOWED_TRAILING_DOT_SUFFIXES: frozenset[str] = frozenset(
    {
        "co", "inc", "ltd", "llc", "corp", "pvt", "llp", "jr", "sr",
        "bros", "dept", "mfg", "assoc", "intl", "st", "dr", "mr", "mrs",
        "no", "oz", "lb", "lbs", "pk", "pcs", "pc", "ea", "kg", "gm", "ml",
    }
)
_ITEM_HEADER_NOISE_RE = re.compile(
    r"\b(?:item\s+description|description|particulars|subtotal|grand\s+total|"
    r"vat\s*\d+%?|gst\s*\d+%?|tax\s*\d+%?)\b",
    re.IGNORECASE,
)


def _has_suspicious_ocr_punctuation(text: str) -> bool:
    """Return True if text shows OCR speckle/punctuation artifacts.

    Allows legitimate business/unit abbreviations ending with a single dot
    (e.g., ``Co.``, ``Ltd.``, ``oz.``) and internal numeric decimals (``1.5L``),
    while flagging repeated punctuation (``..``), trailing stray symbols
    (``!``, ``;``, stray ``.``), and dots glued inside words (``Greek.Yogurt``).
    """
    cleaned = text.strip()
    if not cleaned:
        return False
    if _REPEATED_PUNCT_RE.search(cleaned):
        return True
    if _TRAILING_STRAY_PUNCT_RE.search(cleaned):
        return True
    if _INTERNAL_DOT_ARTIFACT_RE.search(cleaned):
        return True
    if cleaned.endswith("."):
        stem = cleaned[:-1].rstrip()
        last_word = stem.split()[-1].lower() if stem.split() else ""
        if last_word not in _ALLOWED_TRAILING_DOT_SUFFIXES:
            return True
    return False

_INVOICE_NUMBER_FORMAT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-/_]{1,31}$")
_INVOICE_LABEL_RE = re.compile(
    r"\b(?:tax\s+invoice|inv[o0]j?ce|invoice|inv\.?|b[il1]{2}l|bill|receipt|"
    r"rcpt|order|doc|ref(?:erence)?)\b",
    re.IGNORECASE,
)

_ISO_STRICT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATE_LABEL_RE = re.compile(
    r"\b(?:invoice\s+date|inv\.?\s+date|bill\s+date|receipt\s+date|dated?|issued?)\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(?P<y>\d{4})[/\-.](?P<m>\d{1,2})[/\-.](?P<d>\d{1,2})\b")
_DMY_DATE_RE = re.compile(r"\b(?P<a>\d{1,2})[/\-.](?P<b>\d{1,2})[/\-.](?P<y>\d{2,4})\b")
_DMY_TEXT_DATE_RE = re.compile(
    r"\b(?P<d>\d{1,2})[\s\-/]+(?P<mon>[A-Za-z]{3,9})\.?,?[\s\-/]+(?P<y>\d{2,4})\b",
    re.IGNORECASE,
)
_MDY_TEXT_DATE_RE = re.compile(
    r"\b(?P<mon>[A-Za-z]{3,9})\.?\s+(?P<d>\d{1,2}),?\s+(?P<y>\d{2,4})\b",
    re.IGNORECASE,
)

_MONTHS: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_TAX_EXCLUDE_RE = re.compile(
    r"\b(?:tax\s+invoice|taxable|before\s+tax|gstin|gst\s*no|tax\s+id|"
    r"excl\.?\s*tax|tax[\-\s]?exempt)\b",
    re.IGNORECASE,
)
_TOTAL_EXCLUDE_RE = re.compile(
    r"\b(?:sub[\s\-]*total|total\s+(?:tax|gst|vat|qty|quantity|items?|pcs|"
    r"savings?|discount|before\s+tax))\b",
    re.IGNORECASE,
)

# Strict structural patterns so summary matching accepts only real label/value
# tokens and ignores prose/footer notes or equations (with or without "Note:").
_SUMMARY_CURR_PRE_STR = r"(?:₹|\$|€|£|<|\brs\.?|\binr|\busd|\beur|\bgbp|e(?=\s*[0-9OoIlS]))"
_SUMMARY_CURR_POST_STR = r"(?:₹|\$|€|£|\brs\.?|\binr|\busd|\beur|\bgbp)"
_SUMMARY_AMT_STR = r"[0-9OoIlS]+(?:[.,:][0-9OoIlS]+)*"
_SUMMARY_LABEL_BODY: dict[str, str] = {
    "subtotal": r"(?:sub[\s\-]*total|net\s+amount|taxable\s+amount|total\s+before\s+tax)",
    "tax": (
        r"(?:total\s+tax|sales\s+tax|tax|vat|gst|igst)"
        r"(?:\s*(?:@\s*)?\(?\s*\d+(?:\.\d+)?\s*%\s*\)?)?"
    ),
    "total": (
        r"(?:grand\s+total|total\s+amount|amount\s+payable|net\s+payable|"
        r"balance\s+due|total\s+due|bill\s+total|invoice\s+total|final\s+total|"
        r"tot[ao][l!1])"
    ),
}
_SUMMARY_LABEL_ONLY_RES: dict[str, re.Pattern[str]] = {
    name: re.compile(rf"^\s*[.,;:\s]*{body}\s*[:\-=.,;!]*\s*$", re.IGNORECASE)
    for name, body in _SUMMARY_LABEL_BODY.items()
}
_SUMMARY_LABELED_AMOUNT_RES: dict[str, re.Pattern[str]] = {
    name: re.compile(
        rf"^\s*[.,;:\s]*{body}(?:\s*[:\-=.,;]+\s*|\s+)"
        rf"(?:{_SUMMARY_CURR_PRE_STR}\s*)?{_SUMMARY_AMT_STR}"
        rf"(?:\s*{_SUMMARY_CURR_POST_STR})?\s*[:.,;]*\s*$",
        re.IGNORECASE,
    )
    for name, body in _SUMMARY_LABEL_BODY.items()
}
_STANDALONE_AMOUNT_RE = re.compile(
    rf"^\s*(?:{_SUMMARY_CURR_PRE_STR}\s*)?{_SUMMARY_AMT_STR}"
    rf"(?:\s*{_SUMMARY_CURR_POST_STR})?\s*[:.,;]*\s*$",
    re.IGNORECASE,
)

_ANY_SUMMARY_LABEL_RE = re.compile(
    r"\b(?:sub[\s\-]*total|grand\s+total|total\s+amount|amount\s+payable|"
    r"net\s+payable|net\s+amount|taxable\s+amount|total\s+before\s+tax|"
    r"balance\s+due|total\s+due|bill\s+total|invoice\s+total|final\s+total|"
    r"total\s+tax|sales\s+tax|tax|vat|gst|igst|tot[ao][l!1])\b",
    re.IGNORECASE,
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WORD_RE = re.compile(r"[a-z0-9]+")


class FieldConfidenceSignals(BaseModel):
    """Measurable, ground-truth-free signals behind a field confidence score."""

    present: bool
    ocr_token_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    matched_token_count: int = Field(default=0, ge=0)
    matched_token_texts: list[str] = Field(default_factory=list)
    format_match: Optional[bool] = None
    format_score: float = Field(default=0.0, ge=0.0, le=1.0)
    arithmetic_agrees: Optional[bool] = None
    arithmetic_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    validation_warning: Optional[str] = None
    reasons: list[str] = Field(default_factory=list)


class FieldConfidence(BaseModel):
    """Confidence score (0-1) and measurable signals for one top-level field."""

    field_name: str
    score: float = Field(..., ge=0.0, le=1.0)
    signals: FieldConfidenceSignals


class DocumentConfidence(BaseModel):
    """Per-field confidence scores and summary mean for one extraction run."""

    fields: dict[str, FieldConfidence] = Field(default_factory=dict)
    mean_score: float = Field(..., ge=0.0, le=1.0)
    arithmetic_agrees: Optional[bool] = None


class _IndexedToken:
    """Internal wrapper combining an OCR token with page and vertical position."""

    __slots__ = ("page_number", "index", "token", "y_center", "height")

    def __init__(self, page_number: int, index: int, token: OCRToken) -> None:
        self.page_number = page_number
        self.index = index
        self.token = token
        if token.bbox and len(token.bbox) >= 2:
            ys = [pt[1] for pt in token.bbox]
            self.y_center: Optional[float] = (min(ys) + max(ys)) / 2.0
            self.height: Optional[float] = max(1.0, max(ys) - min(ys))
        else:
            self.y_center = None
            self.height = None


def _clamp01(value: float) -> float:
    """Clamp a float strictly to [0.0, 1.0]."""
    return max(0.0, min(1.0, value))


def _round_score(value: float) -> float:
    """Clamp and round a score cleanly to 4 decimal places."""
    return round(_clamp01(value), 4)


def _normalize_text(text: str) -> str:
    """Lowercase and collapse non-alphanumeric runs to single spaces."""
    return _NON_ALNUM_RE.sub(" ", text.lower()).strip()


def _words(text: str) -> list[str]:
    """Return lowercase alphanumeric word tokens from text."""
    return _WORD_RE.findall(text.lower())


def _index_tokens(
    ocr_results: Optional[OCRResult | Sequence[OCRResult]],
) -> tuple[list[_IndexedToken], float]:
    """Flatten one or more OCRResult objects into indexed tokens + median height."""
    if ocr_results is None:
        return [], 0.0
    results = [ocr_results] if isinstance(ocr_results, OCRResult) else list(ocr_results)

    indexed: list[_IndexedToken] = []
    heights: list[float] = []
    for res in results:
        for idx, tok in enumerate(res.tokens):
            if not tok.text or not tok.text.strip():
                continue
            item = _IndexedToken(page_number=res.page_number, index=idx, token=tok)
            indexed.append(item)
            if item.height is not None:
                heights.append(item.height)

    median_height = 0.0
    if heights:
        heights.sort()
        median_height = heights[len(heights) // 2]
    return indexed, median_height


def _same_row(a: _IndexedToken, b: _IndexedToken, median_height: float) -> bool:
    """Return True if two tokens on the same page share a visual horizontal row."""
    if a.page_number != b.page_number or a.y_center is None or b.y_center is None:
        return False
    threshold = max(6.0, median_height * 0.6) if median_height > 0 else 6.0
    return abs(a.y_center - b.y_center) <= threshold


def _select_by_label_proximity(
    candidates: list[_IndexedToken],
    label_tokens: list[_IndexedToken],
    median_height: float,
) -> list[_IndexedToken]:
    """Prefer same-row label matches, then following-token, then preceding-token."""
    if not candidates or not label_tokens:
        return []
    same_row_hits = [
        cand
        for cand in candidates
        if any(_same_row(cand, lbl, median_height) for lbl in label_tokens)
    ]
    if same_row_hits:
        return same_row_hits
    after_hits = [
        cand
        for cand in candidates
        if any(
            cand.page_number == lbl.page_number and cand.index == lbl.index + 1
            for lbl in label_tokens
        )
    ]
    if after_hits:
        return after_hits
    return [
        cand
        for cand in candidates
        if any(
            cand.page_number == lbl.page_number and cand.index == lbl.index - 1
            for lbl in label_tokens
        )
    ]


def _add_reason(reasons: list[str], reason: str) -> None:
    """Append a reason once while preserving insertion order."""
    if reason not in reasons:
        reasons.append(reason)


def _unique_texts(tokens: Sequence[_IndexedToken]) -> list[str]:
    """Return deduplicated token texts preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in tokens:
        text = item.token.text
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _unique_tokens(tokens: Sequence[_IndexedToken]) -> list[_IndexedToken]:
    """Deduplicate indexed tokens by (page_number, index)."""
    seen: set[tuple[int, int]] = set()
    out: list[_IndexedToken] = []
    for item in tokens:
        key = (item.page_number, item.index)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _normalize_year(raw_year: str) -> Optional[int]:
    year = int(raw_year)
    if len(raw_year) == 2:
        return 2000 + year
    if 1990 <= year <= 2100:
        return year
    return None


def _safe_iso_date(year: Optional[int], month: int, day: int) -> Optional[str]:
    if year is None:
        return None
    try:
        return dt.date(year, month, day).isoformat()
    except ValueError:
        return None


def _date_spans_and_values(text: str) -> list[tuple[int, int, str, Optional[str]]]:
    """Extract (start, end, primary_iso, alt_swapped_iso) date candidates."""
    found: list[tuple[int, int, str, Optional[str]]] = []

    for match in _ISO_DATE_RE.finditer(text):
        iso = _safe_iso_date(
            _normalize_year(match.group("y")),
            int(match.group("m")),
            int(match.group("d")),
        )
        if iso is not None:
            found.append((match.start(), match.end(), iso, None))

    for match in _DMY_TEXT_DATE_RE.finditer(text):
        month = _MONTHS.get(match.group("mon").lower())
        iso = _safe_iso_date(_normalize_year(match.group("y")), month, int(match.group("d"))) \
            if month is not None else None
        if iso is not None:
            found.append((match.start(), match.end(), iso, None))

    for match in _MDY_TEXT_DATE_RE.finditer(text):
        month = _MONTHS.get(match.group("mon").lower())
        iso = _safe_iso_date(_normalize_year(match.group("y")), month, int(match.group("d"))) \
            if month is not None else None
        if iso is not None:
            found.append((match.start(), match.end(), iso, None))

    for match in _DMY_DATE_RE.finditer(text):
        start, end = match.start(), match.end()
        if any(s <= start and end <= e for s, e, _, _ in found):
            continue
        first = int(match.group("a"))
        second = int(match.group("b"))
        year = _normalize_year(match.group("y"))
        alt_iso: Optional[str] = None
        if first > 12:
            iso = _safe_iso_date(year, second, first)
        elif second > 12:
            iso = _safe_iso_date(year, first, second)
        else:
            iso = _safe_iso_date(year, second, first)
            alt_iso = _safe_iso_date(year, first, second)
        if iso is not None:
            found.append((start, end, iso, alt_iso))

    return found


def _parse_numeric_candidate(raw: str) -> tuple[Optional[float], bool]:
    """Parse a numeric token; returns (value, used_ocr_confusion_cleanup)."""
    stripped = raw.strip().rstrip(":.,;")
    colon_match = _TRAILING_COLON_DECIMAL_RE.match(stripped)
    if colon_match:
        stripped = f"{colon_match.group(1)}.{colon_match.group(2)}"
    cleaned = re.sub(r"\s+", "", stripped)
    if not cleaned or not _OCR_NUMERIC_ALLOWED_RE.match(cleaned):
        return None, False
    if not any(ch.isdigit() for ch in cleaned):
        return None, False

    translated = cleaned.translate(_OCR_NUMERIC_MAP)
    used_confusion_map = translated != cleaned

    if "," in translated and "." in translated:
        if translated.rfind(",") > translated.rfind("."):
            normalized = translated.replace(".", "").replace(",", ".")
        else:
            normalized = translated.replace(",", "")
    elif "," in translated:
        parts = translated.split(",")
        if len(parts) == 2 and len(parts[1]) == 2:
            normalized = translated.replace(",", ".")
        elif all(len(part) in (2, 3) for part in parts[1:]):
            normalized = translated.replace(",", "")
        else:
            return None, False
    elif translated.count(".") > 1:
        normalized = translated.replace(".", "")
    else:
        normalized = translated

    try:
        value = float(normalized)
    except ValueError:
        return None, False
    if not math.isfinite(value) or value < 0:
        return None, False
    return round(value, 2), used_confusion_map


def _extract_token_amounts(text: str) -> list[tuple[float, bool, bool]]:
    """Extract (amount, has_currency_or_decimal, ocr_normalized) from token text."""
    date_spans = [(s, e) for s, e, _, _ in _date_spans_and_values(text)]
    amounts: list[tuple[float, bool, bool]] = []

    for match in _NUMERIC_RUN_RE.finditer(text):
        start, end = match.start(), match.end()
        if any(not (end <= ds or start >= de) for ds, de in date_spans):
            continue

        after = text[end:]
        if after.lstrip().startswith("%"):
            continue
        if after and (after[0].isalnum() or after[0] in "-/"):
            # Allow trailing currency suffix letters? Only single currency signs handled.
            continue

        before = text[:start]
        raw_num = match.group(0)
        has_decimal = "." in raw_num or "," in raw_num or ":" in raw_num
        has_currency = bool(_CURRENCY_PREFIX_END_RE.search(before))
        if has_currency and before.rstrip().upper().endswith("E") and not has_decimal:
            has_currency = False
        if not has_currency and before:
            prev = before[-1]
            if prev.isalnum() or prev in "-/":
                continue

        parsed, used_confusion_map = _parse_numeric_candidate(raw_num)
        if parsed is None:
            continue

        amounts.append((parsed, has_currency or has_decimal, used_confusion_map))

    return amounts


def _matches_summary_label(text: str, field_name: str) -> bool:
    """Return True if text is a standalone summary label token for subtotal/tax/total."""
    pattern = _SUMMARY_LABEL_ONLY_RES.get(field_name)
    if pattern is None or not pattern.match(text):
        return False
    if field_name == "tax":
        return not bool(_TAX_EXCLUDE_RE.search(text))
    if field_name == "total":
        return not bool(_TOTAL_EXCLUDE_RE.search(text))
    return True


def _is_labeled_summary_amount_token(text: str, field_name: str) -> bool:
    """Return True if text is a real single-token '<label> <amount>' summary line."""
    pattern = _SUMMARY_LABELED_AMOUNT_RES.get(field_name)
    if pattern is None or not pattern.match(text):
        return False
    if field_name == "tax":
        return not bool(_TAX_EXCLUDE_RE.search(text))
    if field_name == "total":
        return not bool(_TOTAL_EXCLUDE_RE.search(text))
    return True


def _is_standalone_amount_token(text: str) -> bool:
    """Return True if text contains only an optional currency symbol and amount."""
    return bool(_STANDALONE_AMOUNT_RE.match(text))


def _match_amount_tokens(
    target: float,
    indexed_tokens: list[_IndexedToken],
    median_height: float,
    field_name: Optional[str] = None,
) -> tuple[list[_IndexedToken], bool]:
    """Find best matching OCR tokens for a monetary value.

    Returns (matched_tokens, used_ocr_confusion_cleanup).
    """
    candidates: list[tuple[_IndexedToken, bool, bool]] = []
    for item in indexed_tokens:
        for amount, is_monetary, used_map in _extract_token_amounts(item.token.text):
            if abs(amount - target) <= _AMOUNT_MATCH_TOLERANCE:
                candidates.append((item, is_monetary, used_map))
                break

    if not candidates:
        return [], False

    # Filter helper: prefer monetary (currency/decimal) tokens when available.
    def _prefer_monetary(
        pool: list[tuple[_IndexedToken, bool, bool]],
    ) -> list[tuple[_IndexedToken, bool, bool]]:
        monetary = [entry for entry in pool if entry[1]]
        return monetary if monetary else pool

    if field_name in ("subtotal", "tax", "total"):
        same_token_label = [
            entry
            for entry in candidates
            if _is_labeled_summary_amount_token(entry[0].token.text, field_name)
        ]
        if same_token_label:
            chosen = _prefer_monetary(same_token_label)
            return [e[0] for e in chosen], any(e[2] for e in chosen)

        label_tokens = [
            item for item in indexed_tokens if _matches_summary_label(item.token.text, field_name)
        ]
        standalone_pool = [
            entry for entry in candidates if _is_standalone_amount_token(entry[0].token.text)
        ]
        adj_tokens = _select_by_label_proximity(
            [entry[0] for entry in standalone_pool],
            label_tokens,
            median_height,
        )
        if adj_tokens:
            adj_keys = {(tok.page_number, tok.index) for tok in adj_tokens}
            adjacent_label = [
                entry
                for entry in standalone_pool
                if (entry[0].page_number, entry[0].index) in adj_keys
            ]
            chosen = _prefer_monetary(adjacent_label)
            return [e[0] for e in chosen], any(e[2] for e in chosen)

        if standalone_pool:
            chosen = _prefer_monetary(standalone_pool)
            return [e[0] for e in chosen], any(e[2] for e in chosen)
        return [], False

    # Line-item price: avoid summary label lines when non-summary tokens exist.
    non_summary = [
        entry
        for entry in candidates
        if not _ANY_SUMMARY_LABEL_RE.search(entry[0].token.text)
    ]
    pool = non_summary if non_summary else candidates
    chosen = _prefer_monetary(pool)
    return [e[0] for e in chosen], any(e[2] for e in chosen)


def _match_text_tokens(
    target: str,
    indexed_tokens: list[_IndexedToken],
    prefer_top: bool = False,
) -> tuple[list[_IndexedToken], float]:
    """Match a phrase against OCR tokens; returns (matched_tokens, coverage)."""
    norm_target = _normalize_text(target)
    if not norm_target:
        return [], 0.0

    # 1. Exact or phrase-contained match inside a single OCR token.
    exact_matches = [
        item for item in indexed_tokens if _normalize_text(item.token.text) == norm_target
    ]
    if exact_matches:
        return [exact_matches[0]] if prefer_top else exact_matches, 1.0

    phrase_re = re.compile(rf"(?<!\w){re.escape(norm_target)}(?!\w)")
    contained = [
        item for item in indexed_tokens if phrase_re.search(_normalize_text(item.token.text))
    ]
    if contained:
        return [contained[0]] if prefer_top else contained, 1.0

    # 2. Word-level match across tokens (handles multi-token splits).
    target_words = _words(target)
    if not target_words:
        return [], 0.0

    matched_words: set[str] = set()
    matched_tokens: list[_IndexedToken] = []
    for item in indexed_tokens:
        tok_words = set(_words(item.token.text))
        overlap = tok_words.intersection(target_words)
        if overlap:
            matched_tokens.append(item)
            matched_words.update(overlap)

    if not matched_tokens:
        return [], 0.0

    coverage = len(matched_words) / len(set(target_words))
    return _unique_tokens(matched_tokens), coverage


def _match_invoice_number_tokens(
    target: str,
    indexed_tokens: list[_IndexedToken],
    median_height: float,
) -> list[_IndexedToken]:
    """Find OCR token(s) matching an invoice number with strict boundaries."""
    cleaned = target.strip()
    if not cleaned:
        return []

    boundary_re = re.compile(
        rf"(?<![A-Za-z0-9\-/_]){re.escape(cleaned)}(?![A-Za-z0-9\-/_])",
        re.IGNORECASE,
    )
    direct = [item for item in indexed_tokens if boundary_re.search(item.token.text)]
    if direct:
        labeled = [item for item in direct if _INVOICE_LABEL_RE.search(item.token.text)]
        if labeled:
            return labeled
        label_tokens = [
            item for item in indexed_tokens if _INVOICE_LABEL_RE.search(item.token.text)
        ]
        adj = _select_by_label_proximity(direct, label_tokens, median_height)
        return adj if adj else direct

    # Fallback: join up to 3 consecutive tokens on the same page for split IDs.
    compact_target = re.sub(r"[^a-z0-9]+", "", cleaned.lower())
    if not compact_target:
        return []
    for window_size in (2, 3):
        for start in range(len(indexed_tokens) - window_size + 1):
            window = indexed_tokens[start : start + window_size]
            if len({item.page_number for item in window}) != 1:
                continue
            joined = "".join(item.token.text for item in window)
            if boundary_re.search(joined):
                return list(window)
    return []


def _match_date_tokens(
    target_iso: Optional[str],
    raw_value: str,
    indexed_tokens: list[_IndexedToken],
    median_height: float,
) -> list[_IndexedToken]:
    """Find OCR token(s) matching the extracted date."""
    if target_iso is None:
        matched, coverage = _match_text_tokens(raw_value, indexed_tokens)
        return matched if coverage >= 1.0 else []

    exact_hits: list[_IndexedToken] = []
    swapped_hits: list[_IndexedToken] = []
    for item in indexed_tokens:
        for _, _, primary, alt in _date_spans_and_values(item.token.text):
            if primary == target_iso:
                exact_hits.append(item)
                break
            if alt == target_iso:
                swapped_hits.append(item)
                break

    candidates = exact_hits if exact_hits else swapped_hits
    if candidates:
        labeled = [item for item in candidates if _DATE_LABEL_RE.search(item.token.text)]
        if labeled:
            return labeled
        label_tokens = [
            item for item in indexed_tokens if _DATE_LABEL_RE.search(item.token.text)
        ]
        adj = _select_by_label_proximity(candidates, label_tokens, median_height)
        return adj if adj else candidates

    # Handle dates split across 2-3 consecutive tokens on the same page.
    for window_size in (2, 3):
        for start in range(len(indexed_tokens) - window_size + 1):
            window = indexed_tokens[start : start + window_size]
            if len({item.page_number for item in window}) != 1:
                continue
            joined = " ".join(item.token.text for item in window)
            for _, _, primary, alt in _date_spans_and_values(joined):
                if primary == target_iso or alt == target_iso:
                    return list(window)
    return []


def _compute_score(
    ocr_score: Optional[float],
    format_score: float,
    arithmetic_score: Optional[float],
    has_token_match: bool,
    reasons: list[str],
    has_any_tokens: bool,
) -> float:
    """Apply the single shared weighting formula and missing-token guard."""
    effective_ocr = ocr_score if ocr_score is not None else 0.0
    if arithmetic_score is None:
        raw = (W_OCR * effective_ocr + W_FORMAT * format_score) / (W_OCR + W_FORMAT)
    else:
        raw = W_OCR * effective_ocr + W_FORMAT * format_score + W_ARITHMETIC * arithmetic_score

    if not has_token_match:
        _add_reason(
            reasons,
            "no_matching_ocr_token" if has_any_tokens else "no_ocr_tokens_available",
        )
        raw = min(raw, NO_TOKEN_MATCH_CAP)

    return _round_score(raw)


def _find_field_warning(
    field_name: str,
    warnings: Sequence[str],
    is_arithmetic_field: bool = False,
) -> Optional[str]:
    """Collect validation warning messages relevant to a given field."""
    relevant: list[str] = []
    field_marker = f"'{field_name}'"
    for msg in warnings:
        if field_marker in msg:
            relevant.append(msg)
        elif field_name == "items" and "line item" in msg.lower():
            relevant.append(msg)
        elif is_arithmetic_field and msg.startswith("Arithmetic mismatch:"):
            relevant.append(msg)
    return "; ".join(relevant) if relevant else None


def _missing_field_confidence(
    field_name: str,
    warnings: Sequence[str],
) -> FieldConfidence:
    """Return a zero-score FieldConfidence for a missing/empty top-level field."""
    warning = _find_field_warning(field_name, warnings)
    return FieldConfidence(
        field_name=field_name,
        score=0.0,
        signals=FieldConfidenceSignals(
            present=False,
            ocr_token_confidence=None,
            matched_token_count=0,
            matched_token_texts=[],
            format_match=None,
            format_score=0.0,
            arithmetic_agrees=None,
            arithmetic_score=None,
            validation_warning=warning,
            reasons=["missing_value"],
        ),
    )


def _score_merchant(
    value: Optional[str],
    indexed_tokens: list[_IndexedToken],
    warnings: Sequence[str],
) -> FieldConfidence:
    if value is None or not value.strip():
        return _missing_field_confidence("merchant", warnings)

    reasons: list[str] = []
    cleaned = value.strip()
    has_punct_artifact = _has_suspicious_ocr_punctuation(cleaned)
    format_ok = (
        2 <= len(cleaned) <= 80
        and sum(ch.isalpha() for ch in cleaned) >= 2
        and not _BOILERPLATE_MERCHANT_RE.match(cleaned)
        and not _NON_MERCHANT_RE.search(cleaned)
        and not has_punct_artifact
    )
    format_score = 1.0 if format_ok else 0.0
    if not format_ok:
        _add_reason(reasons, "format_mismatch")
    if has_punct_artifact:
        _add_reason(reasons, "ocr_punctuation_artifact")
    _add_reason(reasons, "no_arithmetic_check")

    matched, coverage = _match_text_tokens(cleaned, indexed_tokens, prefer_top=True)
    ocr_conf: Optional[float] = None
    if matched:
        base_conf = sum(item.token.confidence for item in matched) / len(matched)
        ocr_conf = _round_score(base_conf * coverage)
        if coverage < 1.0:
            _add_reason(reasons, "partial_token_match")

    score = _compute_score(
        ocr_score=ocr_conf,
        format_score=format_score,
        arithmetic_score=None,
        has_token_match=bool(matched),
        reasons=reasons,
        has_any_tokens=bool(indexed_tokens),
    )
    return FieldConfidence(
        field_name="merchant",
        score=score,
        signals=FieldConfidenceSignals(
            present=True,
            ocr_token_confidence=ocr_conf,
            matched_token_count=len(matched),
            matched_token_texts=_unique_texts(matched),
            format_match=format_ok,
            format_score=format_score,
            arithmetic_agrees=None,
            arithmetic_score=None,
            validation_warning=_find_field_warning("merchant", warnings),
            reasons=reasons,
        ),
    )


def _score_invoice_number(
    value: Optional[str],
    indexed_tokens: list[_IndexedToken],
    median_height: float,
    warnings: Sequence[str],
) -> FieldConfidence:
    if value is None or not value.strip():
        return _missing_field_confidence("invoice_number", warnings)

    reasons: list[str] = []
    cleaned = value.strip()
    format_ok = bool(_INVOICE_NUMBER_FORMAT_RE.match(cleaned)) and any(
        ch.isdigit() for ch in cleaned
    )
    format_score = 1.0 if format_ok else 0.0
    if not format_ok:
        _add_reason(reasons, "format_mismatch")
    _add_reason(reasons, "no_arithmetic_check")

    matched = _match_invoice_number_tokens(cleaned, indexed_tokens, median_height)
    ocr_conf: Optional[float] = None
    if matched:
        ocr_conf = _round_score(sum(item.token.confidence for item in matched) / len(matched))

    score = _compute_score(
        ocr_score=ocr_conf,
        format_score=format_score,
        arithmetic_score=None,
        has_token_match=bool(matched),
        reasons=reasons,
        has_any_tokens=bool(indexed_tokens),
    )
    return FieldConfidence(
        field_name="invoice_number",
        score=score,
        signals=FieldConfidenceSignals(
            present=True,
            ocr_token_confidence=ocr_conf,
            matched_token_count=len(matched),
            matched_token_texts=_unique_texts(matched),
            format_match=format_ok,
            format_score=format_score,
            arithmetic_agrees=None,
            arithmetic_score=None,
            validation_warning=_find_field_warning("invoice_number", warnings),
            reasons=reasons,
        ),
    )


def _score_date(
    value: Optional[str],
    indexed_tokens: list[_IndexedToken],
    median_height: float,
    warnings: Sequence[str],
) -> FieldConfidence:
    if value is None or not value.strip():
        return _missing_field_confidence("date", warnings)

    reasons: list[str] = []
    cleaned = value.strip()
    parsed_iso: Optional[str] = None
    format_ok = False
    format_score = 0.0

    if _ISO_STRICT_RE.match(cleaned):
        try:
            parsed_date = dt.date.fromisoformat(cleaned)
            if 1990 <= parsed_date.year <= 2100:
                parsed_iso = parsed_date.isoformat()
                format_ok = True
                format_score = 1.0
        except ValueError:
            pass
    else:
        candidates = _date_spans_and_values(cleaned)
        if candidates:
            parsed_iso = candidates[0][2]
            format_ok = True
            format_score = 0.75
            _add_reason(reasons, "non_iso_date_format")

    if not format_ok:
        _add_reason(reasons, "format_mismatch")
    _add_reason(reasons, "no_arithmetic_check")

    matched = _match_date_tokens(parsed_iso, cleaned, indexed_tokens, median_height)
    ocr_conf: Optional[float] = None
    if matched:
        ocr_conf = _round_score(sum(item.token.confidence for item in matched) / len(matched))

    score = _compute_score(
        ocr_score=ocr_conf,
        format_score=format_score,
        arithmetic_score=None,
        has_token_match=bool(matched),
        reasons=reasons,
        has_any_tokens=bool(indexed_tokens),
    )
    return FieldConfidence(
        field_name="date",
        score=score,
        signals=FieldConfidenceSignals(
            present=True,
            ocr_token_confidence=ocr_conf,
            matched_token_count=len(matched),
            matched_token_texts=_unique_texts(matched),
            format_match=format_ok,
            format_score=format_score,
            arithmetic_agrees=None,
            arithmetic_score=None,
            validation_warning=_find_field_warning("date", warnings),
            reasons=reasons,
        ),
    )


def _is_valid_amount_format(value: float) -> bool:
    """Return True if value is finite, non-negative, and has at most 2 decimals."""
    return math.isfinite(value) and value >= 0 and abs(value - round(value, 2)) < 1e-9


def _check_summary_arithmetic(document: ExtractedDocument) -> Optional[bool]:
    """Check subtotal + tax == total within ARITHMETIC_TOLERANCE when all 3 exist."""
    if document.subtotal is None or document.tax is None or document.total is None:
        return None
    return abs((document.subtotal + document.tax) - document.total) <= ARITHMETIC_TOLERANCE


def _check_items_arithmetic(document: ExtractedDocument) -> tuple[Optional[bool], Optional[str]]:
    """Check sum(item.price) against subtotal (or + tax == total)."""
    if not document.items:
        return None, None
    if any(item.price is None for item in document.items):
        return None, "items_missing_prices"

    items_sum = round(
        sum(float(item.price) for item in document.items if item.price is not None),
        2,
    )
    if document.subtotal is not None:
        agrees = abs(items_sum - document.subtotal) <= ARITHMETIC_TOLERANCE
        return agrees, None if agrees else "items_sum_mismatch"
    if document.tax is not None and document.total is not None:
        agrees = abs((items_sum + document.tax) - document.total) <= ARITHMETIC_TOLERANCE
        return agrees, None if agrees else "items_sum_mismatch"
    return None, "arithmetic_check_unavailable"


def _score_amount_field(
    field_name: str,
    value: Optional[float],
    indexed_tokens: list[_IndexedToken],
    median_height: float,
    summary_agrees: Optional[bool],
    warnings: Sequence[str],
) -> FieldConfidence:
    if value is None:
        return _missing_field_confidence(field_name, warnings)

    reasons: list[str] = []
    format_ok = _is_valid_amount_format(value)
    format_score = 1.0 if format_ok else 0.0
    if not format_ok:
        _add_reason(reasons, "format_mismatch")

    matched, used_confusion_map = _match_amount_tokens(
        value,
        indexed_tokens,
        median_height,
        field_name=field_name,
    )
    ocr_conf: Optional[float] = None
    if matched:
        ocr_conf = _round_score(sum(item.token.confidence for item in matched) / len(matched))
        if used_confusion_map:
            _add_reason(reasons, "ocr_digit_confusion_normalized")

    if summary_agrees is None:
        arithmetic_score = ARITHMETIC_UNAVAILABLE_SCORE
        _add_reason(reasons, "arithmetic_check_unavailable")
    elif summary_agrees:
        arithmetic_score = 1.0
    else:
        arithmetic_score = 0.0
        _add_reason(reasons, "arithmetic_mismatch")

    score = _compute_score(
        ocr_score=ocr_conf,
        format_score=format_score,
        arithmetic_score=arithmetic_score,
        has_token_match=bool(matched),
        reasons=reasons,
        has_any_tokens=bool(indexed_tokens),
    )
    return FieldConfidence(
        field_name=field_name,
        score=score,
        signals=FieldConfidenceSignals(
            present=True,
            ocr_token_confidence=ocr_conf,
            matched_token_count=len(matched),
            matched_token_texts=_unique_texts(matched),
            format_match=format_ok,
            format_score=format_score,
            arithmetic_agrees=summary_agrees,
            arithmetic_score=arithmetic_score,
            validation_warning=_find_field_warning(
                field_name,
                warnings,
                is_arithmetic_field=True,
            ),
            reasons=reasons,
        ),
    )


def _is_valid_item_format(item: LineItem) -> bool:
    """Validate basic item name, quantity, and price formatting."""
    name = item.name.strip()
    if len(name) < 2 or sum(ch.isalpha() for ch in name) < 2:
        return False
    if _has_suspicious_ocr_punctuation(name):
        return False
    if _ITEM_HEADER_NOISE_RE.search(name):
        return False
    if item.quantity is not None and (
        not math.isfinite(item.quantity) or item.quantity <= 0 or item.quantity > 999
    ):
        return False
    if item.price is not None and not _is_valid_amount_format(item.price):
        return False
    return True


def _score_items(
    document: ExtractedDocument,
    indexed_tokens: list[_IndexedToken],
    median_height: float,
    warnings: Sequence[str],
) -> FieldConfidence:
    items = document.items
    if not items:
        return _missing_field_confidence("items", warnings)

    reasons: list[str] = []
    valid_count = sum(1 for item in items if _is_valid_item_format(item))
    format_score = _round_score(valid_count / len(items))
    format_ok = valid_count == len(items)
    if not format_ok:
        _add_reason(reasons, "format_mismatch")
        if any(_has_suspicious_ocr_punctuation(item.name) for item in items):
            _add_reason(reasons, "ocr_punctuation_artifact")
        if any(_ITEM_HEADER_NOISE_RE.search(item.name) for item in items):
            _add_reason(reasons, "table_header_noise")

    all_matched: list[_IndexedToken] = []
    per_item_confs: list[float] = []
    any_partial = False

    for item in items:
        name_tokens, name_cov = _match_text_tokens(item.name, indexed_tokens)
        name_conf = (
            (sum(tok.token.confidence for tok in name_tokens) / len(name_tokens)) * name_cov
            if name_tokens
            else None
        )
        all_matched.extend(name_tokens)

        if item.price is not None:
            price_tokens, used_map = _match_amount_tokens(
                item.price,
                indexed_tokens,
                median_height,
                field_name=None,
            )
            price_conf = (
                sum(tok.token.confidence for tok in price_tokens) / len(price_tokens)
                if price_tokens
                else None
            )
            all_matched.extend(price_tokens)
            if used_map:
                _add_reason(reasons, "ocr_digit_confusion_normalized")

            if name_conf is not None and price_conf is not None:
                per_item_confs.append(0.5 * name_conf + 0.5 * price_conf)
                if name_cov < 1.0:
                    any_partial = True
            elif name_conf is not None:
                per_item_confs.append(0.5 * name_conf)
                any_partial = True
            elif price_conf is not None:
                per_item_confs.append(0.5 * price_conf)
                any_partial = True
            else:
                per_item_confs.append(0.0)
                any_partial = True
        else:
            if name_conf is not None:
                per_item_confs.append(name_conf)
                if name_cov < 1.0:
                    any_partial = True
            else:
                per_item_confs.append(0.0)
                any_partial = True

    unique_matched = _unique_tokens(all_matched)
    ocr_conf: Optional[float] = None
    if unique_matched:
        ocr_conf = _round_score(sum(per_item_confs) / len(per_item_confs))
        if any_partial:
            _add_reason(reasons, "partial_token_match")

    items_agrees, arith_reason = _check_items_arithmetic(document)
    if arith_reason is not None:
        _add_reason(reasons, arith_reason)
    if items_agrees is None:
        arithmetic_score = ARITHMETIC_UNAVAILABLE_SCORE
    elif items_agrees:
        arithmetic_score = 1.0
    else:
        arithmetic_score = 0.0

    score = _compute_score(
        ocr_score=ocr_conf,
        format_score=format_score,
        arithmetic_score=arithmetic_score,
        has_token_match=bool(unique_matched),
        reasons=reasons,
        has_any_tokens=bool(indexed_tokens),
    )
    return FieldConfidence(
        field_name="items",
        score=score,
        signals=FieldConfidenceSignals(
            present=True,
            ocr_token_confidence=ocr_conf,
            matched_token_count=len(unique_matched),
            matched_token_texts=_unique_texts(unique_matched),
            format_match=format_ok,
            format_score=format_score,
            arithmetic_agrees=items_agrees,
            arithmetic_score=arithmetic_score,
            validation_warning=_find_field_warning("items", warnings),
            reasons=reasons,
        ),
    )


def score_document_confidence(
    document: ExtractedDocument,
    ocr_results: Optional[OCRResult | Sequence[OCRResult]] = None,
    warnings: Optional[Sequence[str]] = None,
) -> DocumentConfidence:
    """Compute ground-truth-free confidence scores for all 7 top-level fields.

    Uses the exact same formula and weights for both Baseline and Improved modes.
    Never modifies ``document`` or uses ground truth.

    Args:
        document: Validated ExtractedDocument from extraction/validation.
        ocr_results: Single OCRResult or per-page sequence from OCR.
        warnings: Optional validation warnings list for traceability.

    Returns:
        DocumentConfidence with per-field scores, signals, and mean score.
    """
    warn_list = list(warnings) if warnings else []
    indexed_tokens, median_height = _index_tokens(ocr_results)
    summary_agrees = _check_summary_arithmetic(document)

    fields: dict[str, FieldConfidence] = {
        "merchant": _score_merchant(document.merchant, indexed_tokens, warn_list),
        "invoice_number": _score_invoice_number(
            document.invoice_number,
            indexed_tokens,
            median_height,
            warn_list,
        ),
        "date": _score_date(document.date, indexed_tokens, median_height, warn_list),
        "items": _score_items(document, indexed_tokens, median_height, warn_list),
        "subtotal": _score_amount_field(
            "subtotal",
            document.subtotal,
            indexed_tokens,
            median_height,
            summary_agrees,
            warn_list,
        ),
        "tax": _score_amount_field(
            "tax",
            document.tax,
            indexed_tokens,
            median_height,
            summary_agrees,
            warn_list,
        ),
        "total": _score_amount_field(
            "total",
            document.total,
            indexed_tokens,
            median_height,
            summary_agrees,
            warn_list,
        ),
    }

    mean_score = _round_score(
        sum(fields[name].score for name in TOP_LEVEL_FIELDS) / len(TOP_LEVEL_FIELDS)
    )
    logger.debug("Scored document confidence: mean=%.4f arithmetic=%s", mean_score, summary_agrees)
    return DocumentConfidence(
        fields=fields,
        mean_score=mean_score,
        arithmetic_agrees=summary_agrees,
    )

# ---------------------------------------------------------------------------
# Member 2 Heuristic Scoring & Image-Quality Normalization Helpers
# ---------------------------------------------------------------------------
# Preserved alongside Member 3's pipeline-facing DocumentConfidence /
# FieldConfidence / score_document_confidence API above. The standalone
# dataclass is named HeuristicFieldConfidence to avoid shadowing Member 3's
# Pydantic FieldConfidence model used by pipeline, evaluation, and frontend.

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

_HEURISTIC_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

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
class HeuristicFieldConfidence:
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
        if _HEURISTIC_ISO_DATE_RE.match(text):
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
) -> HeuristicFieldConfidence:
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
        return HeuristicFieldConfidence(
            field_name=field_name,
            score=None,
            is_missing=is_missing,
            signals=signals,
            available_signal_count=0,
        )

    final_score = round(sum(available) / len(available), 4)
    return HeuristicFieldConfidence(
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
) -> dict[str, HeuristicFieldConfidence]:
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

    results: dict[str, HeuristicFieldConfidence] = {}
    for field_name in SEVEN_FIELDS:
        results[field_name] = score_field(
            field_name=field_name,
            value=data.get(field_name),
            ocr_tokens=tokens,
            multi_pass_agreement=agreement_map.get(field_name),
            input_quality=input_quality,
        )
    return results
