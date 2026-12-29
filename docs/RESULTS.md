# VeriDoc Evaluation Results

> **Source Reports:** `data/outputs/comparison_report.json`, `data/outputs/evaluation_baseline.json`, `data/outputs/evaluation_improved.json`, `data/outputs/field_summary.csv`, `data/outputs/reliability_report.json`, `data/outputs/per_document_diagnostics.json` (gitignored; not committed).
> **Generated At (UTC):** `2026-12-29T16:16:35.429447+00:00`
> **Dataset:** 30 documents (10 `clean`, 10 `noisy`, 10 `difficult`; includes the 6 M3-11 deliberate-failure samples).  
> **Scoring Rules:** SPEC.md Section 9 (`items_comparison_rule`: `sorted_by_normalized_name`; numeric tolerance `0.01`; trimmed, collapsed-space, case-insensitive string matching).

---

## 1. Baseline vs. Improved Summary

| Metric | Baseline | Improved | Delta (`improved - baseline`) |
| --- | ---: | ---: | ---: |
| Total documents | 30 | 30 | 0 |
| Exact-match count | 6 / 30 | 6 / 30 | 0 |
| Exact-match accuracy | 0.200000 | 0.200000 | 0.000000 |
| Total field matches (of 210) | 151 / 210 | 150 / 210 | -1 |
| Total missing fields | 18 | 24 | +6 |
| Missing-field rate | 0.094737 | 0.126316 | +0.031579 |

---

## 2. Per-Field Accuracy

| Field | Baseline Correct | Baseline Missing | Baseline Accuracy | Improved Correct | Improved Missing | Improved Accuracy | Accuracy Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `merchant` | 24 / 30 | 0 | 0.800000 | 19 / 30 | 0 | 0.633333 | -0.166667 |
| `invoice_number` | 28 / 30 | 1 | 0.933333 | 26 / 30 | 3 | 0.866667 | -0.066666 |
| `date` | 28 / 30 | 2 | 0.933333 | 28 / 30 | 2 | 0.933333 | 0.000000 |
| `items` | 10 / 30 | 1 | 0.333333 | 9 / 30 | 2 | 0.300000 | -0.033333 |
| `subtotal` | 20 / 30 | 2 | 0.666667 | 22 / 30 | 6 | 0.733333 | +0.066666 |
| `tax` | 20 / 30 | 6 | 0.666667 | 24 / 30 | 4 | 0.800000 | +0.133333 |
| `total` | 21 / 30 | 6 | 0.700000 | 22 / 30 | 7 | 0.733333 | +0.033333 |
| `exact_match` | 6 / 30 | — | 0.200000 | 6 / 30 | — | 0.200000 | 0.000000 |

---

## 3. Per-Category Breakdown

### 3.1 Overall by Category (n = 10 per category)

| Category | Exact Match (Base → Imp) | Field Matches (Base → Imp) | Field Accuracy (Base → Imp) | Missing Fields (Base → Imp) | Validation Failures (Base → Imp) | High-Conf. Errors (Base → Imp) | Conflict Docs |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `clean` | 4/10 → 4/10 | 61/70 → 62/70 | 0.871429 → 0.885714 | 3 → 3 | 5 → 6 | 3 → 0 | 5 |
| `noisy` | 1/10 → 2/10 | 52/70 → 48/70 | 0.742857 → 0.685714 | 6 → 8 | 6 → 2 | 6 → 7 | 9 |
| `difficult` | 1/10 → 0/10 | 38/70 → 40/70 | 0.542857 → 0.571429 | 9 → 13 | 5 → 3 | 15 → 12 | 10 |

### 3.2 Per-Field Correct Counts by Category (Base → Imp, out of 10)

| Field | `clean` | `noisy` | `difficult` |
| --- | :---: | :---: | :---: |
| `merchant` | 7 → 8 | 10 → 5 | 7 → 6 |
| `invoice_number` | 10 → 10 | 9 → 9 | 9 → 7 |
| `date` | 9 → 10 | 9 → 10 | 10 → 8 |
| `items` | 7 → 6 | 1 → 2 | 2 → 1 |
| `subtotal` | 9 → 8 | 7 → 7 | 4 → 7 |
| `tax` | 9 → 10 | 8 → 8 | 3 → 6 |
| `total` | 10 → 10 | 8 → 7 | 3 → 5 |

---

## 4. Reliability Counts

Source: `data/outputs/reliability_report.json` (`high_confidence_threshold`: `0.80`).

| Metric | Baseline | Improved | Notes |
| --- | ---: | ---: | --- |
| `validation_failure_count` | 16 / 30 | 11 / 30 | Documents with ≥ 1 validation warning or failed arithmetic check |
| `high_confidence_error_count` (≥ 0.80) | 24 | 19 | Wrong fields with confidence score ≥ 0.80 (down from 25 / 25 after `INT-03` artifact checks) |
| `conflict_detection_count` (shared) | 71 across 24 / 30 docs | *(same metric)* | Computed once across Baseline vs. Improved pairs |

### High-Confidence Errors by Field (≥ 0.80)

| Field | Baseline Count (Score Range) | Improved Count (Score Range) |
| --- | --- | --- |
| `merchant` | 5 (`0.9734–0.9999`) | 5 (`0.9759–0.9951`) |
| `invoice_number` | 1 (`0.9674`) | 1 (`0.9926`) |
| `date` | 0 | 0 |
| `items` | 6 (`0.8174–0.9959`) | 10 (`0.8226–0.9982`) |
| `subtotal` | 7 | 2 |
| `tax` | 3 | 1 |
| `total` | 2 | 0 |

Summary fields (`subtotal`, `tax`, `total`) together account for 12 baseline HCEs (`0.8406–0.875`) and 3 improved HCEs (`0.8732–0.875`). Per `reliability_report.json`, `W_ARITHMETIC = 0.25` lowers money-field scores on arithmetic mismatch (e.g., OCR=1.0 and format=1.0 drops from `1.00` to `0.75`, below `0.80`).

---

## 5. Limitations

1. **Preprocessing regressions:** 27 fields matched in Baseline but failed (wrong or missing) in Improved (4 `clean`, 14 `noisy`, 9 `difficult`) versus 26 fields that improved (5 `clean`, 10 `noisy`, 11 `difficult`), a net change of `-1` field match (`151 → 150 / 210`). `missing_field_rate` increased from `0.094737` to `0.126316`, and `noisy` field matches dropped from `52/70` to `48/70` (with `merchant` falling `10/10 → 5/10`).
2. **Overconfident `merchant` and `items` errors:** After `INT-03` OCR punctuation/header-noise checks, wrong `merchant` HCEs dropped from `6 → 5` (baseline) and `11 → 5` (improved) with zero false positives, though the remaining non-punctuation wrong `merchant` values still score ≥ `0.9734` because `merchant` has no arithmetic check (`no_arithmetic_check` is recorded in `signals.reasons`). `items` still has 6 baseline and 10 improved errors at ≥ `0.80` (up to `0.9959` and `0.9982`).
3. **Footer notes in synthetic samples:** Many dataset samples in `scripts/generate_dataset.py` include explanatory footer notes—including equations and metadata such as `"Loyalty rounding applied (-$0.98)."` (`clean_06_brew_corner.png`), `"Deliberate wrong printed total sample (45.00 + 3.60 != 58.60)."` (`clean_09_wrong_total.png`), `"Deliberate item-to-subtotal mismatch (items sum 1200.00 != 1100.00)."` (`clean_10_item_subtotal_mismatch.png`), and `"Missing invoice number and wrong printed total (40+8 != 52)."` (`difficult_10_wrong_total_missing_inv.jpg`)—plus notes explaining missing fields or tax exemptions. These notes can affect extraction or token matching and are not present on typical real receipts. Aggregate metrics also combine the 6 deliberate-failure samples (`_09`/`_10`) with the 24 standard samples.
4. **Raw OCR text not archived in `data/outputs/`:** `per_document_diagnostics.json` (added in `INT-03`) now exports per-document extracted values, ground truth, `field_matches`, `missing_fields`, `warnings`, `preprocessing_applied`, `ocr_mean_confidence`, `conflict_fields`, `confidence_scores`, and `confidence_reasons`. Raw OCR text/tokens are still not exported in `data/outputs/`, so token-level root-cause checks require re-running the pipeline.
