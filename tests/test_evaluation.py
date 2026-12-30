"""Unit tests for evaluation metrics and exporters (Member 3 / M3-04, M3-07)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from veridoc.confidence import (
    DocumentConfidence,
    FieldConfidence,
    FieldConfidenceSignals,
)
from veridoc.conflict_detection import ConflictReport
from veridoc.evaluation import (
    EVALUATED_FIELDS,
    HIGH_CONFIDENCE_ERROR_THRESHOLD,
    ITEMS_COMPARISON_RULE,
    ReliabilityReport,
    build_field_summary_dataframe,
    compare_modes,
    discover_raw_samples,
    evaluate_mode,
    evaluate_mode_reliability,
    evaluate_reliability,
    export_all_reports,
    export_comparison_report,
    export_evaluation_report,
    export_reliability_report,
    load_ground_truth,
    main as evaluation_main,
    run_batch_evaluation,
    summarize_conflicts,
)
from veridoc.pipeline import PipelineComparisonResult
from veridoc.schemas import (
    ComparisonReport,
    EvaluationReport,
    ExecutionMode,
    ExtractedDocument,
    InputType,
    LineItem,
    PipelineResult,
)


def _make_doc(**overrides: object) -> ExtractedDocument:
    """Create a baseline valid ExtractedDocument with selective overrides."""
    base: dict[str, object] = {
        "merchant": "FreshMart Grocery",
        "invoice_number": "INV-2026-0042",
        "date": "2026-12-10",
        "items": [
            LineItem(name="Whole Milk 1L", quantity=2.0, price=120.0),
            LineItem(name="Sourdough Bread", quantity=1.0, price=85.0),
        ],
        "subtotal": 205.0,
        "tax": 10.25,
        "total": 215.25,
    }
    base.update(overrides)
    return ExtractedDocument(**base)


def test_perfect_match_scores_100_percent() -> None:
    gt = {"doc_1": _make_doc()}
    pred = {"doc_1": _make_doc()}

    report = evaluate_mode(pred, gt, ExecutionMode.IMPROVED)

    assert report.mode == ExecutionMode.IMPROVED
    assert report.total_documents == 1
    assert report.exact_match_count == 1
    assert report.exact_match_accuracy == 1.0
    assert report.missing_field_rate == 0.0
    for field in EVALUATED_FIELDS:
        metric = report.field_metrics[field]
        assert metric.correct == 1
        assert metric.total == 1
        assert metric.missing == 0
        assert metric.accuracy == 1.0
    assert report.per_document[0]["exact_match"] is True
    assert report.per_document[0]["items_comparison_rule"] == ITEMS_COMPARISON_RULE


def test_string_normalization_ignores_case_and_extra_whitespace() -> None:
    gt = {"doc_1": _make_doc(merchant="FreshMart Grocery", invoice_number="INV-001")}
    pred = {
        "doc_1": _make_doc(
            merchant="  freshmart   GROCERY  ",
            invoice_number=" inv-001 ",
            items=[
                LineItem(name="  whole   milk 1l ", quantity=2.0, price=120.0),
                LineItem(name="SOURDOUGH   bread", quantity=1.0, price=85.0),
            ],
        )
    }

    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)
    assert report.exact_match_accuracy == 1.0


def test_numeric_tolerance_boundary() -> None:
    gt = {"doc_1": _make_doc(subtotal=205.00, tax=10.25, total=215.25)}
    pred_pass = {"doc_1": _make_doc(subtotal=205.009, tax=10.26, total=215.241)}
    pred_fail = {"doc_1": _make_doc(subtotal=205.02, tax=10.25, total=215.25)}

    report_pass = evaluate_mode(pred_pass, gt, ExecutionMode.BASELINE)
    assert report_pass.exact_match_accuracy == 1.0

    report_fail = evaluate_mode(pred_fail, gt, ExecutionMode.BASELINE)
    assert report_fail.exact_match_accuracy == 0.0
    assert report_fail.field_metrics["subtotal"].correct == 0
    assert report_fail.field_metrics["tax"].correct == 1
    assert report_fail.field_metrics["total"].correct == 1


def test_numeric_tolerance_exact_cent_ieee754_boundary() -> None:
    # abs(100.01 - 100.00) is 0.010000000000005116 in IEEE-754 binary float.
    gt = {"doc_1": _make_doc(subtotal=100.00, tax=100.00, total=100.00)}
    pred = {"doc_1": _make_doc(subtotal=100.01, tax=100.011, total=99.99)}

    report = evaluate_mode(pred, gt, ExecutionMode.IMPROVED)

    assert report.field_metrics["subtotal"].correct == 1
    assert report.field_metrics["total"].correct == 1
    assert report.field_metrics["tax"].correct == 0
    assert report.exact_match_accuracy == 0.0


def test_items_sorted_order_and_duplicate_names() -> None:
    gt = {
        "doc_1": _make_doc(
            items=[
                LineItem(name="Apple", quantity=1.0, price=10.0),
                LineItem(name="Banana", quantity=2.0, price=20.0),
                LineItem(name="Apple", quantity=3.0, price=30.0),
            ]
        )
    }
    pred = {
        "doc_1": _make_doc(
            items=[
                LineItem(name="banana", quantity=2.0, price=20.0),
                LineItem(name="APPLE", quantity=3.0, price=30.0),
                LineItem(name="  apple ", quantity=1.0, price=10.0),
            ]
        )
    }
    report = evaluate_mode(pred, gt, ExecutionMode.IMPROVED)
    assert report.field_metrics["items"].accuracy == 1.0
    assert report.exact_match_accuracy == 1.0


def test_items_mismatch_when_quantity_or_price_differs() -> None:
    gt = {"doc_1": _make_doc()}
    pred = {
        "doc_1": _make_doc(
            items=[
                LineItem(name="Whole Milk 1L", quantity=3.0, price=120.0),
                LineItem(name="Sourdough Bread", quantity=1.0, price=85.0),
            ]
        )
    }
    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)
    assert report.field_metrics["items"].correct == 0
    assert report.field_metrics["items"].missing == 0
    assert report.exact_match_accuracy == 0.0


def test_missing_field_rate_uses_non_null_gt_denominator() -> None:
    # doc_1: only 3 non-null GT fields (merchant, date, total); items is [] (excluded),
    # invoice_number, subtotal, tax are None (excluded).
    # Pred misses date and total -> 2 missed out of 3 non-null GT fields.
    # Pred hallucinates invoice_number (non-null when GT is None) -> mismatch, NOT missing.
    #
    # doc_2: 4 non-null GT fields (merchant, items, subtotal, total).
    # Pred misses items ([]) -> 1 missed out of 4 non-null GT fields.
    # Combined: 3 missed / 7 non-null GT fields.
    gt = {
        "doc_1": ExtractedDocument(
            merchant="Alpha Cafe",
            invoice_number=None,
            date="2026-12-01",
            items=[],
            subtotal=None,
            tax=None,
            total=15.0,
        ),
        "doc_2": ExtractedDocument(
            merchant="Beta Store",
            invoice_number=None,
            date=None,
            items=[LineItem(name="Pen", quantity=1.0, price=5.0)],
            subtotal=5.0,
            tax=None,
            total=5.0,
        ),
    }
    pred = {
        "doc_1": ExtractedDocument(
            merchant="Alpha Cafe",
            invoice_number="HALLUCINATED-1",
            date=None,
            items=[],
            subtotal=None,
            tax=None,
            total=None,
        ),
        "doc_2": ExtractedDocument(
            merchant="Beta Store",
            invoice_number=None,
            date=None,
            items=[],
            subtotal=5.0,
            tax=None,
            total=5.0,
        ),
    }

    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)

    assert report.missing_field_rate == round(3 / 7, 6)
    assert report.field_metrics["date"].missing == 1
    assert report.field_metrics["total"].missing == 1
    assert report.field_metrics["items"].missing == 1
    assert report.field_metrics["invoice_number"].missing == 0
    assert report.field_metrics["invoice_number"].correct == 1  # doc_2 None==None only
    assert report.field_metrics["tax"].correct == 2  # both None==None
    assert report.per_document[0]["missing_fields"] == ["date", "total"]
    assert report.per_document[1]["missing_fields"] == ["items"]


def test_missing_field_rate_returns_zero_when_all_gt_null_or_empty() -> None:
    gt = {"doc_1": ExtractedDocument()}
    pred = {"doc_1": ExtractedDocument()}

    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)

    assert report.exact_match_accuracy == 1.0
    assert report.missing_field_rate == 0.0


def test_empty_ground_truth_returns_zeroed_report() -> None:
    report = evaluate_mode({}, {}, ExecutionMode.BASELINE)

    assert report.total_documents == 0
    assert report.exact_match_count == 0
    assert report.exact_match_accuracy == 0.0
    assert report.missing_field_rate == 0.0
    assert set(report.field_metrics.keys()) == set(EVALUATED_FIELDS)
    assert all(m.total == 0 and m.accuracy == 0.0 for m in report.field_metrics.values())


def test_evaluate_mode_rejects_mismatched_document_ids() -> None:
    gt = {"doc_1": _make_doc(), "doc_2": _make_doc()}
    pred = {"doc_1": _make_doc(), "doc_3": _make_doc()}

    with pytest.raises(ValueError, match="must match exactly"):
        evaluate_mode(pred, gt, ExecutionMode.BASELINE)

    # Missing-only prediction ID
    with pytest.raises(ValueError, match="missing prediction"):
        evaluate_mode({"doc_1": _make_doc()}, gt, ExecutionMode.BASELINE)

    # Extra-only prediction ID
    with pytest.raises(ValueError, match="unexpected prediction"):
        evaluate_mode(
            {"doc_1": _make_doc(), "doc_2": _make_doc(), "doc_3": _make_doc()},
            gt,
            ExecutionMode.BASELINE,
        )


def test_items_length_mismatch_not_counted_as_missing() -> None:
    gt = {"doc_1": _make_doc()}  # 2 items
    pred = {
        "doc_1": _make_doc(
            items=[LineItem(name="Whole Milk 1L", quantity=2.0, price=120.0)]
        )
    }

    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)

    assert report.field_metrics["items"].correct == 0
    assert report.field_metrics["items"].missing == 0
    assert report.exact_match_accuracy == 0.0


def test_optional_item_and_scalar_null_vs_non_null_handling() -> None:
    gt_match = {
        "doc_1": _make_doc(
            items=[LineItem(name="Service Fee", quantity=None, price=None)],
            tax=None,
        )
    }
    pred_match = {
        "doc_1": _make_doc(
            items=[LineItem(name="service fee", quantity=None, price=None)],
            tax=None,
        )
    }
    assert evaluate_mode(pred_match, gt_match, ExecutionMode.IMPROVED).exact_match_accuracy == 1.0

    pred_mismatch = {
        "doc_1": _make_doc(
            items=[LineItem(name="Service Fee", quantity=1.0, price=None)],
            tax=5.0,
        )
    }
    report = evaluate_mode(pred_mismatch, gt_match, ExecutionMode.BASELINE)
    assert report.field_metrics["items"].correct == 0
    assert report.field_metrics["items"].missing == 0
    assert report.field_metrics["tax"].correct == 0
    assert report.field_metrics["tax"].missing == 0


def test_compare_modes_computes_exact_deltas() -> None:
    gt = {
        "d1": _make_doc(total=100.0, tax=5.0),
        "d2": _make_doc(total=200.0, tax=10.0),
    }
    pred_base = {
        "d1": _make_doc(total=100.0, tax=None),  # tax missed
        "d2": _make_doc(total=250.0, tax=10.0),  # total wrong
    }
    pred_imp = {
        "d1": _make_doc(total=100.0, tax=5.0),   # exact match
        "d2": _make_doc(total=200.0, tax=99.0),  # tax regressed
    }

    base_report = evaluate_mode(pred_base, gt, ExecutionMode.BASELINE)
    imp_report = evaluate_mode(pred_imp, gt, ExecutionMode.IMPROVED)
    comparison = compare_modes(base_report, imp_report)

    assert base_report.exact_match_accuracy == 0.0
    assert imp_report.exact_match_accuracy == 0.5
    assert comparison.exact_match_delta == 0.5
    assert comparison.field_accuracy_deltas["total"] == 0.5
    assert comparison.field_accuracy_deltas["tax"] == 0.0
    assert comparison.field_accuracy_deltas["merchant"] == 0.0
    # generated_at must parse as ISO-8601 timestamp
    datetime.fromisoformat(comparison.generated_at)


def test_compare_modes_validation_errors() -> None:
    base = evaluate_mode({"d1": _make_doc()}, {"d1": _make_doc()}, ExecutionMode.BASELINE)
    imp = evaluate_mode({"d1": _make_doc()}, {"d1": _make_doc()}, ExecutionMode.IMPROVED)
    imp_two = evaluate_mode(
        {"d1": _make_doc(), "d2": _make_doc()},
        {"d1": _make_doc(), "d2": _make_doc()},
        ExecutionMode.IMPROVED,
    )

    with pytest.raises(ValueError, match="mode='baseline'"):
        compare_modes(imp, imp)
    with pytest.raises(ValueError, match="mode='improved'"):
        compare_modes(base, base)
    with pytest.raises(ValueError, match="identical document counts"):
        compare_modes(base, imp_two)


def test_export_reports_json_and_csv_roundtrip(tmp_path: Path) -> None:
    gt = {"d1": _make_doc()}
    base = evaluate_mode({"d1": _make_doc(tax=None)}, gt, ExecutionMode.BASELINE)
    imp = evaluate_mode({"d1": _make_doc()}, gt, ExecutionMode.IMPROVED)
    comparison = compare_modes(base, imp)

    eval_path = export_evaluation_report(base, tmp_path)
    assert eval_path == tmp_path / "evaluation_baseline.json"
    loaded_eval = EvaluationReport.model_validate_json(eval_path.read_text(encoding="utf-8"))
    assert loaded_eval.mode == ExecutionMode.BASELINE
    assert loaded_eval.field_metrics["tax"].missing == 1

    json_path, csv_path = export_comparison_report(comparison, tmp_path)
    assert json_path == tmp_path / "comparison_report.json"
    assert csv_path == tmp_path / "field_summary.csv"

    loaded_comp = ComparisonReport.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert loaded_comp.exact_match_delta == 1.0

    df = pd.read_csv(csv_path)
    assert list(df["field_name"]) == [*EVALUATED_FIELDS, "exact_match"]
    tax_row = df.loc[df["field_name"] == "tax"].iloc[0]
    assert tax_row["baseline_missing"] == 1
    assert tax_row["improved_accuracy"] == 1.0
    assert tax_row["accuracy_delta"] == 1.0

    exact_row = df.loc[df["field_name"] == "exact_match"].iloc[0]
    assert exact_row["accuracy_delta"] == 1.0
    assert pd.isna(exact_row["baseline_missing"])

    assert len(build_field_summary_dataframe(comparison)) == len(EVALUATED_FIELDS) + 1

    all_paths = export_all_reports(comparison, tmp_path / "all")
    assert set(all_paths.keys()) == {
        "evaluation_baseline",
        "evaluation_improved",
        "comparison_report",
        "field_summary",
    }
    assert all(path.exists() for path in all_paths.values())


class _FakeBatchPipeline:
    """Mock pipeline for batch CLI tests."""

    def __init__(
        self,
        baseline_map: dict[str, ExtractedDocument] | None = None,
        improved_map: dict[str, ExtractedDocument] | None = None,
        exc: Exception | None = None,
    ) -> None:
        self.baseline_map = baseline_map or {}
        self.improved_map = improved_map or {}
        self.exc = exc
        self.calls: list[tuple[int, str, ExecutionMode]] = []

    def run(
        self,
        file_path: Path,
        mode: ExecutionMode = ExecutionMode.BASELINE,
    ) -> PipelineResult:
        self.calls.append((id(self), file_path.stem, mode))
        if self.exc is not None:
            raise self.exc
        source_map = self.baseline_map if mode == ExecutionMode.BASELINE else self.improved_map
        doc = source_map[file_path.stem]
        return PipelineResult(
            document_id=file_path.stem,
            source_filename=file_path.name,
            mode=mode,
            input_type=InputType.PDF if file_path.suffix.lower() == ".pdf" else InputType.IMAGE,
            page_count=1,
            ocr_mean_confidence=0.9,
            extracted=doc,
            missing_fields=[],
            warnings=[],
            processing_time_ms=5.0,
            preprocessing_applied=["grayscale"] if mode == ExecutionMode.IMPROVED else [],
        )


def _setup_batch_dirs(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, ExtractedDocument]]:
    raw_dir = tmp_path / "raw"
    gt_dir = tmp_path / "ground_truth"
    out_dir = tmp_path / "outputs"
    (raw_dir / "clean").mkdir(parents=True)
    (raw_dir / "noisy").mkdir(parents=True)
    gt_dir.mkdir(parents=True)

    (raw_dir / "clean" / "doc_a.png").write_bytes(b"fake-a")
    (raw_dir / "noisy" / "doc_b.jpg").write_bytes(b"fake-b")
    (raw_dir / "clean" / ".gitkeep").write_text("", encoding="utf-8")

    gt_docs = {
        "doc_a": _make_doc(merchant="Store A", total=100.0),
        "doc_b": _make_doc(merchant="Store B", total=200.0),
    }
    for doc_id, doc in gt_docs.items():
        (gt_dir / f"{doc_id}.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    return raw_dir, gt_dir, out_dir, gt_docs


def test_run_batch_evaluation_happy_path_exports_all_reports(tmp_path: Path) -> None:
    raw_dir, gt_dir, out_dir, gt_docs = _setup_batch_dirs(tmp_path)
    base_map = {
        "doc_a": _make_doc(merchant="Store A", total=None),
        "doc_b": _make_doc(merchant="Store B", total=200.0),
    }
    fake_pipeline = _FakeBatchPipeline(baseline_map=base_map, improved_map=gt_docs)

    comparison = run_batch_evaluation(
        raw_dir=raw_dir,
        ground_truth_dir=gt_dir,
        output_dir=out_dir,
        pipeline=fake_pipeline,
    )

    assert comparison.baseline.total_documents == 2
    assert comparison.baseline.exact_match_accuracy == 0.5
    assert comparison.improved.exact_match_accuracy == 1.0
    assert comparison.exact_match_delta == 0.5
    assert len(fake_pipeline.calls) == 4
    assert len({call[0] for call in fake_pipeline.calls}) == 1
    assert (out_dir / "evaluation_baseline.json").exists()
    assert (out_dir / "evaluation_improved.json").exists()
    assert (out_dir / "comparison_report.json").exists()
    assert (out_dir / "field_summary.csv").exists()

    reloaded = ComparisonReport.model_validate_json(
        (out_dir / "comparison_report.json").read_text(encoding="utf-8")
    )
    assert reloaded.exact_match_delta == 0.5
    df = pd.read_csv(out_dir / "field_summary.csv")
    assert list(df["field_name"]) == [*EVALUATED_FIELDS, "exact_match"]


def test_cli_missing_ground_truth_exits_nonzero_and_writes_no_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir, gt_dir, out_dir, _ = _setup_batch_dirs(tmp_path)
    (gt_dir / "doc_b.json").unlink()

    fake_pipeline = _FakeBatchPipeline()
    monkeypatch.setattr("veridoc.pipeline.VeriDocPipeline", lambda: fake_pipeline)

    exit_code = evaluation_main(
        ["--raw-dir", str(raw_dir), "--ground-truth-dir", str(gt_dir), "--output-dir", str(out_dir)]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "doc_b.json" in captured.err
    assert fake_pipeline.calls == []
    assert not out_dir.exists()


def test_cli_not_implemented_and_unexpected_errors_write_no_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir, gt_dir, out_dir, _ = _setup_batch_dirs(tmp_path)

    not_ready = _FakeBatchPipeline(exc=NotImplementedError("M1-01: load_document not ready."))
    monkeypatch.setattr("veridoc.pipeline.VeriDocPipeline", lambda: not_ready)
    code_1 = evaluation_main(
        ["--raw-dir", str(raw_dir), "--ground-truth-dir", str(gt_dir), "--output-dir", str(out_dir)]
    )
    err_1 = capsys.readouterr().err
    assert code_1 == 1
    assert "not ready" in err_1.lower()
    assert not out_dir.exists()

    boom = _FakeBatchPipeline(exc=RuntimeError("secret boom at C:\\internal\\file.png"))
    monkeypatch.setattr("veridoc.pipeline.VeriDocPipeline", lambda: boom)
    code_2 = evaluation_main(
        ["--raw-dir", str(raw_dir), "--ground-truth-dir", str(gt_dir), "--output-dir", str(out_dir)]
    )
    err_2 = capsys.readouterr().err
    assert code_2 == 1
    assert "unexpected failure" in err_2.lower()
    assert "C:\\internal" not in err_2
    assert "Traceback" not in err_2
    assert not out_dir.exists()


def test_discover_and_ground_truth_edge_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Raw dataset directory"):
        discover_raw_samples(tmp_path / "does_not_exist")

    empty_raw = tmp_path / "empty_raw"
    empty_raw.mkdir()
    with pytest.raises(ValueError, match="No supported"):
        discover_raw_samples(empty_raw)

    dup_raw = tmp_path / "dup_raw"
    (dup_raw / "clean").mkdir(parents=True)
    (dup_raw / "noisy").mkdir(parents=True)
    (dup_raw / "clean" / "same.png").write_bytes(b"1")
    (dup_raw / "noisy" / "same.png").write_bytes(b"2")
    with pytest.raises(ValueError, match="Duplicate document stems"):
        discover_raw_samples(dup_raw)

    raw_dir, gt_dir, _, _ = _setup_batch_dirs(tmp_path / "bad_gt")
    (gt_dir / "doc_a.json").write_text('{"total": -5}', encoding="utf-8")
    samples = discover_raw_samples(raw_dir)
    with pytest.raises(ValueError, match="Invalid ground-truth JSON"):
        load_ground_truth(samples, gt_dir)


def test_cli_happy_path_stdout_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir, gt_dir, out_dir, gt_docs = _setup_batch_dirs(tmp_path)
    fake_pipeline = _FakeBatchPipeline(baseline_map=gt_docs, improved_map=gt_docs)
    monkeypatch.setattr("veridoc.pipeline.VeriDocPipeline", lambda: fake_pipeline)

    exit_code = evaluation_main(
        ["--raw-dir", str(raw_dir), "--ground-truth-dir", str(gt_dir), "--output-dir", str(out_dir)]
    )
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Evaluated 2 document(s)." in out
    assert (out_dir / "comparison_report.json").exists()
    assert (out_dir / "field_summary.csv").exists()


def _make_pipeline_result(
    doc_id: str,
    mode: ExecutionMode,
    extracted: ExtractedDocument,
    warnings: list[str] | None = None,
) -> PipelineResult:
    return PipelineResult(
        document_id=doc_id,
        source_filename=f"{doc_id}.png",
        mode=mode,
        input_type=InputType.IMAGE,
        page_count=1,
        ocr_mean_confidence=0.95,
        extracted=extracted,
        missing_fields=[],
        warnings=list(warnings) if warnings else [],
        processing_time_ms=10.0,
        preprocessing_applied=["grayscale"] if mode == ExecutionMode.IMPROVED else [],
    )


def _make_doc_confidence(
    scores: dict[str, float] | None = None,
    arithmetic_agrees: bool | None = True,
    field_arithmetic: dict[str, bool | None] | None = None,
    format_matches: dict[str, bool | None] | None = None,
) -> DocumentConfidence:
    score_map = scores or {}
    arith_map = field_arithmetic or {}
    fmt_map = format_matches or {}
    fields: dict[str, FieldConfidence] = {}
    for field_name in EVALUATED_FIELDS:
        score = score_map.get(field_name, 0.95)
        fields[field_name] = FieldConfidence(
            field_name=field_name,
            score=score,
            signals=FieldConfidenceSignals(
                present=score > 0.0,
                format_match=fmt_map.get(field_name, True if score > 0.0 else None),
                arithmetic_agrees=arith_map.get(field_name),
            ),
        )
    mean_score = round(sum(f.score for f in fields.values()) / len(fields), 4)
    return DocumentConfidence(
        fields=fields,
        mean_score=mean_score,
        arithmetic_agrees=arithmetic_agrees,
    )


def _make_conflict_report(doc_id: str, conflict_count: int) -> ConflictReport:
    return ConflictReport(
        document_id=doc_id,
        source_filename=f"{doc_id}.png",
        has_conflicts=conflict_count > 0,
        conflict_count=conflict_count,
        fields=[],
    )


def test_evaluate_mode_reliability_validation_and_high_conf_errors() -> None:
    gt = {
        "d1": _make_doc(merchant="Store A", total=215.25),
        "d2": _make_doc(merchant="Store B", total=100.00),
        "d3": _make_doc(merchant="Store C", total=50.00),
    }
    # d1: explicit warning + wrong merchant at exact 0.80 boundary (counts)
    #     + wrong total at 0.75 (below threshold, e.g. lowered by arithmetic mismatch)
    # d2: no warnings, items arithmetic_agrees=False (counts as failed rule)
    #     + wrong invoice_number at 0.7999 (below threshold)
    # d3: no warnings, arithmetic_agrees=None (unavailable, NOT a failure),
    #     format_match=False heuristic only (NOT a failure), correct values at 0.99
    results = {
        "d1": _make_pipeline_result(
            "d1",
            ExecutionMode.BASELINE,
            _make_doc(merchant="Wrong A", total=225.25),
            warnings=["Arithmetic mismatch: 205.00 + 10.25 != 225.25"],
        ),
        "d2": _make_pipeline_result(
            "d2",
            ExecutionMode.BASELINE,
            _make_doc(merchant="Store B", invoice_number="BAD-1", total=100.00),
            warnings=[],
        ),
        "d3": _make_pipeline_result(
            "d3",
            ExecutionMode.BASELINE,
            _make_doc(merchant="Store C", total=50.00),
            warnings=[],
        ),
    }
    confs = {
        "d1": _make_doc_confidence(
            scores={"merchant": 0.80, "total": 0.75},
            arithmetic_agrees=False,
        ),
        "d2": _make_doc_confidence(
            scores={"invoice_number": 0.7999},
            arithmetic_agrees=True,
            field_arithmetic={"items": False},
        ),
        "d3": _make_doc_confidence(
            scores={"merchant": 0.99},
            arithmetic_agrees=None,
            format_matches={"merchant": False},
        ),
    }

    metrics = evaluate_mode_reliability(results, gt, confs, ExecutionMode.BASELINE)

    assert HIGH_CONFIDENCE_ERROR_THRESHOLD == 0.80
    assert metrics.mode == ExecutionMode.BASELINE
    assert metrics.total_documents == 3
    assert metrics.validation_failure_count == 2
    assert metrics.validation_failure_documents == ["d1", "d2"]
    assert metrics.high_confidence_threshold == 0.80
    assert metrics.high_confidence_error_count == 1
    assert [e.model_dump() for e in metrics.high_confidence_errors] == [
        {"document_id": "d1", "field_name": "merchant", "score": 0.80}
    ]


def test_summarize_conflicts_counts_once_not_per_mode() -> None:
    summary = summarize_conflicts(
        {
            "d2": _make_conflict_report("d2", 2),
            "d1": _make_conflict_report("d1", 0),
            "d3": _make_conflict_report("d3", 1),
        }
    )

    assert summary.conflict_detection_count == 3
    assert summary.documents_affected_count == 2
    assert summary.affected_documents == ["d2", "d3"]


def test_evaluate_reliability_and_export_keep_existing_keys_unchanged(
    tmp_path: Path,
) -> None:
    gt = {
        "d1": _make_doc(merchant="Alpha", total=215.25),
        "d2": _make_doc(merchant="Beta", total=100.00),
    }
    base_d1 = _make_doc(merchant="Alpha Wrong", total=225.25)
    imp_d1 = _make_doc(merchant="Alpha", total=215.25)
    base_d2 = _make_doc(merchant="Beta", total=100.00)
    imp_d2 = _make_doc(merchant="Beta.", total=100.00)

    comparisons = {
        "d1": PipelineComparisonResult(
            baseline=_make_pipeline_result(
                "d1",
                ExecutionMode.BASELINE,
                base_d1,
                warnings=["Arithmetic mismatch: 205.00 + 10.25 != 225.25"],
            ),
            improved=_make_pipeline_result("d1", ExecutionMode.IMPROVED, imp_d1),
            conflicts=_make_conflict_report("d1", 2),
            baseline_confidence=_make_doc_confidence(
                scores={"merchant": 0.92, "total": 0.75},
                arithmetic_agrees=False,
            ),
            improved_confidence=_make_doc_confidence(arithmetic_agrees=True),
        ),
        "d2": PipelineComparisonResult(
            baseline=_make_pipeline_result("d2", ExecutionMode.BASELINE, base_d2),
            improved=_make_pipeline_result("d2", ExecutionMode.IMPROVED, imp_d2),
            conflicts=_make_conflict_report("d2", 1),
            baseline_confidence=_make_doc_confidence(arithmetic_agrees=True),
            improved_confidence=_make_doc_confidence(
                scores={"merchant": 0.99},
                arithmetic_agrees=True,
            ),
        ),
    }

    rel_report = evaluate_reliability(comparisons, gt)

    assert rel_report.baseline.validation_failure_count == 1
    assert rel_report.baseline.high_confidence_error_count == 1
    assert rel_report.baseline.high_confidence_errors[0].field_name == "merchant"
    assert rel_report.improved.validation_failure_count == 0
    assert rel_report.improved.high_confidence_error_count == 1
    assert rel_report.improved.high_confidence_errors[0].document_id == "d2"
    assert rel_report.improved.high_confidence_errors[0].score == 0.99
    assert rel_report.conflict_detection.conflict_detection_count == 3
    assert rel_report.conflict_detection.documents_affected_count == 2
    assert "0.80" in rel_report.threshold_note
    assert "arithmetic mismatch" in rel_report.threshold_note.lower()

    # Existing EvaluationReport and ComparisonReport keys remain unchanged.
    base_eval = evaluate_mode({"d1": base_d1, "d2": base_d2}, gt, ExecutionMode.BASELINE)
    imp_eval = evaluate_mode({"d1": imp_d1, "d2": imp_d2}, gt, ExecutionMode.IMPROVED)
    comp_eval = compare_modes(base_eval, imp_eval)
    assert set(base_eval.model_dump().keys()) == {
        "mode",
        "total_documents",
        "exact_match_count",
        "exact_match_accuracy",
        "missing_field_rate",
        "field_metrics",
        "per_document",
    }
    assert set(comp_eval.model_dump().keys()) == {
        "baseline",
        "improved",
        "exact_match_delta",
        "field_accuracy_deltas",
        "generated_at",
    }

    rel_path = export_reliability_report(rel_report, tmp_path)
    assert rel_path == tmp_path / "reliability_report.json"
    loaded = ReliabilityReport.model_validate_json(rel_path.read_text(encoding="utf-8"))
    assert loaded.conflict_detection.conflict_detection_count == 3
    assert loaded.high_confidence_threshold == 0.80


def test_evaluate_reliability_validation_errors() -> None:
    gt = {"d1": _make_doc()}
    res = _make_pipeline_result("d1", ExecutionMode.BASELINE, _make_doc())
    conf = _make_doc_confidence()

    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        evaluate_mode_reliability(
            {"d1": res},
            gt,
            {"d1": conf},
            ExecutionMode.BASELINE,
            high_confidence_threshold=1.5,
        )

    with pytest.raises(ValueError, match="Expected mode='improved'"):
        evaluate_mode_reliability(
            {"d1": res},
            gt,
            {"d1": conf},
            ExecutionMode.IMPROVED,
        )

    with pytest.raises(ValueError, match="pipeline result"):
        evaluate_mode_reliability({}, gt, {"d1": conf}, ExecutionMode.BASELINE)

    missing_field_conf = DocumentConfidence(
        fields={k: v for k, v in conf.fields.items() if k != "merchant"},
        mean_score=0.9,
        arithmetic_agrees=True,
    )
    wrong_res = _make_pipeline_result(
        "d1",
        ExecutionMode.BASELINE,
        _make_doc(merchant="Other"),
    )
    with pytest.raises(ValueError, match="Missing confidence score for field 'merchant'"):
        evaluate_mode_reliability(
            {"d1": wrong_res},
            gt,
            {"d1": missing_field_conf},
            ExecutionMode.BASELINE,
        )

    comp_no_conf = PipelineComparisonResult(
        baseline=res,
        improved=_make_pipeline_result("d1", ExecutionMode.IMPROVED, _make_doc()),
        conflicts=_make_conflict_report("d1", 0),
        baseline_confidence=None,
        improved_confidence=conf,
    )
    with pytest.raises(ValueError, match="missing baseline_confidence"):
        evaluate_reliability({"d1": comp_no_conf}, gt)


class _FakeCompareBatchPipeline:
    """Mock pipeline exposing compare() for CLI reliability integration tests."""

    def __init__(
        self,
        comparisons: dict[str, PipelineComparisonResult],
        fail_on_stem: str | None = None,
        exc: Exception | None = None,
    ) -> None:
        self.comparisons = comparisons
        self.fail_on_stem = fail_on_stem
        self.exc = exc
        self.calls: list[tuple[int, str]] = []

    def compare(self, file_path: Path) -> PipelineComparisonResult:
        self.calls.append((id(self), file_path.stem))
        if self.exc is not None and (
            self.fail_on_stem is None or file_path.stem == self.fail_on_stem
        ):
            raise self.exc
        return self.comparisons[file_path.stem]


def test_cli_compare_pipeline_exports_reliability_and_keeps_reports_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir, gt_dir, out_dir, _ = _setup_batch_dirs(tmp_path)
    comparisons = {
        "doc_a": PipelineComparisonResult(
            baseline=_make_pipeline_result(
                "doc_a",
                ExecutionMode.BASELINE,
                _make_doc(merchant="Wrong A", total=100.0),
                warnings=["Arithmetic mismatch: example"],
            ),
            improved=_make_pipeline_result(
                "doc_a",
                ExecutionMode.IMPROVED,
                _make_doc(merchant="Store A", total=100.0),
            ),
            conflicts=_make_conflict_report("doc_a", 1),
            baseline_confidence=_make_doc_confidence(
                scores={"merchant": 0.90},
                arithmetic_agrees=True,
            ),
            improved_confidence=_make_doc_confidence(arithmetic_agrees=True),
        ),
        "doc_b": PipelineComparisonResult(
            baseline=_make_pipeline_result(
                "doc_b",
                ExecutionMode.BASELINE,
                _make_doc(merchant="Store B", total=200.0),
            ),
            improved=_make_pipeline_result(
                "doc_b",
                ExecutionMode.IMPROVED,
                _make_doc(merchant="Store B", total=200.0),
            ),
            conflicts=_make_conflict_report("doc_b", 0),
            baseline_confidence=_make_doc_confidence(arithmetic_agrees=True),
            improved_confidence=_make_doc_confidence(arithmetic_agrees=True),
        ),
    }
    fake_pipeline = _FakeCompareBatchPipeline(comparisons)
    monkeypatch.setattr("veridoc.pipeline.VeriDocPipeline", lambda: fake_pipeline)

    exit_code = evaluation_main(
        ["--raw-dir", str(raw_dir), "--ground-truth-dir", str(gt_dir), "--output-dir", str(out_dir)]
    )
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "Evaluated 2 document(s)." in out
    assert len(fake_pipeline.calls) == 2
    assert len({call[0] for call in fake_pipeline.calls}) == 1

    base_loaded = EvaluationReport.model_validate_json(
        (out_dir / "evaluation_baseline.json").read_text(encoding="utf-8")
    )
    imp_loaded = EvaluationReport.model_validate_json(
        (out_dir / "evaluation_improved.json").read_text(encoding="utf-8")
    )
    comp_loaded = ComparisonReport.model_validate_json(
        (out_dir / "comparison_report.json").read_text(encoding="utf-8")
    )
    rel_loaded = ReliabilityReport.model_validate_json(
        (out_dir / "reliability_report.json").read_text(encoding="utf-8")
    )
    df = pd.read_csv(out_dir / "field_summary.csv")

    assert set(base_loaded.model_dump().keys()) == {
        "mode",
        "total_documents",
        "exact_match_count",
        "exact_match_accuracy",
        "missing_field_rate",
        "field_metrics",
        "per_document",
    }
    assert set(imp_loaded.model_dump().keys()) == set(base_loaded.model_dump().keys())
    assert set(comp_loaded.model_dump().keys()) == {
        "baseline",
        "improved",
        "exact_match_delta",
        "field_accuracy_deltas",
        "generated_at",
    }
    assert list(df["field_name"]) == [*EVALUATED_FIELDS, "exact_match"]
    assert rel_loaded.baseline.validation_failure_count == 1
    assert rel_loaded.baseline.high_confidence_error_count == 1
    assert rel_loaded.improved.validation_failure_count == 0
    assert rel_loaded.conflict_detection.conflict_detection_count == 1
    assert rel_loaded.conflict_detection.affected_documents == ["doc_a"]

    from veridoc.evaluation import PerDocumentDiagnosticsReport

    diag_path = out_dir / "per_document_diagnostics.json"
    assert diag_path.exists()
    diag_loaded = PerDocumentDiagnosticsReport.model_validate_json(
        diag_path.read_text(encoding="utf-8")
    )
    assert diag_loaded.total_documents == 2
    doc_a_diag = next(d for d in diag_loaded.documents if d.document_id == "doc_a")
    assert doc_a_diag.baseline.extracted.merchant == "Wrong A"
    assert doc_a_diag.improved.extracted.merchant == "Store A"
    assert doc_a_diag.baseline.field_matches["merchant"] is False
    assert doc_a_diag.improved.field_matches["merchant"] is True
    assert doc_a_diag.baseline.preprocessing_applied == []
    assert doc_a_diag.improved.preprocessing_applied == ["grayscale"]
    assert doc_a_diag.baseline.warnings == ["Arithmetic mismatch: example"]
    assert doc_a_diag.baseline.confidence_scores["merchant"] == 0.90


def test_cli_compare_pipeline_failure_writes_no_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir, gt_dir, out_dir, _ = _setup_batch_dirs(tmp_path)
    ok_comp = PipelineComparisonResult(
        baseline=_make_pipeline_result("doc_a", ExecutionMode.BASELINE, _make_doc()),
        improved=_make_pipeline_result("doc_a", ExecutionMode.IMPROVED, _make_doc()),
        conflicts=_make_conflict_report("doc_a", 0),
        baseline_confidence=_make_doc_confidence(),
        improved_confidence=_make_doc_confidence(),
    )
    failing_pipeline = _FakeCompareBatchPipeline(
        {"doc_a": ok_comp},
        fail_on_stem="doc_b",
        exc=RuntimeError("boom on second doc"),
    )
    monkeypatch.setattr("veridoc.pipeline.VeriDocPipeline", lambda: failing_pipeline)
    code_1 = evaluation_main(
        ["--raw-dir", str(raw_dir), "--ground-truth-dir", str(gt_dir), "--output-dir", str(out_dir)]
    )
    assert code_1 == 1
    assert not out_dir.exists()

    bad_comp = PipelineComparisonResult(
        baseline=_make_pipeline_result("doc_a", ExecutionMode.BASELINE, _make_doc()),
        improved=_make_pipeline_result("doc_a", ExecutionMode.IMPROVED, _make_doc()),
        conflicts=_make_conflict_report("doc_a", 0),
        baseline_confidence=None,
        improved_confidence=_make_doc_confidence(),
    )
    bad_conf_pipeline = _FakeCompareBatchPipeline({"doc_a": bad_comp, "doc_b": ok_comp})
    monkeypatch.setattr("veridoc.pipeline.VeriDocPipeline", lambda: bad_conf_pipeline)
    code_2 = evaluation_main(
        ["--raw-dir", str(raw_dir), "--ground-truth-dir", str(gt_dir), "--output-dir", str(out_dir)]
    )
    assert code_2 == 1
    assert not out_dir.exists()
