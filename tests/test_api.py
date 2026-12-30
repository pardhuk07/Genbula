"""Contract tests for FastAPI backend (Member 3 / M3-05, M3-07)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Optional

import pytest
from fastapi.testclient import TestClient

from veridoc import __version__
from veridoc.api.app import app, get_evaluation_report_path, get_pipeline
from veridoc.confidence import DocumentConfidence, score_document_confidence
from veridoc.conflict_detection import ConflictReport, detect_conflicts
from veridoc.evaluation import compare_modes, evaluate_mode
from veridoc.pipeline import PipelineComparisonResult
from veridoc.schemas import (
    ExecutionMode,
    ExtractedDocument,
    InputType,
    OCRResult,
    OCRToken,
    PipelineResult,
)


class FakePipeline:
    """Mock pipeline recording temp paths, compare calls, and optional errors."""

    def __init__(
        self,
        exc: Optional[Exception] = None,
        improved_total: float = 25.0,
        improved_merchant: str = "FreshMart",
    ) -> None:
        self.exc = exc
        self.improved_total = improved_total
        self.improved_merchant = improved_merchant
        self.calls: list[tuple[Path, ExecutionMode]] = []
        self.compare_calls: int = 0

    def _build_ocr_and_result(
        self,
        file_path: Path,
        mode: ExecutionMode,
    ) -> tuple[PipelineResult, list[OCRResult]]:
        input_type = InputType.PDF if file_path.suffix.lower() == ".pdf" else InputType.IMAGE
        steps = ["grayscale", "denoise"] if mode == ExecutionMode.IMPROVED else []
        merchant = self.improved_merchant if mode == ExecutionMode.IMPROVED else "FreshMart"
        total = self.improved_total if mode == ExecutionMode.IMPROVED else 25.0
        mean_conf = 0.92 if mode == ExecutionMode.IMPROVED else 0.78
        raw_text = f"{merchant}\nTotal {total:.2f}"
        ocr = OCRResult(
            page_number=1,
            raw_text=raw_text,
            tokens=[
                OCRToken(text=merchant, confidence=mean_conf, bbox=[[0, 0], [50, 0], [50, 12], [0, 12]]),
                OCRToken(
                    text=f"Total {total:.2f}",
                    confidence=mean_conf,
                    bbox=[[0, 20], [50, 20], [50, 32], [0, 32]],
                ),
            ],
            mean_confidence=mean_conf,
            engine_version="fake",
        )
        result = PipelineResult(
            document_id=file_path.stem,
            source_filename=file_path.name,
            mode=mode,
            input_type=input_type,
            page_count=1,
            ocr_mean_confidence=mean_conf,
            extracted=ExtractedDocument(merchant=merchant, total=total),
            missing_fields=["invoice_number", "date", "items", "subtotal", "tax"],
            warnings=[],
            processing_time_ms=12.5,
            preprocessing_applied=steps,
            raw_text=raw_text,
        )
        return result, [ocr]

    def run(
        self,
        file_path: Path,
        mode: ExecutionMode = ExecutionMode.BASELINE,
    ) -> PipelineResult:
        self.calls.append((file_path, mode))
        if self.exc is not None:
            raise self.exc
        result, _ = self._build_ocr_and_result(file_path, mode)
        return result

    def compare(self, file_path: Path) -> PipelineComparisonResult:
        self.compare_calls += 1
        self.calls.append((file_path, ExecutionMode.BASELINE))
        if self.exc is not None:
            raise self.exc
        base_res, base_ocr = self._build_ocr_and_result(file_path, ExecutionMode.BASELINE)
        self.calls.append((file_path, ExecutionMode.IMPROVED))
        imp_res, imp_ocr = self._build_ocr_and_result(file_path, ExecutionMode.IMPROVED)
        conflicts = detect_conflicts(
            base_res,
            imp_res,
            baseline_ocr_results=base_ocr,
            improved_ocr_results=imp_ocr,
        )
        base_conf = score_document_confidence(
            base_res.extracted,
            ocr_results=base_ocr,
            warnings=base_res.warnings,
        )
        imp_conf = score_document_confidence(
            imp_res.extracted,
            ocr_results=imp_ocr,
            warnings=imp_res.warnings,
        )
        return PipelineComparisonResult(
            baseline=base_res,
            improved=imp_res,
            conflicts=conflicts,
            baseline_confidence=base_conf,
            improved_confidence=imp_conf,
        )


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Provide a TestClient and always clear FastAPI dependency overrides."""
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "veridoc",
        "version": __version__,
    }


def test_extract_default_query_and_form_modes_and_cleans_temp_file(
    client: TestClient,
) -> None:
    fake = FakePipeline()
    app.dependency_overrides[get_pipeline] = lambda: fake

    # Default mode is "improved"
    resp_default = client.post(
        "/extract",
        files={"file": ("receipt_a.png", b"fake-png-bytes", "image/png")},
    )
    assert resp_default.status_code == 200
    body = resp_default.json()
    assert body["mode"] == "improved"
    assert body["source_filename"] == "receipt_a.png"
    assert body["preprocessing_applied"] == ["grayscale", "denoise"]

    # Query parameter mode
    resp_query = client.post(
        "/extract?mode=baseline",
        files={"file": ("receipt_b.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert resp_query.status_code == 200
    assert resp_query.json()["mode"] == "baseline"
    assert resp_query.json()["input_type"] == "pdf"
    assert resp_query.json()["preprocessing_applied"] == []

    # Form parameter mode
    resp_form = client.post(
        "/extract",
        files={"file": ("receipt_c.jpg", b"fake-jpg-bytes", "image/jpeg")},
        data={"mode": "baseline"},
    )
    assert resp_form.status_code == 200
    assert resp_form.json()["mode"] == "baseline"

    # All temporary upload files and directories were deleted after each request
    assert len(fake.calls) == 3
    for temp_path, _ in fake.calls:
        assert not temp_path.exists()
        assert not temp_path.parent.exists()


def test_extract_rejects_bad_uploads_and_conflicting_modes(client: TestClient) -> None:
    fake = FakePipeline()
    app.dependency_overrides[get_pipeline] = lambda: fake

    resp_ext = client.post(
        "/extract",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp_ext.status_code == 400
    assert "Unsupported file extension" in resp_ext.json()["detail"]

    resp_empty = client.post(
        "/extract",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert resp_empty.status_code == 400
    assert "empty" in resp_empty.json()["detail"].lower()

    resp_conflict = client.post(
        "/extract?mode=baseline",
        files={"file": ("ok.png", b"data", "image/png")},
        data={"mode": "improved"},
    )
    assert resp_conflict.status_code == 400
    assert "Conflicting" in resp_conflict.json()["detail"]

    resp_invalid_mode = client.post(
        "/extract?mode=turbo",
        files={"file": ("ok.png", b"data", "image/png")},
    )
    assert resp_invalid_mode.status_code == 422
    assert fake.calls == []


def test_extract_422_and_500_hide_internals_and_clean_temp_file(
    client: TestClient,
) -> None:
    fake_corrupt = FakePipeline(exc=ValueError("bad image at C:\\secret\\tmp\\x.png"))
    app.dependency_overrides[get_pipeline] = lambda: fake_corrupt

    resp_422 = client.post(
        "/extract",
        files={"file": ("corrupt.png", b"not-an-image", "image/png")},
    )
    assert resp_422.status_code == 422
    detail_422 = resp_422.json()["detail"]
    assert "corrupted or unreadable" in detail_422.lower()
    assert "C:\\secret" not in detail_422
    assert not fake_corrupt.calls[0][0].exists()

    fake_boom = FakePipeline(exc=RuntimeError("boom at C:\\secret\\private\\receipt.png"))
    app.dependency_overrides[get_pipeline] = lambda: fake_boom

    resp_500 = client.post(
        "/extract",
        files={"file": ("crash.png", b"bytes", "image/png")},
    )
    assert resp_500.status_code == 500
    detail_500 = resp_500.json()["detail"]
    assert "C:\\secret" not in detail_500
    assert "Traceback" not in detail_500
    assert "boom" not in detail_500
    assert not fake_boom.calls[0][0].exists()


def test_compare_endpoint_runs_both_modes_and_cleans_temp_file(
    client: TestClient,
) -> None:
    fake = FakePipeline()
    app.dependency_overrides[get_pipeline] = lambda: fake

    resp = client.post(
        "/compare",
        files={"file": ("invoice.png", b"png-data", "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {
        "baseline",
        "improved",
        "conflicts",
        "baseline_confidence",
        "improved_confidence",
    }
    assert body["baseline"]["mode"] == "baseline"
    assert body["improved"]["mode"] == "improved"

    conflicts = ConflictReport.model_validate(body["conflicts"])
    assert conflicts.has_conflicts is False
    assert conflicts.conflict_count == 0
    assert len(conflicts.fields) == 7

    base_conf = DocumentConfidence.model_validate(body["baseline_confidence"])
    imp_conf = DocumentConfidence.model_validate(body["improved_confidence"])
    assert set(base_conf.fields.keys()) == set(imp_conf.fields.keys())
    assert imp_conf.mean_score >= base_conf.mean_score

    assert fake.compare_calls == 1
    assert len(fake.calls) == 2
    assert fake.calls[0][0] == fake.calls[1][0]
    assert [c[1] for c in fake.calls] == [ExecutionMode.BASELINE, ExecutionMode.IMPROVED]
    assert not fake.calls[0][0].exists()
    assert not fake.calls[0][0].parent.exists()


def test_compare_endpoint_surfaces_conflicts_confidence_and_sanitizes_name(
    client: TestClient,
) -> None:
    fake = FakePipeline(improved_total=30.0, improved_merchant="FreshMart Plus")
    app.dependency_overrides[get_pipeline] = lambda: fake

    resp = client.post(
        "/compare",
        files={"file": ("../../evil_cmp.png", b"png-data", "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    conflicts = ConflictReport.model_validate(body["conflicts"])
    assert conflicts.has_conflicts is True
    assert conflicts.conflict_count == 2
    conflicting = {f.field_name for f in conflicts.fields if f.conflict_detected}
    assert conflicting == {"merchant", "total"}

    total_conflict = next(f for f in conflicts.fields if f.field_name == "total")
    assert total_conflict.baseline_value == 25.0
    assert total_conflict.improved_value == 30.0
    assert total_conflict.evidence.baseline.page_numbers == [1]
    assert total_conflict.evidence.improved.page_numbers == [1]

    base_conf = DocumentConfidence.model_validate(body["baseline_confidence"])
    imp_conf = DocumentConfidence.model_validate(body["improved_confidence"])
    assert base_conf.fields["merchant"].signals.present is True
    assert imp_conf.fields["total"].signals.present is True

    assert fake.compare_calls == 1
    saved_path = fake.calls[0][0]
    assert saved_path.name == "evil_cmp.png"
    assert not saved_path.exists()
    assert not saved_path.parent.exists()


def test_compare_error_codes_and_no_leak(client: TestClient) -> None:
    fake_boom = FakePipeline(exc=RuntimeError("secret C:\\internal\\path.png"))
    app.dependency_overrides[get_pipeline] = lambda: fake_boom

    resp_400 = client.post(
        "/compare",
        files={"file": ("bad.exe", b"mz", "application/octet-stream")},
    )
    assert resp_400.status_code == 400

    resp_500 = client.post(
        "/compare",
        files={"file": ("ok.png", b"bytes", "image/png")},
    )
    assert resp_500.status_code == 500
    assert "C:\\internal" not in resp_500.json()["detail"]
    assert "Traceback" not in resp_500.json()["detail"]
    assert not fake_boom.calls[0][0].exists()


def test_evaluation_latest_404_200_and_500(
    client: TestClient,
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "comparison_report.json"
    app.dependency_overrides[get_evaluation_report_path] = lambda: missing_path

    resp_404 = client.get("/evaluation/latest")
    assert resp_404.status_code == 404

    # Write a real ComparisonReport JSON
    gt = {"doc_1": ExtractedDocument(merchant="Store A", total=10.0)}
    base = evaluate_mode(
        {"doc_1": ExtractedDocument(merchant="Store A", total=None)},
        gt,
        ExecutionMode.BASELINE,
    )
    imp = evaluate_mode(gt, gt, ExecutionMode.IMPROVED)
    comparison = compare_modes(base, imp)
    missing_path.write_text(comparison.model_dump_json(indent=2), encoding="utf-8")

    resp_200 = client.get("/evaluation/latest")
    assert resp_200.status_code == 200
    assert resp_200.json()["exact_match_delta"] == 1.0

    # Corrupt file returns 500 without leaking local filesystem path
    missing_path.write_text("{not valid json", encoding="utf-8")
    resp_500 = client.get("/evaluation/latest")
    assert resp_500.status_code == 500
    assert str(tmp_path) not in resp_500.json()["detail"]
    assert "Traceback" not in resp_500.json()["detail"]

    # Valid JSON failing ComparisonReport schema validation also returns 500 without leak
    missing_path.write_text('{"foo": "bar"}', encoding="utf-8")
    resp_schema_500 = client.get("/evaluation/latest")
    assert resp_schema_500.status_code == 500
    assert str(tmp_path) not in resp_schema_500.json()["detail"]
    assert "Traceback" not in resp_schema_500.json()["detail"]


def test_compare_empty_and_corrupt_422_and_filename_edge_cases(
    client: TestClient,
) -> None:
    fake_empty = FakePipeline()
    app.dependency_overrides[get_pipeline] = lambda: fake_empty

    resp_empty = client.post(
        "/compare",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert resp_empty.status_code == 400
    assert "empty" in resp_empty.json()["detail"].lower()

    resp_no_ext = client.post(
        "/extract",
        files={"file": ("receipt", b"data", "application/octet-stream")},
    )
    assert resp_no_ext.status_code == 400

    resp_stemless = client.post(
        "/extract",
        files={"file": (".png", b"data", "image/png")},
    )
    assert resp_stemless.status_code == 400
    assert fake_empty.calls == []

    # Path traversal filename must be sanitized inside temporary directory
    resp_traversal = client.post(
        "/extract",
        files={"file": ("../../evil.png", b"fake-png", "image/png")},
    )
    assert resp_traversal.status_code == 200
    saved_path = fake_empty.calls[0][0]
    assert saved_path.name == "evil.png"
    assert not saved_path.exists()
    assert not saved_path.parent.exists()

    # Corrupted upload during /compare returns 422 without leaking temp path
    fake_corrupt = FakePipeline(exc=ValueError("bad pdf at C:\\secret\\tmp\\y.pdf"))
    app.dependency_overrides[get_pipeline] = lambda: fake_corrupt

    resp_422 = client.post(
        "/compare",
        files={"file": ("corrupt.pdf", b"not-a-pdf", "application/pdf")},
    )
    assert resp_422.status_code == 422
    detail = resp_422.json()["detail"]
    assert "corrupted or unreadable" in detail.lower()
    assert "C:\\secret" not in detail
    assert not fake_corrupt.calls[0][0].exists()
