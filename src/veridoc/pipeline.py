"""End-to-end pipeline orchestrator for Baseline and Improved modes.

Owner: Member 3
Backlog: M3-03

Fair Comparison Guarantee (AGENTS.md Section 1.7):
- Both ``ExecutionMode.BASELINE`` and ``ExecutionMode.IMPROVED`` reuse the
  exact same ``OCREngine`` instance, field extractor, and schema validator.
- The **only** difference between modes is whether Member 1's preprocessing
  pipeline runs before OCR.
- ``processing_time_ms`` is measured identically for both modes around the
  same execution block (ingestion, optional preprocessing, OCR, extraction,
  and validation), after resolving the shared OCR engine instance.

Open Team Decision — PDF Embedded Text:
- Currently, PDF pages are rendered to images and passed through OCR in
  **both** modes even when ``page.embedded_text`` is present. This keeps
  baseline vs. improved comparisons strictly fair during Milestone 1.
- The team should decide later whether to add an embedded-text fast path for
  born-digital PDFs and document any change in ``SPEC.md``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from veridoc import extraction, ingestion, preprocessing, validation
from veridoc.confidence import DocumentConfidence, score_document_confidence
from veridoc.conflict_detection import ConflictReport, detect_conflicts
from veridoc.interfaces import (
    DocumentLoader,
    FieldExtractor,
    ImagePreprocessor,
    OCREngineProtocol,
    SchemaValidator,
)
from veridoc.ocr import OCREngine
from veridoc.schemas import (
    ExecutionMode,
    IngestedDocument,
    InputType,
    OCRResult,
    OCRToken,
    PipelineResult,
)

logger = logging.getLogger(__name__)


class PipelineComparisonResult(BaseModel):
    """Side-by-side Baseline/Improved run results, conflicts, and confidence."""

    baseline: PipelineResult
    improved: PipelineResult
    conflicts: ConflictReport
    baseline_confidence: Optional[DocumentConfidence] = None
    improved_confidence: Optional[DocumentConfidence] = None


def _merge_ocr_results(results: list[OCRResult]) -> tuple[str, OCRResult, float]:
    """Combine per-page OCR outputs into one merged result and mean confidence.

    Uses token-weighted mean confidence when tokens are present; otherwise
    falls back to the arithmetic mean of page-level ``mean_confidence`` values.
    """
    combined_text = "\n".join(res.raw_text for res in results if res.raw_text)
    all_tokens: list[OCRToken] = []
    for res in results:
        all_tokens.extend(res.tokens)

    if all_tokens:
        mean_conf = sum(tok.confidence for tok in all_tokens) / len(all_tokens)
    elif results:
        mean_conf = sum(res.mean_confidence for res in results) / len(results)
    else:
        mean_conf = 0.0

    # Clamp and round cleanly to stay strictly inside [0.0, 1.0].
    mean_conf = round(max(0.0, min(1.0, mean_conf)), 6)

    if len(results) == 1:
        single = results[0]
        return combined_text, single, round(max(0.0, min(1.0, single.mean_confidence)), 6)

    engine_version = results[0].engine_version if results else "paddleocr"
    merged = OCRResult(
        page_number=1,
        raw_text=combined_text,
        tokens=all_tokens,
        mean_confidence=mean_conf,
        engine_version=engine_version,
    )
    return combined_text, merged, mean_conf


class VeriDocPipeline:
    """Runs ingestion, optional preprocessing, OCR, extraction, and validation.

    All collaborators match the protocols in ``veridoc.interfaces`` so unit
    tests can inject lightweight fakes while Member 1 and Member 2 modules
    are under development.
    """

    def __init__(
        self,
        document_loader: Optional[DocumentLoader] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
        ocr_engine: Optional[OCREngineProtocol] = None,
        field_extractor: Optional[FieldExtractor] = None,
        schema_validator: Optional[SchemaValidator] = None,
        preprocessing_config: Optional[dict[str, Any]] = None,
    ) -> None:
        self._document_loader: DocumentLoader = (
            document_loader if document_loader is not None else ingestion
        )
        self._preprocessor: ImagePreprocessor = (
            preprocessor if preprocessor is not None else preprocessing
        )
        self._ocr_engine: Optional[OCREngineProtocol] = ocr_engine
        self._field_extractor: FieldExtractor = (
            field_extractor if field_extractor is not None else extraction
        )
        self._schema_validator: SchemaValidator = (
            schema_validator if schema_validator is not None else validation
        )
        self._preprocessing_config: Optional[dict[str, Any]] = (
            dict(preprocessing_config) if preprocessing_config is not None else None
        )

    def _get_ocr_engine(self) -> OCREngineProtocol:
        """Return the shared OCR engine instance, creating it lazily once."""
        if self._ocr_engine is None:
            self._ocr_engine = OCREngine()
        return self._ocr_engine

    def _run_with_ocr_results(
        self,
        file_path: Path,
        mode: ExecutionMode = ExecutionMode.BASELINE,
    ) -> tuple[PipelineResult, list[OCRResult]]:
        """Execute one mode and return both ``PipelineResult`` and per-page OCR."""
        path = Path(file_path)
        exec_mode = ExecutionMode(mode)

        # Resolve the shared OCR engine before starting the timer so one-time
        # initialization does not skew whichever mode happens to execute first.
        ocr_engine = self._get_ocr_engine()

        start_time = time.perf_counter()

        ingested: IngestedDocument = self._document_loader.load_document(path)
        if not ingested.pages:
            raise ValueError(f"No pages were loaded from document '{path}'.")

        if ingested.input_type == InputType.PDF:
            # Open team decision: always OCR rendered PDF pages in both modes
            # for fair baseline vs. improved comparison rather than bypassing OCR.
            logger.debug(
                "PDF '%s' has %d page(s); running OCR on rendered images in %s mode "
                "(embedded text fast-path intentionally deferred for team decision).",
                path.name,
                len(ingested.pages),
                exec_mode.value,
            )

        preprocessing_applied: list[str] = []
        ocr_results: list[OCRResult] = []

        for page in ingested.pages:
            if page.image is None:
                raise ValueError(
                    f"Page {page.page_number} of '{path}' has no rendered image array."
                )

            image_for_ocr = page.image
            if exec_mode == ExecutionMode.IMPROVED:
                image_for_ocr, steps = self._preprocessor.preprocess_image(
                    page.image,
                    config=self._preprocessing_config,
                )
                for step in steps:
                    if step not in preprocessing_applied:
                        preprocessing_applied.append(step)

            ocr_result = ocr_engine.run(image_for_ocr, page_number=page.page_number)
            ocr_results.append(ocr_result)

        combined_text, merged_ocr, mean_confidence = _merge_ocr_results(ocr_results)
        raw_fields = self._field_extractor.extract_fields(
            combined_text,
            ocr_result=merged_ocr,
        )
        extraction_result = self._schema_validator.validate_extracted_data(
            raw_fields,
            raw_text=combined_text,
        )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

        logger.info(
            "Processed '%s' mode=%s pages=%d confidence=%.4f time_ms=%.3f",
            path.name,
            exec_mode.value,
            len(ingested.pages),
            mean_confidence,
            elapsed_ms,
        )

        result = PipelineResult(
            document_id=path.stem,
            source_filename=path.name,
            mode=exec_mode,
            input_type=ingested.input_type,
            page_count=len(ingested.pages),
            ocr_mean_confidence=mean_confidence,
            extracted=extraction_result.document,
            missing_fields=extraction_result.missing_fields,
            warnings=extraction_result.warnings,
            processing_time_ms=elapsed_ms,
            preprocessing_applied=preprocessing_applied,
            raw_text=combined_text,
        )
        return result, ocr_results

    def run(
        self,
        file_path: Path,
        mode: ExecutionMode = ExecutionMode.BASELINE,
    ) -> PipelineResult:
        """Process a single invoice/receipt in the requested execution mode.

        Both modes reuse the exact same OCR engine instance, extraction logic,
        and validation logic. ``processing_time_ms`` is measured identically
        around document loading, optional preprocessing, OCR, extraction, and
        validation.

        Args:
            file_path: Path to the input image or PDF file.
            mode: ExecutionMode.BASELINE or ExecutionMode.IMPROVED.

        Returns:
            PipelineResult containing extracted JSON, metadata, and warnings.

        Raises:
            FileNotFoundError: Propagated if the loader cannot find the file.
            ValueError: If mode is invalid, no pages were loaded, or a page
                image is missing.
        """
        result, _ = self._run_with_ocr_results(file_path, mode=mode)
        return result

    def compare(self, file_path: Path) -> PipelineComparisonResult:
        """Run both Baseline and Improved modes and detect field conflicts.

        Uses the exact same OCR engine instance, extractor, and validator for
        both modes, and passes per-page ``OCRResult`` lists to
        ``detect_conflicts`` so evidence includes exact page numbers.

        Args:
            file_path: Path to the input image or PDF file.

        Returns:
            PipelineComparisonResult containing both ``PipelineResult`` objects
            and the resulting ``ConflictReport``.
        """
        baseline_res, baseline_ocr = self._run_with_ocr_results(
            file_path,
            mode=ExecutionMode.BASELINE,
        )
        improved_res, improved_ocr = self._run_with_ocr_results(
            file_path,
            mode=ExecutionMode.IMPROVED,
        )
        conflicts = detect_conflicts(
            baseline_res,
            improved_res,
            baseline_ocr_results=baseline_ocr,
            improved_ocr_results=improved_ocr,
        )
        baseline_confidence = score_document_confidence(
            baseline_res.extracted,
            ocr_results=baseline_ocr,
            warnings=baseline_res.warnings,
        )
        improved_confidence = score_document_confidence(
            improved_res.extracted,
            ocr_results=improved_ocr,
            warnings=improved_res.warnings,
        )
        return PipelineComparisonResult(
            baseline=baseline_res,
            improved=improved_res,
            conflicts=conflicts,
            baseline_confidence=baseline_confidence,
            improved_confidence=improved_confidence,
        )
