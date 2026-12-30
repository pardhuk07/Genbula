"""PaddleOCR wrapper module for VeriDoc.

Owner: Member 2
Backlog: M2-02

Important: Baseline and Improved execution modes must share the exact same
OCREngine configuration (see AGENTS.md Section 1.7).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

from veridoc.schemas import OCRResult, OCRToken

logger = logging.getLogger(__name__)

DEFAULT_ENGINE_VERSION = "paddleocr-2.x"


class OCREngine:
    """Deterministic wrapper around PaddleOCR returning normalized OCRResult."""

    def __init__(
        self,
        lang: str = "en",
        use_angle_cls: bool = True,
        ocr_client: Optional[Any] = None,
    ) -> None:
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self._ocr: Optional[Any] = ocr_client

    def _get_ocr(self) -> Any:
        """Lazily initialize and reuse a single PaddleOCR instance."""
        if self._ocr is None:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]

            self._ocr = PaddleOCR(
                use_angle_cls=self.use_angle_cls,
                lang=self.lang,
                use_gpu=False,
                show_log=False,
            )
            logger.info(
                "Initialized PaddleOCR (lang=%s, use_angle_cls=%s, use_gpu=False)",
                self.lang,
                self.use_angle_cls,
            )
        return self._ocr

    def _validate_image(self, image: Any) -> None:
        """Validate that image is a non-empty 2D or 3D image array."""
        if image is None or not hasattr(image, "shape") or not hasattr(image, "size"):
            raise ValueError("image must be a non-empty NumPy array.")
        if int(image.size) == 0:
            raise ValueError("image array is empty.")
        shape = tuple(image.shape)
        if len(shape) == 2:
            return
        if len(shape) == 3 and shape[2] in (1, 3, 4):
            return
        raise ValueError(f"Unsupported image shape for OCR: {shape}")

    def _is_blank_image(self, image: Any) -> bool:
        """Return True if all pixel values in the image are identical."""
        return bool(image.min() == image.max())

    def _empty_result(self, page_number: int) -> OCRResult:
        return OCRResult(
            page_number=page_number,
            raw_text="",
            tokens=[],
            mean_confidence=0.0,
            engine_version=DEFAULT_ENGINE_VERSION,
        )

    def _parse_bbox(self, raw_bbox: Any) -> list[list[float]]:
        """Normalize a PaddleOCR polygon while preserving original coordinates."""
        if not isinstance(raw_bbox, (list, tuple)):
            if raw_bbox is not None:
                logger.warning("Ignoring non-sequence PaddleOCR bbox: %r", raw_bbox)
            return []

        bbox: list[list[float]] = []
        for pt in raw_bbox:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                logger.warning("Skipping malformed PaddleOCR bbox point: %r", pt)
                return []
            x, y = float(pt[0]), float(pt[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                logger.warning("Skipping non-finite PaddleOCR bbox point: %r", pt)
                return []
            bbox.append([x, y])
        return bbox

    def _parse_confidence(self, conf_raw: Any) -> Optional[float]:
        """Parse and clamp a recognition confidence value to [0.0, 1.0]."""
        if isinstance(conf_raw, bool):
            return None
        value = float(conf_raw)
        if not math.isfinite(value):
            return None
        return max(0.0, min(1.0, value))

    def _parse_paddle_output(self, raw_output: Any) -> list[OCRToken]:
        """Parse PaddleOCR 2.x output lines into normalized OCRToken items."""
        if not isinstance(raw_output, (list, tuple)) or not raw_output:
            if raw_output not in (None, [], ()):
                logger.warning("Ignoring unexpected PaddleOCR output type: %r", type(raw_output).__name__)
            return []

        lines = raw_output[0]
        if not isinstance(lines, (list, tuple)) or not lines:
            if lines not in (None, [], ()):
                logger.warning("Ignoring unexpected PaddleOCR page output type: %r", type(lines).__name__)
            return []

        tokens: list[OCRToken] = []
        for entry in lines:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                logger.warning("Skipping malformed PaddleOCR entry: %r", entry)
                continue
            raw_bbox, text_info = entry
            if not isinstance(text_info, (list, tuple)) or len(text_info) != 2:
                logger.warning("Skipping malformed PaddleOCR text info: %r", text_info)
                continue
            text_raw, conf_raw = text_info
            if text_raw is None:
                continue
            text = str(text_raw).strip()
            if not text:
                continue
            try:
                confidence = self._parse_confidence(conf_raw)
                if confidence is None:
                    logger.warning("Skipping PaddleOCR entry with invalid confidence: %r", entry)
                    continue
                bbox = self._parse_bbox(raw_bbox)
            except (TypeError, ValueError, IndexError):
                logger.warning("Skipping PaddleOCR entry with invalid values: %r", entry)
                continue
            tokens.append(OCRToken(text=text, confidence=confidence, bbox=bbox))
        return tokens

    def run(self, image: Any, page_number: int = 1) -> OCRResult:
        """Run OCR on a single NumPy image array.

        Args:
            image: NumPy image array (BGR or grayscale).
            page_number: 1-indexed page number.

        Returns:
            Normalized OCRResult with raw_text, tokens, and mean confidence.

        Raises:
            ValueError: If page_number < 1 or image is invalid/empty.
        """
        if page_number < 1:
            raise ValueError(f"page_number must be >= 1, got {page_number}")

        self._validate_image(image)
        if self._is_blank_image(image):
            logger.debug("Blank image detected on page %d; skipping OCR.", page_number)
            return self._empty_result(page_number)

        raw_output = self._get_ocr().ocr(image, cls=self.use_angle_cls)
        tokens = self._parse_paddle_output(raw_output)
        if not tokens:
            return self._empty_result(page_number)

        raw_text = "\n".join(token.text for token in tokens)
        mean_confidence = sum(token.confidence for token in tokens) / len(tokens)
        return OCRResult(
            page_number=page_number,
            raw_text=raw_text,
            tokens=tokens,
            mean_confidence=mean_confidence,
            engine_version=DEFAULT_ENGINE_VERSION,
        )
