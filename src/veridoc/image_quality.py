"""Per-page image quality measurement for VeriDoc (Member 1, Week 2).

Owner: Member 1
Backlog: M1-W2-01..M1-W2-04

Provides deterministic, measurable image-quality signals (blur, skew, contrast,
and brightness) that Member 2's confidence-scoring module can consume without
fabricating or hardcoding confidence scores.

NOTE ON SHARED CONTRACT:
``ImageQualityMetrics``, ``PageImageQuality``, and ``PageQualityComparison``
are defined locally in this module as proposed models so ``schemas.py`` and
``interfaces.py`` remain untouched pending team approval (AGENTS.md Section 3).
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Optional

import cv2
import numpy as np
from pydantic import BaseModel, Field

from veridoc.preprocessing import (
    estimate_blur_score,
    estimate_skew_angle,
    preprocess_image,
    to_grayscale,
)
from veridoc.schemas import IngestedDocument, IngestedPage

logger = logging.getLogger(__name__)

QualityStage = Literal["original", "processed"]

_MIN_SKEW_FOREGROUND_PIXELS = 50
_MAX_SKEW_FOREGROUND_FRACTION = 0.98
_DEFAULT_MAX_SKEW_ANGLE = 45.0


class ImageQualityMetrics(BaseModel):
    """Measured physical image-quality metrics for a single invoice page.

    All fields represent actual measurable image statistics rather than
    arbitrary confidence scores. A field is ``None`` only when the metric
    cannot be reliably estimated (for example, ``skew_degrees`` on a blank
    or sparse page).

    Proposed shared contract model — move to ``veridoc.schemas`` only after
    team approval.
    """

    blur_variance: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Variance of the Laplacian of grayscale intensity (higher = sharper edges).",
    )
    skew_degrees: Optional[float] = Field(
        default=None,
        ge=-45.0,
        le=45.0,
        description=(
            "Estimated page tilt in degrees (positive = counter-clockwise in OpenCV coordinates; "
            "deskew correction angle is -skew_degrees). None when unestimable."
        ),
    )
    contrast_stddev: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Standard deviation of grayscale pixel intensities (0..127.5).",
    )
    brightness_mean: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=255.0,
        description="Mean grayscale pixel intensity on the 0..255 uint8 scale.",
    )

    def to_core_dict(self) -> dict[str, Optional[float]]:
        """Return the four core metrics as a plain JSON-serializable dict."""
        return {
            "blur_variance": self.blur_variance,
            "skew_degrees": self.skew_degrees,
            "contrast_stddev": self.contrast_stddev,
            "brightness_mean": self.brightness_mean,
        }


class PageImageQuality(BaseModel):
    """Image-quality measurement bound to a specific page and processing stage."""

    page_number: int = Field(..., ge=1)
    stage: QualityStage = Field(
        ...,
        description="Whether metrics were measured on the 'original' or 'processed' image.",
    )
    source_path: Optional[str] = Field(
        default=None,
        description="Source document path when available.",
    )
    image_shape: tuple[int, ...] = Field(
        ...,
        description="Shape of the measured NumPy image array.",
    )
    metrics: ImageQualityMetrics


class PageQualityComparison(BaseModel):
    """Before-and-after image-quality measurements for one page."""

    page_number: int = Field(..., ge=1)
    original: ImageQualityMetrics
    processed: ImageQualityMetrics
    preprocessing_applied: list[str] = Field(default_factory=list)
    source_path: Optional[str] = Field(
        default=None,
        description="Source document path when available.",
    )

    def to_comparison_dict(self) -> dict[str, dict[str, Optional[float]]]:
        """Return the compact ``{'original': ..., 'processed': ...}`` dict."""
        return {
            "original": self.original.to_core_dict(),
            "processed": self.processed.to_core_dict(),
        }


def _validate_and_to_grayscale(image: Any) -> tuple[np.ndarray, tuple[int, ...]]:
    """Validate a uint8 image array and return a non-mutated 2D grayscale view/copy.

    Supports 2D grayscale ``(H, W)``, 3D single-channel ``(H, W, 1)``, 3-channel
    BGR ``(H, W, 3)``, and 4-channel BGRA ``(H, W, 4)`` uint8 NumPy arrays.

    Args:
        image: Candidate image array.

    Returns:
        Tuple of ``(gray_image, original_shape)``.

    Raises:
        ValueError: If input is None, not an ndarray, empty, wrong dtype, or
            has an unsupported shape.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a non-empty NumPy ndarray.")

    if image.size == 0:
        raise ValueError("Input image array is empty.")

    if image.dtype != np.uint8:
        raise ValueError(f"Unsupported image dtype '{image.dtype}'. Expected uint8.")

    if image.ndim == 2:
        return image, tuple(image.shape)

    if image.ndim == 3 and image.shape[2] in (1, 3, 4):
        gray, _ = to_grayscale(image)
        return gray, tuple(image.shape)

    raise ValueError(
        f"Unsupported image shape {image.shape}. "
        "Expected (H, W) or (H, W, C) with C in (1, 3, 4)."
    )


def _has_reliable_skew_signal(gray: np.ndarray) -> bool:
    """Return True if a grayscale image contains enough foreground structure for skew estimation.

    Checks that the image is non-uniform and that Otsu binarization produces a
    foreground mask with enough pixels (and not virtually the entire canvas).
    """
    if int(np.min(gray)) == int(np.max(gray)):
        return False

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fg_count = cv2.countNonZero(binary)
    # Invert if text appears lighter than the background.
    if fg_count > binary.size // 2:
        fg_count = binary.size - fg_count

    if fg_count < _MIN_SKEW_FOREGROUND_PIXELS:
        return False

    if fg_count > binary.size * _MAX_SKEW_FOREGROUND_FRACTION:
        return False

    return True


def measure_blur_variance(image: Any) -> float:
    """Measure image sharpness using the variance of the Laplacian.

    Reuses ``veridoc.preprocessing.estimate_blur_score`` on a 2D grayscale
    representation without modifying the input image.

    Limitations:
        - Blank/uniform images legitimately return ``0.0``.
        - Heavy scanner noise, speckle, or aggressive sharpening/binarization
          can inflate Laplacian variance without improving OCR readability.
        - Values scale with image resolution and stroke density, so no single
          universal threshold applies to every invoice.

    Args:
        image: Input uint8 NumPy image array (grayscale, BGR, or BGRA).

    Returns:
        Non-negative Laplacian variance rounded to 4 decimal places.
    """
    gray, _ = _validate_and_to_grayscale(image)
    variance = max(0.0, estimate_blur_score(gray))
    return round(variance, 4)


def measure_skew_degrees(
    image: Any,
    max_angle: float = _DEFAULT_MAX_SKEW_ANGLE,
    coarse_step: float = 1.0,
    fine_step: float = 0.25,
) -> Optional[float]:
    """Estimate document tilt angle in degrees using horizontal projection profiling.

    Reuses ``veridoc.preprocessing.estimate_skew_angle`` after verifying the
    image is non-blank and has sufficient foreground structure.

    Sign convention:
        - Follows OpenCV's ``getRotationMatrix2D`` coordinates: positive values
          indicate counter-clockwise tilt; negative values indicate clockwise
          tilt. The correction angle needed to straighten the image is
          ``-skew_degrees``.

    Limitations:
        - Returns ``None`` for blank, uniform, or very sparse images (fewer
          than 50 foreground pixels) instead of returning a misleading ``0.0``.
        - Projection-profile scoring assumes dominant horizontal text lines;
          invoices dominated by vertical bars, heavy borders, or rotated photos
          beyond ``max_angle`` may reduce accuracy.
        - Search precision is bounded by ``fine_step`` (default ``0.25°``).

    Args:
        image: Input uint8 NumPy image array (grayscale, BGR, or BGRA).
        max_angle: Maximum absolute tilt angle (degrees) to search.
        coarse_step: Coarse sweep step size in degrees.
        fine_step: Fine sweep step size in degrees.

    Returns:
        Estimated tilt angle in degrees (rounded to 2 decimals), or ``None``
        when orientation cannot be reliably estimated.
    """
    if max_angle <= 0.0 or max_angle > 45.0:
        raise ValueError(f"max_angle must be in (0.0, 45.0], got {max_angle!r}.")
    if coarse_step <= 0.0 or fine_step <= 0.0:
        raise ValueError("coarse_step and fine_step must be positive.")

    gray, _ = _validate_and_to_grayscale(image)
    if not _has_reliable_skew_signal(gray):
        logger.debug("Insufficient foreground structure for reliable skew estimation.")
        return None

    correction_angle = estimate_skew_angle(
        gray,
        max_angle=max_angle,
        coarse_step=coarse_step,
        fine_step=fine_step,
    )
    # Negate correction angle so positive skew matches CCW image rotation.
    tilt_angle = round(-correction_angle, 2)
    return 0.0 if tilt_angle == 0.0 else tilt_angle


def measure_contrast_stddev(image: Any) -> float:
    """Measure global grayscale contrast via pixel-intensity standard deviation.

    Limitations:
        - Blank/uniform images return ``0.0``.
        - Global standard deviation does not detect localized faint text
          inside shadows or high-contrast dark borders surrounding faint ink.

    Args:
        image: Input uint8 NumPy image array (grayscale, BGR, or BGRA).

    Returns:
        Standard deviation of grayscale intensities (0.0 to ~127.5).
    """
    gray, _ = _validate_and_to_grayscale(image)
    return round(float(np.std(gray)), 4)


def measure_brightness_mean(image: Any) -> float:
    """Measure global brightness via mean grayscale pixel intensity.

    Limitations:
        - Mean intensity averages bright paper and dark ink together; a page
          with half dark shadow and half overexposed white can still report a
          mid-range mean.

    Args:
        image: Input uint8 NumPy image array (grayscale, BGR, or BGRA).

    Returns:
        Mean grayscale intensity on the 0.0..255.0 scale.
    """
    gray, _ = _validate_and_to_grayscale(image)
    return round(float(np.mean(gray)), 4)


def measure_image_quality(
    image: Any,
    max_skew_angle: float = _DEFAULT_MAX_SKEW_ANGLE,
) -> ImageQualityMetrics:
    """Measure blur, skew, contrast, and brightness for a single image array.

    Does not modify the input array and does not compute an arbitrary overall
    confidence score.

    Args:
        image: Input uint8 NumPy image array (grayscale, BGR, or BGRA).
        max_skew_angle: Maximum absolute tilt angle (degrees) for skew search.

    Returns:
        ``ImageQualityMetrics`` populated with measured values (``None`` where
        a metric cannot be reliably estimated).
    """
    gray, _ = _validate_and_to_grayscale(image)
    blur = round(max(0.0, estimate_blur_score(gray)), 4)
    contrast = round(float(np.std(gray)), 4)
    brightness = round(float(np.mean(gray)), 4)

    skew = measure_skew_degrees(gray, max_angle=max_skew_angle)

    metrics = ImageQualityMetrics(
        blur_variance=blur,
        skew_degrees=skew,
        contrast_stddev=contrast,
        brightness_mean=brightness,
    )
    logger.debug("Measured image quality: %s", metrics.to_core_dict())
    return metrics


def measure_page_quality(
    page: IngestedPage,
    stage: QualityStage = "original",
    max_skew_angle: float = _DEFAULT_MAX_SKEW_ANGLE,
) -> PageImageQuality:
    """Measure image quality for a single ``IngestedPage``.

    Args:
        page: Loaded image or rendered PDF page from ``veridoc.ingestion``.
        stage: Label indicating ``"original"`` or ``"processed"`` image.
        max_skew_angle: Maximum absolute tilt angle (degrees) for skew search.

    Returns:
        ``PageImageQuality`` associated with ``page.page_number``.

    Raises:
        ValueError: If ``page.image`` is missing or invalid.
    """
    _, shape = _validate_and_to_grayscale(page.image)
    metrics = measure_image_quality(page.image, max_skew_angle=max_skew_angle)
    return PageImageQuality(
        page_number=page.page_number,
        stage=stage,
        source_path=page.source_path,
        image_shape=shape,
        metrics=metrics,
    )


def measure_document_quality(
    document: IngestedDocument,
    stage: QualityStage = "original",
    max_skew_angle: float = _DEFAULT_MAX_SKEW_ANGLE,
) -> list[PageImageQuality]:
    """Measure every page in an ``IngestedDocument`` independently.

    Never merges or averages metrics across pages.

    Args:
        document: Document returned by ``veridoc.ingestion.load_document``.
        stage: Label indicating ``"original"`` or ``"processed"`` images.
        max_skew_angle: Maximum absolute tilt angle (degrees) for skew search.

    Returns:
        List of ``PageImageQuality`` entries preserving page order.
    """
    return [
        measure_page_quality(page, stage=stage, max_skew_angle=max_skew_angle)
        for page in document.pages
    ]


def compare_image_quality(
    original: Any,
    processed: Any,
    page_number: int = 1,
    preprocessing_applied: Optional[list[str]] = None,
    source_path: Optional[str] = None,
    max_skew_angle: float = _DEFAULT_MAX_SKEW_ANGLE,
) -> PageQualityComparison:
    """Measure and package original vs. processed image-quality metrics.

    Args:
        original: Original unpreprocessed uint8 image array.
        processed: Preprocessed uint8 image array.
        page_number: 1-based page number associated with the image pair.
        preprocessing_applied: Optional audit list returned by ``preprocess_image``.
        source_path: Optional source document path.
        max_skew_angle: Maximum absolute tilt angle (degrees) for skew search.

    Returns:
        ``PageQualityComparison`` holding both metric snapshots separately.
    """
    if page_number < 1:
        raise ValueError(f"page_number must be >= 1, got {page_number}.")

    original_metrics = measure_image_quality(original, max_skew_angle=max_skew_angle)
    processed_metrics = measure_image_quality(processed, max_skew_angle=max_skew_angle)
    return PageQualityComparison(
        page_number=page_number,
        original=original_metrics,
        processed=processed_metrics,
        preprocessing_applied=list(preprocessing_applied or []),
        source_path=source_path,
    )


def measure_preprocessing_quality(
    image: Any,
    config: Optional[dict[str, Any]] = None,
    page_number: int = 1,
    source_path: Optional[str] = None,
    max_skew_angle: float = _DEFAULT_MAX_SKEW_ANGLE,
) -> tuple[np.ndarray, list[str], PageQualityComparison]:
    """Run existing preprocessing and measure image quality before and after.

    Delegates directly to ``veridoc.preprocessing.preprocess_image`` without
    mutating the input image or duplicating preprocessing logic.

    Args:
        image: Original uint8 NumPy image array.
        config: Optional preprocessing configuration dictionary.
        page_number: 1-based page number for the comparison metadata.
        source_path: Optional source document path.
        max_skew_angle: Maximum absolute tilt angle (degrees) for skew search.

    Returns:
        Tuple of ``(processed_image, steps_applied, comparison)``.
    """
    _validate_and_to_grayscale(image)
    original_metrics = measure_image_quality(image, max_skew_angle=max_skew_angle)
    processed_image, steps_applied = preprocess_image(image, config=config)
    processed_metrics = measure_image_quality(processed_image, max_skew_angle=max_skew_angle)

    comparison = PageQualityComparison(
        page_number=page_number,
        original=original_metrics,
        processed=processed_metrics,
        preprocessing_applied=list(steps_applied),
        source_path=source_path,
    )
    return processed_image, steps_applied, comparison
