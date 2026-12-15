"""
BloodCell AI - image processing module.

All functions here perform real OpenCV processing on the supplied image.
No randomised or placeholder results are produced anywhere in this module.

Pipeline
--------
1. RGB -> Grayscale
2. Gaussian blur (noise reduction)
3. Otsu thresholding (segmentation)
4. Morphological opening (noise removal)
5. Contour detection
6. Area-based filtering
7. Bounding-box drawing
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")
MAX_FILE_MB = 15
MAX_PROCESS_SIDE = 1600  # long side is downscaled to this for processing speed


class ImageError(ValueError):
    """Raised when an uploaded file is not a usable image."""


@dataclass
class Settings:
    min_area: int = 150
    max_area: int = 20000
    blur_kernel: int = 5          # odd number
    morph_kernel: int = 3         # odd number
    morph_iterations: int = 2
    auto_polarity: bool = True    # flip mask if background was selected as foreground
    box_thickness: int = 2


@dataclass
class DetectionResult:
    original_rgb: np.ndarray
    gray: np.ndarray
    blurred: np.ndarray
    binary_raw: np.ndarray
    binary_clean: np.ndarray
    annotated_rgb: np.ndarray
    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    areas: List[float] = field(default_factory=list)
    otsu_threshold: float = 0.0
    contours_found: int = 0
    original_size: Tuple[int, int] = (0, 0)   # (width, height) of uploaded image
    processed_size: Tuple[int, int] = (0, 0)  # (width, height) actually processed
    polarity_inverted: bool = False

    @property
    def count(self) -> int:
        return len(self.boxes)


# --------------------------------------------------------------------------- #
# Loading / validation
# --------------------------------------------------------------------------- #
def load_image(file_bytes: bytes, filename: str = "") -> np.ndarray:
    """Validate and decode uploaded bytes into an RGB uint8 array."""
    if not file_bytes:
        raise ImageError("The uploaded file is empty.")

    if filename:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            raise ImageError(
                f"Unsupported file type '.{ext}'. Please upload a JPG, JPEG or PNG image."
            )

    if len(file_bytes) > MAX_FILE_MB * 1024 * 1024:
        raise ImageError(f"File is larger than {MAX_FILE_MB} MB. Please upload a smaller image.")

    try:
        pil = Image.open(io.BytesIO(file_bytes))
        pil.verify()  # integrity check
        pil = Image.open(io.BytesIO(file_bytes))  # reopen after verify()
        fmt = pil.format  # exif_transpose() returns a copy that loses .format
        if fmt not in ("JPEG", "PNG"):
            raise ImageError("The file content is not a valid JPG or PNG image.")
        pil = ImageOps.exif_transpose(pil)
        pil = pil.convert("RGB")
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise ImageError("The file could not be read as an image. It may be corrupted or not an image.")

    arr = np.array(pil, dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 32 or w < 32:
        raise ImageError("The image is too small (minimum 32 x 32 pixels).")
    return arr


def _resize_for_processing(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= MAX_PROCESS_SIDE:
        return rgb
    scale = MAX_PROCESS_SIDE / longest
    return cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def _odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1


# --------------------------------------------------------------------------- #
# Individual pipeline steps
# --------------------------------------------------------------------------- #
def to_grayscale(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def reduce_noise(gray: np.ndarray, kernel: int) -> np.ndarray:
    k = _odd(max(1, kernel))
    return cv2.GaussianBlur(gray, (k, k), 0)


def segment_otsu(blurred: np.ndarray, auto_polarity: bool = True):
    """Otsu threshold. Cells are normally darker than the smear background, so
    THRESH_BINARY_INV makes cells white. If auto_polarity is on and the white
    region covers most of the image (i.e. background was selected), invert."""
    thr, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    inverted = False
    if auto_polarity and np.count_nonzero(binary) > 0.5 * binary.size:
        binary = cv2.bitwise_not(binary)
        inverted = True
    return float(thr), binary, inverted


def morphological_open(binary: np.ndarray, kernel: int, iterations: int) -> np.ndarray:
    k = _odd(max(1, kernel))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, se, iterations=max(1, int(iterations)))


def find_and_filter_contours(binary_clean: np.ndarray, min_area: float, max_area: float):
    contours, _ = cv2.findContours(binary_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = []
    for c in contours:
        area = cv2.contourArea(c)
        if min_area <= area <= max_area:
            kept.append((c, area))
    return len(contours), kept


def draw_boxes(rgb: np.ndarray, kept, thickness: int = 2):
    out = rgb.copy()
    boxes, areas = [], []
    for c, area in kept:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), thickness)
        boxes.append((x, y, w, h))
        areas.append(area)
    return out, boxes, areas


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
def run_pipeline(rgb_full: np.ndarray, s: Settings) -> DetectionResult:
    original_size = (rgb_full.shape[1], rgb_full.shape[0])
    rgb = _resize_for_processing(rgb_full)
    processed_size = (rgb.shape[1], rgb.shape[0])

    gray = to_grayscale(rgb)
    blurred = reduce_noise(gray, s.blur_kernel)
    thr, binary_raw, inverted = segment_otsu(blurred, s.auto_polarity)
    binary_clean = morphological_open(binary_raw, s.morph_kernel, s.morph_iterations)
    n_contours, kept = find_and_filter_contours(binary_clean, s.min_area, s.max_area)
    annotated, boxes, areas = draw_boxes(rgb, kept, s.box_thickness)

    return DetectionResult(
        original_rgb=rgb,
        gray=gray,
        blurred=blurred,
        binary_raw=binary_raw,
        binary_clean=binary_clean,
        annotated_rgb=annotated,
        boxes=boxes,
        areas=areas,
        otsu_threshold=thr,
        contours_found=n_contours,
        original_size=original_size,
        processed_size=processed_size,
        polarity_inverted=inverted,
    )


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
def to_png_bytes(img: np.ndarray) -> bytes:
    """Encode an RGB or single-channel array as PNG bytes."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed.")
    return buf.tobytes()
