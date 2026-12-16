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
5. Distance-transform watershed (splits touching cells)   [optional]
6. Contour detection + area filtering
7. Rule-based classification: RBC / WBC / platelet (size + colour)
8. Bounding-box drawing (colour-coded by type)
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.segmentation import watershed

ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")
MAX_FILE_MB = 15
MAX_PROCESS_SIDE = 1600  # long side is downscaled to this for processing speed

CELL_TYPES = ("RBC", "WBC", "Platelet")
TYPE_COLORS = {            # RGB box colours
    "RBC": (0, 200, 0),
    "WBC": (255, 140, 0),
    "Platelet": (0, 120, 255),
}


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
    # --- added: overlap splitting and classification -----------------------
    split_touching: bool = True   # distance-transform watershed
    split_sensitivity: float = 0.6  # peak window as a fraction of typical radius (lower = more splits)
    merge_ratio: float = 0.65     # merge neighbours whose neck is >= ratio * smaller cell radius (lower = fewer splits)
    classify: bool = True
    platelet_min_area: int = 40   # smallest object kept (platelets are tiny)
    purple_rb: float = -5.0       # mean (R-B) below this = purple stain (WBC / platelet); pink RBCs are > 0
    platelet_ratio: float = 0.35  # purple and area < ratio * RBC median area -> platelet, else WBC
    debris_ratio: float = 0.20    # non-purple and area < ratio * RBC median area -> debris (dropped)
    platelet_floor_ratio: float = 0.08  # purple objects smaller than ratio * RBC median area are noise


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
    labels: List[str] = field(default_factory=list)     # "RBC" / "WBC" / "Platelet" per box
    otsu_threshold: float = 0.0
    contours_found: int = 0
    original_size: Tuple[int, int] = (0, 0)   # (width, height) of uploaded image
    processed_size: Tuple[int, int] = (0, 0)  # (width, height) actually processed
    polarity_inverted: bool = False
    objects_split: int = 0        # extra objects created by watershed

    @property
    def count(self) -> int:
        return len(self.boxes)

    @property
    def counts_by_type(self) -> Dict[str, int]:
        return {t: sum(1 for l in self.labels if l == t) for t in CELL_TYPES}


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


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    """Fill interior holes (e.g. the pale centre of a red cell) so the distance
    transform sees a solid disc instead of a ring."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def split_touching_cells(binary: np.ndarray, sensitivity: float = 0.6, merge_ratio: float = 0.8):
    """Distance-transform watershed.

    Returns (label_image, n_markers). label_image is int32: 0 = background,
    1..n = one id per separated object. Touching convex blobs are split along
    the neck between them; isolated cells keep a single id.
    """
    solid = _fill_holes(binary)
    dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)

    # typical cell radius = median of each connected blob's peak distance
    n_cc, cc = cv2.connectedComponents(solid)
    if n_cc <= 1:
        return np.zeros(binary.shape, np.int32), 0
    peaks_per_blob = np.array([dist[cc == i].max() for i in range(1, n_cc)])
    # upper quartile: small fragments and debris must not drag the typical radius down
    typical_r = float(np.percentile(peaks_per_blob, 75))
    if typical_r < 2:
        return cc.astype(np.int32), n_cc - 1

    # smooth slightly so pixel noise on the ridge does not create fake peaks
    sigma = max(1.0, 0.12 * typical_r)
    dist_s = cv2.GaussianBlur(dist, (0, 0), sigma)

    # local maxima inside a window proportional to the typical radius
    win = _odd(max(3, int(round(2 * sensitivity * typical_r))))
    local_max = cv2.dilate(dist_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))
    peak_mask = ((dist_s >= local_max - 1e-6) & (dist_s >= 0.45 * typical_r) & (solid > 0)).astype(np.uint8)

    # blobs too small to hold a "typical" peak (platelets, debris) get their own marker
    for i in range(1, n_cc):
        blob = cc == i
        if not peak_mask[blob].any():
            ys, xs = np.nonzero(blob)
            k = np.argmax(dist_s[ys, xs])
            peak_mask[ys[k], xs[k]] = 1

    peak_mask = cv2.dilate(peak_mask, np.ones((3, 3), np.uint8))
    _, markers = cv2.connectedComponents(peak_mask)

    # flood the inverted distance map from the markers, restricted to the cells
    labels = watershed(-dist_s, markers=markers.astype(np.int32), mask=solid > 0).astype(np.int32)
    labels = _merge_shallow_splits(labels, dist_s, merge_ratio)
    return labels, int(labels.max())


def _merge_shallow_splits(labels: np.ndarray, dist: np.ndarray, merge_ratio: float) -> np.ndarray:
    """Undo splits where the "neck" between two regions is nearly as wide as the
    smaller region itself (i.e. there is no real constriction, so it is one cell).

    neck  = highest distance-transform value along the shared border
    size  = peak distance value (radius) of each region
    merge when neck >= merge_ratio * min(radius_a, radius_b)
    """
    n = int(labels.max())
    if n < 2:
        return labels
    peak = np.zeros(n + 1, np.float32)
    np.maximum.at(peak, labels.ravel(), dist.ravel())

    neck: Dict[Tuple[int, int], float] = {}
    for a, b, d in ((labels[:, :-1], labels[:, 1:], np.minimum(dist[:, :-1], dist[:, 1:])),
                    (labels[:-1, :], labels[1:, :], np.minimum(dist[:-1, :], dist[1:, :]))):
        sel = (a != b) & (a > 0) & (b > 0)
        for la, lb, dv in zip(a[sel], b[sel], d[sel]):
            key = (int(min(la, lb)), int(max(la, lb)))
            if dv > neck.get(key, 0.0):
                neck[key] = float(dv)

    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (la, lb), nk in sorted(neck.items(), key=lambda kv: -kv[1]):
        if nk >= merge_ratio * min(peak[la], peak[lb]):
            ra, rb = find(la), find(lb)
            if ra != rb:
                parent[rb] = ra
    lut = np.array([find(i) for i in range(n + 1)], dtype=np.int32)
    merged = lut[labels]
    # relabel to 1..m
    _, inv = np.unique(merged, return_inverse=True)
    relabeled = inv.reshape(merged.shape).astype(np.int32)
    if (merged == 0).any():       # np.unique put background first -> id 0 stays 0
        return relabeled
    return relabeled + 1


def _contours_from_labels(labels: np.ndarray):
    """One contour per label id (largest external contour of that label)."""
    out = []
    for lid in range(1, int(labels.max()) + 1):
        m = (labels == lid).astype(np.uint8) * 255
        if not m.any():
            continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        out.append((c, m))
    return out


def find_and_filter_contours(binary_clean: np.ndarray, min_area: float, max_area: float):
    """Legacy (no-watershed) path: plain external contours with an area filter."""
    contours, _ = cv2.findContours(binary_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = []
    for c in contours:
        area = cv2.contourArea(c)
        if min_area <= area <= max_area:
            kept.append((c, area))
    return len(contours), kept


# --------------------------------------------------------------------------- #
# Classification (rule-based: relative size + colour)
# --------------------------------------------------------------------------- #
def _object_features(rgb: np.ndarray, contours_masks):
    feats = []
    for c, m in contours_masks:
        # use an eroded mask so the dark rim / blur halo does not dominate the colour
        inner = cv2.erode(m, np.ones((3, 3), np.uint8))
        sel = inner > 0 if inner.any() else m > 0
        px = rgb[sel].astype(np.float32)
        r, g, b = px[:, 0].mean(), px[:, 1].mean(), px[:, 2].mean()
        feats.append({
            "area": float(cv2.contourArea(c)),
            "gray": 0.299 * r + 0.587 * g + 0.114 * b,
            "r_minus_b": float(r - b),
            "green": float(g),
            "box": cv2.boundingRect(c),
        })
    return feats


def classify_objects(feats, purple_rb: float, platelet_ratio: float, debris_ratio: float,
                     platelet_floor_ratio: float = 0.04) -> List[str]:
    """Return a label per object: "RBC", "WBC", "Platelet" or "Debris".

    Colour decides the family, size decides within it (calibrated on BCCD, where
    mean R-B is about +15 for RBCs but about -50 for WBCs and -30 for platelets):

    - purple (R-B below purple_rb): small -> Platelet, large -> WBC
    - pink: RBC, unless it is a tiny fragment -> Debris

    "Small" and "large" are relative to the median pink object of the same image,
    so the rule adapts to magnification.
    """
    if not feats:
        return []
    purple = [f["r_minus_b"] < purple_rb for f in feats]
    pink_areas = [f["area"] for f, pu in zip(feats, purple) if not pu]
    ref = float(np.median(pink_areas)) if pink_areas else float(np.median([f["area"] for f in feats]))

    labels = []
    for f, pu in zip(feats, purple):
        if pu:
            if f["area"] < platelet_floor_ratio * ref:
                labels.append("Debris")
            else:
                labels.append("Platelet" if f["area"] < platelet_ratio * ref else "WBC")
        else:
            labels.append("Debris" if f["area"] < debris_ratio * ref else "RBC")

    # A WBC nucleus is lobed, so watershed can cut off purple pieces that look like
    # platelets. A "platelet" whose centre lies inside a WBC box is part of that WBC.
    wbc_boxes = [f["box"] for f, l in zip(feats, labels) if l == "WBC"]
    for i, (f, l) in enumerate(zip(feats, labels)):
        if l != "Platelet":
            continue
        cx, cy = f["box"][0] + f["box"][2] / 2, f["box"][1] + f["box"][3] / 2
        for (x, y, w, h) in wbc_boxes:
            if x - 0.1 * w <= cx <= x + 1.1 * w and y - 0.1 * h <= cy <= y + 1.1 * h:
                labels[i] = "Debris"
                break
    return labels


def draw_boxes(rgb: np.ndarray, kept, thickness: int = 2, labels=None):
    out = rgb.copy()
    boxes, areas = [], []
    for i, (c, area) in enumerate(kept):
        x, y, w, h = cv2.boundingRect(c)
        color = TYPE_COLORS.get(labels[i], (0, 255, 0)) if labels else (0, 255, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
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

    # lowest area we are willing to look at (platelets are tiny)
    floor = min(s.min_area, s.platelet_min_area) if s.classify else s.min_area

    n_before = len(cv2.findContours(binary_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
    if s.split_touching:
        labels_img, n_obj = split_touching_cells(binary_clean, s.split_sensitivity, s.merge_ratio)
        cm = _contours_from_labels(labels_img)
        n_contours = len(cm)
    else:
        cs, _ = cv2.findContours(binary_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cm = []
        for c in cs:
            m = np.zeros(binary_clean.shape, np.uint8)
            cv2.drawContours(m, [c], -1, 255, cv2.FILLED)
            cm.append((c, m))
        n_contours = len(cm)

    cm = [(c, m) for c, m in cm if floor <= cv2.contourArea(c) <= s.max_area]

    if s.classify:
        feats = _object_features(rgb, cm)
        types = classify_objects(feats, s.purple_rb, s.platelet_ratio, s.debris_ratio, s.platelet_floor_ratio)
        # "minimum area" still removes debris, but never removes platelets
        keep = [i for i, t in enumerate(types)
                if t != "Debris" and (t == "Platelet" or feats[i]["area"] >= s.min_area)]
        cm = [cm[i] for i in keep]
        types = [types[i] for i in keep]
    else:
        cm = [(c, m) for c, m in cm if cv2.contourArea(c) >= s.min_area]
        types = ["RBC"] * len(cm)

    kept = [(c, cv2.contourArea(c)) for c, _ in cm]
    annotated, boxes, areas = draw_boxes(rgb, kept, s.box_thickness, types if s.classify else None)

    return DetectionResult(
        original_rgb=rgb,
        gray=gray,
        blurred=blurred,
        binary_raw=binary_raw,
        binary_clean=binary_clean,
        annotated_rgb=annotated,
        boxes=boxes,
        areas=areas,
        labels=types,
        otsu_threshold=thr,
        contours_found=n_contours,
        original_size=original_size,
        processed_size=processed_size,
        polarity_inverted=inverted,
        objects_split=max(0, n_contours - n_before),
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
