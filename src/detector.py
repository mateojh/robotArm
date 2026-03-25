"""
detector.py — Robust multi-object colour + shape detector.

Improvements over the original host_vision_zed.py:
  1. Saturation floor raised to 150 → eliminates most skin-tone false positives.
  2. Shape validator rejects non-rectangular contours (faces, hands, cables).
  3. Skin-tone exclusion mask as a secondary safety net.
  4. Multiple simultaneous detections with per-object confidence scores.
  5. Depth annotation rendered onto the display frame for each detection.

Public API
----------
detect_objects(frame_bgr, colours=('red',))
    Returns a list of Detection named tuples.

draw_detections(display, detections, disparity_map, camera)
    Annotates a copy of the display frame with bounding boxes, labels,
    depth values, and confidence scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence
import numpy as np
import cv2

from config import (
    RED_LOWER_1, RED_UPPER_1, RED_LOWER_2, RED_UPPER_2,
    BLUE_LOWER, BLUE_UPPER, GREEN_LOWER, GREEN_UPPER,
    MIN_BLOB_AREA, MAX_BLOB_AREA,
    ASPECT_RATIO_MIN, ASPECT_RATIO_MAX,
    SOLIDITY_MIN, CONVEXITY_MIN,
    CORNER_COUNT_MIN, CORNER_COUNT_MAX,
    DETECTION_CONFIDENCE_MIN,
    COLOUR_BLOCK_BOX, COLOUR_BLOCK_NO_DEP,
)

# ---------------------------------------------------------------------------
# Internal skin-tone exclusion (HSV)
# ---------------------------------------------------------------------------
# Removes pixels likely to be human skin *before* shape analysis.
# Skin tone range in OpenCV HSV (0–180 H, 0–255 S/V):
#   H  0–22 (orange-ish warm hue)
#   S  15–170 (medium saturation — skin is not vivid)
#   V  60–255
# Since our RED S_MIN is 150, the overlap zone is:
#   H 0–10 (also red range), S 150–170 (ambiguous).
# We resolve ambiguity by checking shape AFTER colour; the shape validator
# is the primary guard.  This mask handles large blobs of exposed skin.
_SKIN_LOWER = np.array([ 0,  15,  60], dtype=np.uint8)
_SKIN_UPPER = np.array([22, 165, 255], dtype=np.uint8)

# Colour definitions: name → (lower, upper) or list of (lower, upper) pairs.
# Red needs two pairs because it wraps around 0/180 in HSV.
_COLOUR_RANGES: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
    "red":   [(RED_LOWER_1, RED_UPPER_1), (RED_LOWER_2, RED_UPPER_2)],
    "blue":  [(BLUE_LOWER,  BLUE_UPPER)],
    "green": [(GREEN_LOWER, GREEN_UPPER)],
}

# BGR colour used to draw each object's bounding box on screen
_DRAW_COLOURS: dict[str, tuple[int, int, int]] = {
    "red":   (0,  60, 220),
    "blue":  (220, 60,  0),
    "green": (30, 200,  30),
}


# ---------------------------------------------------------------------------
# Data structure for a single detection
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """
    One validated object detection result.

    Attributes
    ----------
    colour : str
        Colour label, e.g. ``"red"``, ``"blue"``.
    cx, cy : int
        Centroid pixel coordinates in the left camera image.
    area : float
        Contour area in pixels².
    bbox : tuple[int, int, int, int]
        Bounding box as ``(x, y, width, height)`` in pixels.
    confidence : float
        Shape-quality score in [0, 1].  Higher = more rectangular.
    depth_m : float or None
        Metric depth from stereo disparity (metres). None if unavailable.
    contour : np.ndarray
        Raw OpenCV contour (for further processing if needed).
    """
    colour:     str
    cx:         int
    cy:         int
    area:       float
    bbox:       tuple[int, int, int, int]
    confidence: float
    depth_m:    Optional[float] = None
    contour:    np.ndarray = field(default_factory=lambda: np.array([]))


# ---------------------------------------------------------------------------
# Core detection helpers
# ---------------------------------------------------------------------------

def _ycrcb_skin_mask(bgr_image: np.ndarray) -> np.ndarray:
    """
    Compute a skin-tone mask using YCrCb colour space.

    YCrCb skin detection is significantly more robust across different
    skin tones and lighting conditions than HSV-based skin detection.
    Based on the Kovac et al. empirical thresholds widely validated in
    the literature: Cb 77–127, Cr 133–173.

    Parameters
    ----------
    bgr_image : ndarray of shape (H, W, 3)
        Input image in BGR order.

    Returns
    -------
    ndarray of shape (H, W), dtype uint8
        Binary mask: 255 = skin, 0 = not skin.
    """
    ycrcb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(
        ycrcb,
        np.array([  0, 133,  77], dtype=np.uint8),
        np.array([255, 173, 127], dtype=np.uint8),
    )


def _build_colour_mask(hsv: np.ndarray, colour: str) -> np.ndarray:
    """
    Build a binary mask for the given colour name using HSV thresholds.

    Parameters
    ----------
    hsv : ndarray of shape (H, W, 3)
        Input image in HSV colour space.
    colour : str
        Colour key that must exist in ``_COLOUR_RANGES``.

    Returns
    -------
    ndarray of shape (H, W), dtype uint8
        Binary mask: 255 where pixels match the colour, 0 elsewhere.

    Raises
    ------
    ValueError
        If ``colour`` is not in the known colour dictionary.
    """
    if colour not in _COLOUR_RANGES:
        raise ValueError(f"Unknown colour '{colour}'. Known: {list(_COLOUR_RANGES)}")

    masks = [cv2.inRange(hsv, lo, hi) for lo, hi in _COLOUR_RANGES[colour]]
    combined = masks[0]
    for m in masks[1:]:
        combined = cv2.bitwise_or(combined, m)
    return combined


def _exclude_skin(hsv: np.ndarray, mask: np.ndarray, bgr_image: np.ndarray | None = None) -> np.ndarray:
    """
    Remove pixels that are likely human skin from a colour mask.

    Uses both HSV-based skin detection (fast) and optionally YCrCb-based
    detection (more accurate across lighting conditions) when the original
    BGR image is provided.

    Parameters
    ----------
    hsv : ndarray of shape (H, W, 3)
        Source image in HSV colour space.
    mask : ndarray of shape (H, W), dtype uint8
        Colour mask to be filtered.
    bgr_image : ndarray or None
        Original BGR image. If provided, YCrCb skin mask is also applied.

    Returns
    -------
    ndarray of shape (H, W), dtype uint8
        Filtered mask with skin-coloured regions zeroed out.
    """
    skin_hsv = cv2.inRange(hsv, _SKIN_LOWER, _SKIN_UPPER)

    if bgr_image is not None:
        skin_ycrcb = _ycrcb_skin_mask(bgr_image)
        combined_skin = cv2.bitwise_or(skin_hsv, skin_ycrcb)
    else:
        combined_skin = skin_hsv

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    skin_dilated = cv2.dilate(combined_skin, kernel, iterations=1)
    return cv2.bitwise_and(mask, cv2.bitwise_not(skin_dilated))


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    """
    Apply morphological open + close to remove noise and fill holes.

    Parameters
    ----------
    mask : ndarray of shape (H, W), dtype uint8

    Returns
    -------
    ndarray of shape (H, W), dtype uint8
        Cleaned binary mask.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _score_contour(contour: np.ndarray) -> float:
    """
    Compute a [0, 1] shape confidence score for a single contour.

    A rectangular block scores close to 1.  Circular/oval/irregular shapes
    (faces, shadows, cables) score much lower and are rejected.

    Scoring components
    ------------------
    solidity    : contour_area / bounding_rect_area   (blocks ≈ 0.85)
    convexity   : contour_area / convex_hull_area      (blocks ≈ 0.95)
    corner_bonus: 1.0 if approxPolyDP gives 4–6 corners, else 0.7

    Parameters
    ----------
    contour : ndarray
        OpenCV contour array.

    Returns
    -------
    float
        Confidence in [0, 1], or 0.0 if any hard gate fails.
    """
    area = cv2.contourArea(contour)

    # ── Hard gates ─────────────────────────────────────────────────
    if not (MIN_BLOB_AREA <= area <= MAX_BLOB_AREA):
        return 0.0

    x, y, w, h = cv2.boundingRect(contour)
    aspect = w / max(h, 1)
    if not (ASPECT_RATIO_MIN <= aspect <= ASPECT_RATIO_MAX):
        return 0.0

    rect_area = max(w * h, 1)
    solidity  = area / rect_area
    if solidity < SOLIDITY_MIN:
        return 0.0

    hull_area = cv2.contourArea(cv2.convexHull(contour))
    convexity = area / max(hull_area, 1)
    if convexity < CONVEXITY_MIN:
        return 0.0

    eps    = 0.04 * cv2.arcLength(contour, True)
    poly   = cv2.approxPolyDP(contour, eps, True)
    ncorn  = len(poly)
    if not (CORNER_COUNT_MIN <= ncorn <= CORNER_COUNT_MAX):
        return 0.0

    # ── Continuous score ───────────────────────────────────────────
    corner_bonus = 1.0 if 4 <= ncorn <= 6 else 0.75
    score = ((solidity + convexity) / 2.0) * corner_bonus
    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_objects(
    frame_bgr: np.ndarray,
    colours: Sequence[str] = ("red",),
) -> list[Detection]:
    """
    Detect coloured rectangular blocks in a BGR image.

    Applies per-colour HSV masking, skin-tone exclusion, morphological
    cleanup, contour extraction, shape validation, and confidence scoring
    to return a ranked list of block detections.

    Parameters
    ----------
    frame_bgr : ndarray of shape (H, W, 3), dtype uint8
        Left-eye BGR image from the ZED Mini (or any colour camera).
    colours : sequence of str
        Colour names to detect simultaneously (default ``["red"]``).
        Supported values: ``"red"``, ``"blue"``, ``"green"``.

    Returns
    -------
    list of Detection
        One entry per validated block, sorted by confidence (descending).
        Empty list if no blocks are found.

    Example
    -------
    >>> detections = detect_objects(left_bgr, colours=["red", "blue"])
    >>> for d in detections:
    ...     print(d.colour, d.cx, d.cy, d.confidence, d.depth_m)
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    results: list[Detection] = []

    for colour in colours:
        raw_mask  = _build_colour_mask(hsv, colour)
        excl_mask = _exclude_skin(hsv, raw_mask, frame_bgr) if colour == "red" else raw_mask
        clean     = _clean_mask(excl_mask)

        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            conf = _score_contour(cnt)
            if conf < DETECTION_CONFIDENCE_MIN:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            cx = x + w // 2
            cy = y + h // 2

            results.append(Detection(
                colour=colour,
                cx=cx, cy=cy,
                area=float(cv2.contourArea(cnt)),
                bbox=(x, y, w, h),
                confidence=conf,
                depth_m=None,         # filled in by caller once disparity is available
                contour=cnt,
            ))

    # Sort best confidence first
    results.sort(key=lambda d: d.confidence, reverse=True)
    return results


def enrich_with_depth(
    detections: list[Detection],
    disparity_map: np.ndarray,
    camera,                        # ZEDMiniCamera instance
) -> list[Detection]:
    """
    Add metric depth to each Detection by querying the disparity map.

    Mutates the ``depth_m`` field in-place and returns the same list.

    Parameters
    ----------
    detections : list of Detection
        Output of ``detect_objects()``.
    disparity_map : ndarray of shape (H, W), dtype float32
        Disparity map from ``ZEDMiniCamera.get_frames()``.
    camera : ZEDMiniCamera
        Used to call ``pixel_to_3d_m()``.

    Returns
    -------
    list of Detection
        Same list, each item's ``depth_m`` field now set (or None if depth
        is unavailable at that pixel).
    """
    for det in detections:
        pos = camera.pixel_to_3d_m(disparity_map, det.cx, det.cy)
        if pos and pos[2] > 0.02:   # sanity: must be farther than 2 cm
            det.depth_m = pos[2]
    return detections


def draw_detections(
    display: np.ndarray,
    detections: list[Detection],
) -> np.ndarray:
    """
    Render bounding boxes, colour labels, depth, and confidence onto a frame.

    Parameters
    ----------
    display : ndarray of shape (H, W, 3), dtype uint8
        BGR image to annotate (a copy is NOT made; modifies in-place).
    detections : list of Detection
        Validated detections, ideally already enriched with ``enrich_with_depth()``.

    Returns
    -------
    ndarray
        The annotated ``display`` array (same object, for chaining).

    Notes
    -----
    Each detected block gets:
      • Coloured bounding rectangle
      • Centre-point dot
      • Depth in cm above the box (or "no depth" if unavailable)
      • Confidence percentage below the depth label
      • Colour label at the top-left corner of the box
    """
    for det in detections:
        x, y, w, h = det.bbox
        draw_colour = _DRAW_COLOURS.get(det.colour, COLOUR_BLOCK_BOX)

        if det.depth_m is not None:
            box_colour = draw_colour
            depth_label = f"{det.depth_m * 100:.0f} cm"
        else:
            box_colour = COLOUR_BLOCK_NO_DEP
            depth_label = "no depth"

        # Bounding box
        cv2.rectangle(display, (x, y), (x + w, y + h), box_colour, 2)
        # Centre dot
        cv2.circle(display, (det.cx, det.cy), 5, box_colour, -1)

        # Depth label (above box)
        label_y = max(y - 8, 14)
        cv2.putText(display, depth_label,
                    (x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_colour, 2)

        # Confidence + colour label (below depth label, or inside box if close to top)
        conf_label = f"{det.colour}  {det.confidence * 100:.0f}%"
        cv2.putText(display, conf_label,
                    (x, label_y - 18 if label_y > 30 else y + h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_colour, 1)

    return display


def draw_depth_scale_bar(
    display: np.ndarray,
    min_m: float = 0.10,
    max_m: float = 1.00,
    bar_width: int = 20,
) -> np.ndarray:
    """
    Render a vertical depth-scale colour bar on the right edge of the display.

    The bar uses the TURBO colourmap: warm colours (red/yellow) = close,
    cool colours (blue/violet) = far.  A numeric scale is printed alongside.

    Parameters
    ----------
    display : ndarray of shape (H, W, 3)
        BGR display image (modified in-place).
    min_m : float
        Minimum depth labelled on the scale (metres).
    max_m : float
        Maximum depth labelled on the scale (metres).
    bar_width : int
        Width of the colour bar strip in pixels (default 20).

    Returns
    -------
    ndarray
        The annotated display (same object).
    """
    h, w = display.shape[:2]
    bar_x = w - bar_width - 5    # 5 px right margin

    # Draw gradient strip
    for row in range(h):
        t = 1.0 - row / max(h - 1, 1)     # 1 = top (near), 0 = bottom (far)
        val = int(t * 255)
        colour_map = cv2.applyColorMap(np.array([[val]], dtype=np.uint8), cv2.COLORMAP_TURBO)
        bgr = tuple(int(c) for c in colour_map[0, 0])
        cv2.line(display, (bar_x, row), (bar_x + bar_width, row), bgr, 1)

    # Distance labels
    for depth_m in [min_m, (min_m + max_m) / 2, max_m]:
        t   = 1.0 - (depth_m - min_m) / max(max_m - min_m, 0.001)
        row = int(t * (h - 1))
        cv2.putText(display, f"{depth_m:.2f}m",
                    (bar_x - 48, max(row + 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    cv2.putText(display, "DEPTH",
                (bar_x - 4, h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    return display
