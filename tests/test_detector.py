"""
tests/test_detector.py — Unit tests for the object detector.

Tests the colour masking, shape validation, and confidence scoring
without requiring a camera or Arduino.

Run with:
    python -m pytest tests/ -v
    python tests/test_detector.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import cv2
import unittest

from detector import (
    detect_objects, _score_contour, _build_colour_mask, _exclude_skin,
    Detection, draw_detections, draw_depth_scale_bar,
)


# ---------------------------------------------------------------------------
# Synthetic image helpers
# ---------------------------------------------------------------------------

def make_red_block_image(
    img_size=(480, 640),
    block_rect=(200, 150, 100, 100),   # x, y, w, h
    saturation=200,
    value=200,
) -> np.ndarray:
    """Create a BGR test image with a vivid red rectangle on grey background."""
    img = np.full((*img_size, 3), 128, dtype=np.uint8)
    x, y, w, h = block_rect
    # Pure red in BGR is (0, 0, 255) — but let's use a more realistic painted-red
    # H=5 (low red), S=saturation, V=value in HSV
    hsv_colour = np.array([[[5, saturation, value]]], dtype=np.uint8)
    bgr_colour = cv2.cvtColor(hsv_colour, cv2.COLOR_HSV2BGR)[0, 0]
    img[y:y+h, x:x+w] = bgr_colour
    return img


def make_skin_tone_image(
    img_size=(480, 640),
    face_rect=(200, 150, 120, 150),    # wider face shape
) -> np.ndarray:
    """Create a BGR image with a skin-toned oval (simulating a face)."""
    img = np.full((*img_size, 3), 128, dtype=np.uint8)
    x, y, w, h = face_rect
    # Skin tone: H=10, S=100, V=180 (should be REJECTED by S_min=150)
    hsv_skin = np.array([[[10, 100, 180]]], dtype=np.uint8)
    bgr_skin = cv2.cvtColor(hsv_skin, cv2.COLOR_HSV2BGR)[0, 0]
    # Draw as ellipse to simulate face shape
    cx, cy = x + w // 2, y + h // 2
    cv2.ellipse(img, (cx, cy), (w//2, h//2), 0, 0, 360, tuple(map(int, bgr_skin)), -1)
    return img


def make_rect_contour(x, y, w, h) -> np.ndarray:
    """Return a synthetic rectangular contour."""
    return np.array([[[x, y]], [[x+w, y]], [[x+w, y+h]], [[x, y+h]]], dtype=np.int32)


def make_circle_contour(cx, cy, r, n=64) -> np.ndarray:
    """Return a synthetic circular contour (simulates face/circular object)."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.array([[[int(cx + r * np.cos(a)), int(cy + r * np.sin(a))]]
                    for a in angles], dtype=np.int32)
    return pts


# ---------------------------------------------------------------------------
# Tests: colour masking
# ---------------------------------------------------------------------------

class TestColourMask(unittest.TestCase):

    def test_vivid_red_detected(self):
        """A vivid red block (S=200) must produce a non-zero mask."""
        img = make_red_block_image(saturation=200)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = _build_colour_mask(hsv, "red")
        self.assertGreater(mask.sum(), 0, "Expected non-zero mask for vivid red")

    def test_low_saturation_red_blocked(self):
        """A low-saturation red (S=100, skin-like) should produce zero mask with S_min=150."""
        img = make_red_block_image(saturation=100)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = _build_colour_mask(hsv, "red")
        self.assertEqual(mask.sum(), 0,
            "Low-saturation red (skin-like) should not pass S_min=150 threshold")

    def test_skin_excluded_from_red(self):
        """Skin-tone region must be removed by _exclude_skin()."""
        img = make_skin_tone_image()
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # Build a permissive mask (lower S threshold temporarily)
        # Then apply skin exclusion
        mask_all = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([30, 255, 255]))
        mask_excl = _exclude_skin(hsv, mask_all)
        # Skin region should be substantially reduced
        reduction = 1.0 - (mask_excl.sum() / max(mask_all.sum(), 1))
        self.assertGreater(reduction, 0.3,
            f"Expected >30% reduction after skin exclusion, got {reduction:.1%}")

    def test_unknown_colour_raises(self):
        """Unknown colour name must raise ValueError."""
        img = make_red_block_image()
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        with self.assertRaises(ValueError):
            _build_colour_mask(hsv, "purple")


# ---------------------------------------------------------------------------
# Tests: shape scoring
# ---------------------------------------------------------------------------

class TestScoreContour(unittest.TestCase):

    def test_rectangle_scores_high(self):
        """A clean rectangle must score above DETECTION_CONFIDENCE_MIN."""
        cnt = make_rect_contour(100, 100, 60, 60)
        score = _score_contour(cnt)
        self.assertGreaterEqual(score, 0.60,
            f"Rectangle scored only {score:.2f}; expected ≥ 0.60")

    def test_circle_scores_lower_than_rectangle(self):
        """
        A smooth perfect circle should score LOWER than a clean rectangle.

        Note: a mathematical circle can pass all geometric gates because:
          - Solidity ≈ π/4 ≈ 0.785  (≥ SOLIDITY_MIN 0.72)
          - Convexity ≈ 1.0          (≥ CONVEXITY_MIN 0.80)
          - Corners: approxPolyDP on 64 smooth pts gives ~6-8 (within [4,8])

        In practice, REAL face contours are not smooth circles — they have
        hair, chins, and shoulders that add irregular corners (typically 10-20+),
        causing them to FAIL the corner gate.  The primary face-rejection
        mechanism is the S_MIN=150 saturation threshold, not shape alone.
        This test verifies the relative ordering: rectangle > circle.
        """
        rect_cnt = make_rect_contour(100, 100, 60, 60)
        circ_cnt = make_circle_contour(200, 200, 40)
        rect_score = _score_contour(rect_cnt)
        circ_score = _score_contour(circ_cnt)
        self.assertGreater(rect_score, circ_score,
            f"Rectangle ({rect_score:.2f}) should score higher than circle ({circ_score:.2f})")

    def test_too_small_area_scores_zero(self):
        """Contour with area < MIN_BLOB_AREA (600 px²) must score 0."""
        cnt = make_rect_contour(100, 100, 10, 10)   # area = 100 px²
        score = _score_contour(cnt)
        self.assertEqual(score, 0.0)

    def test_too_large_area_scores_zero(self):
        """Contour with area > MAX_BLOB_AREA (60 000 px²) must score 0."""
        cnt = make_rect_contour(0, 0, 300, 300)   # area = 90 000 px²
        score = _score_contour(cnt)
        self.assertEqual(score, 0.0)

    def test_wide_rectangle_aspect_gate(self):
        """Very wide rectangle (w/h > ASPECT_RATIO_MAX=3.2) must score 0."""
        cnt = make_rect_contour(100, 100, 200, 30)   # aspect = 6.67
        score = _score_contour(cnt)
        self.assertEqual(score, 0.0)

    def test_score_in_unit_range(self):
        """Score must always be in [0, 1]."""
        for w, h in [(30, 30), (50, 40), (80, 60), (100, 100)]:
            cnt = make_rect_contour(50, 50, w, h)
            score = _score_contour(cnt)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)


# ---------------------------------------------------------------------------
# Tests: full pipeline (detect_objects)
# ---------------------------------------------------------------------------

class TestDetectObjects(unittest.TestCase):

    def test_detects_vivid_red_block(self):
        """detect_objects() must return at least one detection for a vivid red block."""
        img = make_red_block_image(
            block_rect=(200, 150, 80, 80),
            saturation=210, value=200,
        )
        detections = detect_objects(img, colours=["red"])
        self.assertGreater(len(detections), 0,
            "Expected at least one detection for a vivid red block")

    def test_does_not_detect_skin_tone(self):
        """detect_objects() must NOT detect skin-tone oval as a red block."""
        img = make_skin_tone_image(face_rect=(200, 150, 120, 150))
        detections = detect_objects(img, colours=["red"])
        self.assertEqual(len(detections), 0,
            f"Expected 0 detections for skin tone, got {len(detections)}")

    def test_returns_sorted_by_confidence(self):
        """Returned list must be sorted by confidence descending."""
        img = make_red_block_image(saturation=210)
        detections = detect_objects(img, colours=["red"])
        for i in range(len(detections) - 1):
            self.assertGreaterEqual(
                detections[i].confidence, detections[i + 1].confidence,
                "Detections are not sorted by confidence"
            )

    def test_detection_fields_populated(self):
        """Each Detection must have valid cx, cy, area, bbox, confidence."""
        img = make_red_block_image(saturation=210)
        detections = detect_objects(img, colours=["red"])
        if detections:
            d = detections[0]
            self.assertEqual(d.colour, "red")
            self.assertGreater(d.cx, 0)
            self.assertGreater(d.cy, 0)
            self.assertGreater(d.area, 0)
            self.assertEqual(len(d.bbox), 4)
            self.assertGreater(d.confidence, 0.0)
            self.assertIsNone(d.depth_m)   # depth not set until enrich_with_depth()

    def test_grey_background_not_detected(self):
        """A uniform grey image should produce no detections."""
        img = np.full((480, 640, 3), 128, dtype=np.uint8)
        detections = detect_objects(img, colours=["red"])
        self.assertEqual(len(detections), 0)


# ---------------------------------------------------------------------------
# Tests: drawing functions
# ---------------------------------------------------------------------------

class TestDrawFunctions(unittest.TestCase):

    def test_draw_detections_returns_image(self):
        """draw_detections() must return an ndarray of the same shape."""
        img = make_red_block_image(saturation=210)
        detections = detect_objects(img, colours=["red"])
        result = draw_detections(img.copy(), detections)
        self.assertEqual(result.shape, img.shape)

    def test_draw_depth_scale_bar_returns_image(self):
        """draw_depth_scale_bar() must return an ndarray of the same shape."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        result = draw_depth_scale_bar(img)
        self.assertEqual(result.shape, img.shape)

    def test_draw_with_depth_enriched(self):
        """draw_detections() should show depth label when depth_m is set."""
        img = make_red_block_image(saturation=210)
        detections = detect_objects(img, colours=["red"])
        if detections:
            detections[0].depth_m = 0.35   # manually set depth
        result = draw_detections(img.copy(), detections)
        # Just verify it doesn't crash and returns an image
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
