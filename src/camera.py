"""
camera.py — ZED Mini stereo camera interface (no ZED SDK required).

The ZED Mini is opened as a plain USB UVC device via OpenCV.  The camera
outputs both eyes side-by-side in a single wide frame which we split and
process here.

Classes
-------
ZEDMiniCamera
    Opens the camera, splits frames, computes disparity, and exposes 3-D
    back-projection utilities.
"""

from __future__ import annotations

import numpy as np
import cv2

from config import (
    ZED_CAMERA_INDEX, ZED_WIDTH, ZED_HEIGHT, ZED_FPS,
    FX, FY, CX, CY, BASELINE_M,
    STEREO_MIN_DISP, STEREO_NUM_DISP, STEREO_BLOCK_SIZE,
    WLS_LAMBDA, WLS_SIGMA,
)


class ZEDMiniCamera:
    """
    Thin wrapper around OpenCV VideoCapture for the ZED Mini stereo camera.

    The ZED Mini presents as a single USB UVC device whose raw frame contains
    the left and right eye images placed side-by-side.  This class splits that
    combined frame, computes a depth map via StereoSGBM + optional WLS filter,
    and provides pixel-to-3D back-projection.

    Parameters
    ----------
    index : int
        OpenCV camera index (default: ZED_CAMERA_INDEX from config).
    use_wls : bool
        Enable WLS disparity post-filter for smoother depth maps (default True).
        Adds ~5 ms per frame on a modern CPU.

    Raises
    ------
    RuntimeError
        If the camera cannot be opened at the given index.

    Example
    -------
    >>> cam = ZEDMiniCamera(index=0)
    >>> left, right, disp = cam.get_frames()
    >>> pos = cam.pixel_to_3d_m(disp, cx=320, cy=180)
    >>> cam.release()
    """

    def __init__(self, index: int = ZED_CAMERA_INDEX, use_wls: bool = False):
        self.use_wls = use_wls
        self.cap = cv2.VideoCapture(index)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera at index {index}.\n"
                "Tips:\n"
                "  • Try indices 1, 2 if 0 doesn't work.\n"
                "  • macOS: System Preferences → Security & Privacy → Camera.\n"
                "  • Run: python -c \"import cv2; "
                "[print(i) for i in range(5) if cv2.VideoCapture(i).isOpened()]\""
            )

        # Request ZED native resolution; the camera may honour a subset.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  ZED_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ZED_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS,          ZED_FPS)

        actual_w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[Camera] ZED Mini opened at {actual_w}×{actual_h} @ {actual_fps:.0f} fps")

        # Each eye occupies the left or right half of the combined frame.
        self.half_w = actual_w // 2
        self.frame_h = actual_h

        # Primary stereo matcher (StereoSGBM).
        self._left_matcher = cv2.StereoSGBM_create(
            minDisparity  = STEREO_MIN_DISP,
            numDisparities= STEREO_NUM_DISP,
            blockSize     = STEREO_BLOCK_SIZE,
            P1 = 8  * 3 * STEREO_BLOCK_SIZE ** 2,
            P2 = 48 * 3 * STEREO_BLOCK_SIZE ** 2,   # was 32, increase for smooth surfaces
            disp12MaxDiff = 2,          # was 1; more tolerant of curved edges
            uniquenessRatio  = 15,      # was 10; rejects ambiguous matches
            speckleWindowSize= 150,     # was 100
            speckleRange  = 2,          # CRITICAL FIX: was 32 — high value merges depth planes
            preFilterCap  = 63,
            mode = cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

        # Right matcher for WLS (mirror of left).
        if use_wls:
            self._right_matcher = cv2.ximgproc.createRightMatcher(self._left_matcher)
            self._wls_filter    = cv2.ximgproc.createDisparityWLSFilter(self._left_matcher)
            self._wls_filter.setLambda(WLS_LAMBDA)
            self._wls_filter.setSigmaColor(WLS_SIGMA)
        else:
            self._right_matcher = None
            self._wls_filter    = None

    # ------------------------------------------------------------------
    def get_frames(self) -> tuple[np.ndarray | None,
                                   np.ndarray | None,
                                   np.ndarray | None]:
        """
        Capture and return the current stereo frame pair plus disparity map.

        Reads one frame from the camera, splits it into left and right BGR
        images, computes the disparity map, and returns all three.

        Returns
        -------
        left_bgr : ndarray of shape (H, W//2, 3) or None
            Left eye colour image in BGR order.
        right_bgr : ndarray of shape (H, W//2, 3) or None
            Right eye colour image in BGR order.
        disparity : ndarray of shape (H, W//2), dtype float32, or None
            Disparity map in pixels (fixed-point / 16 already applied).
            Pixel value `d` maps to depth: ``depth_m = FX * BASELINE_M / d``.
            Invalid pixels are zero or negative.

        Notes
        -----
        Returns ``(None, None, None)`` on read failure (e.g. USB disconnect).
        """
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None, None, None

        left  = frame[:, :self.half_w]
        right = frame[:, self.half_w:]

        left_gray  = cv2.cvtColor(left,  cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

        if self.use_wls and self._right_matcher is not None:
            disp_left  = self._left_matcher.compute(left_gray, right_gray)
            disp_right = self._right_matcher.compute(right_gray, left_gray)
            disp_raw   = self._wls_filter.filter(
                disp_left, left_gray, disparity_map_right=disp_right
            )
        else:
            disp_raw = self._left_matcher.compute(left_gray, right_gray)

        # StereoSGBM returns fixed-point with scale factor 16.
        disparity = disp_raw.astype(np.float32) / 16.0

        return left, right, disparity

    # ------------------------------------------------------------------
    def disparity_to_depth_m(self, disparity_pixels: float) -> float | None:
        """
        Convert a single disparity value to metric depth.

        Uses the standard stereo formula:
            depth = (focal_length_px × baseline_m) / disparity_px

        Parameters
        ----------
        disparity_pixels : float
            Disparity in pixels (must be > 0).

        Returns
        -------
        float
            Depth in metres.
        None
            If disparity_pixels ≤ 0 (invalid measurement).
        """
        if disparity_pixels <= 0:
            return None
        return (FX * BASELINE_M) / disparity_pixels

    # ------------------------------------------------------------------
    def pixel_to_3d_m(
        self,
        disparity_map: np.ndarray,
        px: int,
        py: int,
        kernel: int = 7,
    ) -> tuple[float, float, float] | None:
        """
        Back-project a left-image pixel to metric 3-D camera coordinates.

        Extracts a ``kernel × kernel`` patch around ``(px, py)`` from the
        disparity map, takes the median of valid (> 1 px) disparities to
        reduce noise, then applies the standard pinhole back-projection
        equations.

        Parameters
        ----------
        disparity_map : ndarray of shape (H, W), dtype float32
            Disparity map as returned by ``get_frames()``.
        px : int
            Column (x) coordinate in the LEFT image.
        py : int
            Row (y) coordinate in the LEFT image.
        kernel : int
            Half-patch size for median noise reduction (default 7 → 7×7 patch).

        Returns
        -------
        (x_m, y_m, z_m) : tuple of float
            3-D position in the camera coordinate frame (metres):
                • x_m — positive to the right of the camera
                • y_m — positive downward (camera convention)
                • z_m — positive toward the scene (depth)
        None
            If no valid disparity is found in the patch.

        Notes
        -----
        Camera coordinates use the standard OpenCV convention (X right, Y down,
        Z forward).  Use ``kinematics.cam_to_arm()`` to convert to arm frame.
        """
        h, w = disparity_map.shape
        x0 = max(0, px - kernel // 2)
        y0 = max(0, py - kernel // 2)
        x1 = min(w, px + kernel // 2 + 1)
        y1 = min(h, py + kernel // 2 + 1)

        patch = disparity_map[y0:y1, x0:x1]
        valid = patch[patch > 1.0]   # drop invalid / near-zero disparities

        if valid.size < 4:
            return None
        # Reject if disparity variance is high (centroid is on a depth edge)
        if float(np.std(valid)) > 3.0:
            return None

        d = float(np.median(valid))
        z = self.disparity_to_depth_m(d)
        if z is None:
            return None

        x = (px - CX) * z / FX
        y = (py - CY) * z / FY
        return (x, y, z)

    # ------------------------------------------------------------------
    def build_depth_colormap(
        self,
        disparity: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_TURBO,
    ) -> np.ndarray:
        """
        Convert a disparity map to a false-colour depth image for display.

        Parameters
        ----------
        disparity : ndarray of shape (H, W), dtype float32
        alpha : float
            Blend factor when overlaying onto a BGR image (0 = full overlay,
            1 = no overlay).  Used externally with ``cv2.addWeighted``.
        colormap : int
            OpenCV colourmap constant (default COLORMAP_TURBO — blue=far,
            red=near which is intuitive for depth).

        Returns
        -------
        ndarray of shape (H, W, 3), dtype uint8
            Coloured depth image, ready for display or blending.
        """
        clipped = np.clip(disparity, 0, STEREO_NUM_DISP)
        norm    = cv2.normalize(clipped, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        return cv2.applyColorMap(norm, colormap)

    # ------------------------------------------------------------------
    def release(self) -> None:
        """Release the underlying VideoCapture object and free camera resources."""
        self.cap.release()
