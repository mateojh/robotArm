# API Reference — `camera.py`

## Class `ZEDMiniCamera`

Opens the ZED Mini stereo camera as a plain USB UVC device (no ZED SDK).
Splits the side-by-side dual-eye frame, computes a depth map, and provides
pixel-to-3D back-projection.

---

### Constructor

```python
ZEDMiniCamera(index: int = ZED_CAMERA_INDEX, use_wls: bool = True)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `index` | `int` | `ZED_CAMERA_INDEX` (0) | OpenCV camera index |
| `use_wls` | `bool` | `True` | Enable WLS disparity post-filter (smoother depth, ~5 ms overhead) |

**Raises:** `RuntimeError` if camera cannot be opened.

**Side effects:** Prints confirmed resolution and fps to stdout.

---

### Methods

#### `get_frames()`

```python
def get_frames() -> tuple[ndarray | None, ndarray | None, ndarray | None]
```

Reads one frame, splits into left/right images, computes disparity map.

**Returns:**

| Element | Type | Description |
|---------|------|-------------|
| `left_bgr` | `ndarray (H, W/2, 3)` | Left eye BGR image |
| `right_bgr` | `ndarray (H, W/2, 3)` | Right eye BGR image |
| `disparity` | `ndarray (H, W/2) float32` | Disparity in pixels (0 = invalid) |

Returns `(None, None, None)` on read failure.

**Notes:**
- StereoSGBM fixed-point scale (×16) is already divided out.
- With `use_wls=True`, WLS filter runs on both left and right disparities.

---

#### `disparity_to_depth_m()`

```python
def disparity_to_depth_m(disparity_pixels: float) -> float | None
```

Converts a disparity value to metric depth using:
```
depth = (FX × BASELINE_M) / disparity_pixels
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `disparity_pixels` | `float` | Disparity in pixels (must be > 0) |

**Returns:** depth in metres, or `None` if `disparity_pixels ≤ 0`.

---

#### `pixel_to_3d_m()`

```python
def pixel_to_3d_m(
    disparity_map: ndarray,
    px: int,
    py: int,
    kernel: int = 7,
) -> tuple[float, float, float] | None
```

Back-projects a left-image pixel to 3-D camera-frame coordinates.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `disparity_map` | `ndarray (H,W) float32` | — | From `get_frames()` |
| `px` | `int` | — | Pixel column in left image |
| `py` | `int` | — | Pixel row in left image |
| `kernel` | `int` | `7` | Patch size for median noise reduction |

**Returns:** `(x_m, y_m, z_m)` in camera frame, or `None` if no valid disparity.

**Equations:**
```
z = (FX × BASELINE_M) / median_disparity
x = (px - CX) × z / FX
y = (py - CY) × z / FY
```

**Coordinate convention (camera frame):**
- `+X` → right
- `+Y` → down
- `+Z` → forward (depth)

---

#### `build_depth_colormap()`

```python
def build_depth_colormap(
    disparity: ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_TURBO,
) -> ndarray
```

Converts disparity map to a false-colour depth image for overlay on the display.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `disparity` | `ndarray (H,W) float32` | — | Raw disparity map |
| `alpha` | `float` | `0.5` | Blend alpha (for caller's `addWeighted`) |
| `colormap` | `int` | `COLORMAP_TURBO` | OpenCV colormap constant |

**Returns:** `ndarray (H, W, 3) uint8` — BGR coloured depth image.

**Colour scale:** warm (red/yellow) = near, cool (blue/violet) = far.

---

#### `release()`

```python
def release() -> None
```

Releases the `VideoCapture` object and frees camera resources. Always call on exit.

---

### Configuration Parameters (from `config.py`)

| Constant | Value | Description |
|----------|-------|-------------|
| `ZED_CAMERA_INDEX` | `0` | Default camera index |
| `ZED_WIDTH` | `2560` | Side-by-side frame width |
| `ZED_HEIGHT` | `720` | Frame height |
| `ZED_FPS` | `60` | Requested frame rate |
| `FX, FY` | `700.0` | Focal length in pixels (HD720) |
| `CX` | `ZED_WIDTH // 4` | Principal point x (left half centre) |
| `CY` | `ZED_HEIGHT // 2` | Principal point y |
| `BASELINE_M` | `0.063` | Stereo baseline (63 mm) |
| `STEREO_NUM_DISP` | `96` | StereoSGBM num disparities |
| `STEREO_BLOCK_SIZE` | `5` | StereoSGBM block size |
| `WLS_LAMBDA` | `8000.0` | WLS regularisation strength |
| `WLS_SIGMA` | `1.5` | WLS edge sensitivity |

---

### Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `RuntimeError: Could not open camera` | Wrong index | Try `--index 1` or `2` |
| Frame is black | macOS privacy setting | System Preferences → Camera |
| Depth all zeros | WLS needs `opencv-contrib-python` | `pip install opencv-contrib-python` |
| Camera opens at wrong resolution | ZED UVC fallback | Normal — split still works |
