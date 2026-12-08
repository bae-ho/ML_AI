"""C-2: illumination-aware threshold map (under-the-spotlight).

Lighting is estimated from the image alone (no lighting labels):
  L(x)  = Gaussian low-pass of log luminance on the evaluation grid (input // 4),
          sigma = short side / 16 grid pixels.
Reference (per category, from TRAIN good images = regular lighting only):
  mu(x) = mean of L over train images,  q(x) = per-pixel 95th percentile of |L - mu| over train images.
Lighting deviation:
  D(x)  = max(0, |L(x) - mu(x)| - q(x))     (~0 for lighting seen in training)
Threshold map t(x) = thr * (1 + beta * D(x)), implemented equivalently on the anomaly map:
  A'(x) = A(x) / (1 + beta * D(x));  binary = upstream post-processing(A', thr);  image score = max A'.
beta is fitted per category on validation good images + synthetic lighting variants (scripts/c2_fit_beta.py).
"""
import cv2
import numpy as np

LOWPASS_FRAC = 1 / 16
REF_PERCENTILE = 95
BETA_GRID = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]


def log_lowpass(rgb01: np.ndarray, grid_shape) -> np.ndarray:
    """rgb01: (H, W, 3) float in [0, 1] -> (h, w) float32 low-pass log luminance on the grid."""
    gray = rgb01.mean(axis=2).astype(np.float32)
    gray = cv2.resize(gray, (grid_shape[1], grid_shape[0]), interpolation=cv2.INTER_AREA)
    sigma = min(grid_shape) * LOWPASS_FRAC
    return cv2.GaussianBlur(np.log(gray + 1 / 255), (0, 0), sigma)


def deviation(L: np.ndarray, mu: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.abs(L - mu) - q).astype(np.float32)


def adjust(anomaly_map: np.ndarray, D: np.ndarray, beta: float) -> np.ndarray:
    return (anomaly_map.astype(np.float32) / (1.0 + beta * D)).astype(np.float32)


def read_rgb01(path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return bgr[:, :, ::-1].astype(np.float32) / 255.0
