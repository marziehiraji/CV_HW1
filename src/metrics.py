"""
metrics.py
----------
Quantitative evaluation metrics. All functions take two BGR uint8 images
of identical shape and return a single float.

Metrics implemented
-------------------
* ``psnr``      : Peak Signal-to-Noise Ratio (mandatory metric).
                  Computed on the BGR image directly using the standard
                  definition
                      PSNR = 10 * log10( MAX^2 / MSE),   MAX = 255
                  Returns +inf when MSE == 0 (images identical).
* ``mse``       : Mean Squared Error.
* ``mae``       : Mean Absolute Error.
* ``ssim``      : Structural Similarity Index (additional metric of
                  choice). Implemented with scikit-image
                  ``structural_similarity`` because the homework allows
                  "an SSIM library such as scikit-image". Computed on
                  the luminance channel (BGR2GRAY) with
                  ``data_range=255``, channel_axis=None, which is the
                  standard colour-image SSIM convention used in the
                  literature when reporting a single scalar.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity as _sk_ssim


def _check_pair(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.dtype != b.dtype:
        raise ValueError(f"dtype mismatch: {a.dtype} vs {b.dtype}")


# ---------------------------------------------------------------------------
# Mandatory metric: PSNR
# ---------------------------------------------------------------------------
def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio between two uint8 images (in dB)."""
    _check_pair(reference, test)
    ref = reference.astype(np.float64)
    tst = test.astype(np.float64)
    mse = float(np.mean((ref - tst) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10((255.0 ** 2) / mse)


# ---------------------------------------------------------------------------
# Additional metric #1: MSE
# ---------------------------------------------------------------------------
def mse(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean Squared Error between two uint8 images."""
    _check_pair(reference, test)
    ref = reference.astype(np.float64)
    tst = test.astype(np.float64)
    return float(np.mean((ref - tst) ** 2))


# ---------------------------------------------------------------------------
# Additional metric #2: MAE
# ---------------------------------------------------------------------------
def mae(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean Absolute Error between two uint8 images."""
    _check_pair(reference, test)
    ref = reference.astype(np.float64)
    tst = test.astype(np.float64)
    return float(np.mean(np.abs(ref - tst)))


# ---------------------------------------------------------------------------
# Additional metric #3 (the one we report in the table): SSIM
# ---------------------------------------------------------------------------
def ssim(reference: np.ndarray, test: np.ndarray) -> float:
    """Structural Similarity Index between two BGR uint8 images.

    Following the common practice for colour-image SSIM reporting, the
    metric is computed on the luminance (grayscale) version of the
    images. This yields a single scalar in [-1, 1] (1 = identical)
    that is comparable across the four methods.
    """
    _check_pair(reference, test)
    if reference.ndim == 3 and reference.shape[2] == 3:
        ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        tst = cv2.cvtColor(test,       cv2.COLOR_BGR2GRAY)
    else:
        ref = reference
        tst = test
    return float(_sk_ssim(ref, tst, data_range=255))


# ---------------------------------------------------------------------------
# Registry used by run_pipeline.py
# ---------------------------------------------------------------------------
# (column name, callable)
METRICS = [
    ("PSNR_dB", psnr),
    ("SSIM",    ssim),
    ("MSE",     mse),
    ("MAE",     mae),
]
