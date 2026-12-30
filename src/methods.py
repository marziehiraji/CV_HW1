"""
methods.py
----------
Image enhancement methods implemented with OpenCV + NumPy only.

Every public function takes a BGR uint8 image and returns a BGR uint8
image of the same shape, so the methods can be plugged into the same
evaluation pipeline.

Methods implemented
-------------------
1. ``baseline``            : identity (returns the degraded image unchanged).
2. ``linear_stretch``      : linear contrast stretching, applied
                             per-channel with optional low/high percentile
                             clipping (1st / 99th by default).
3. ``histogram_equalize``  : histogram equalization applied to the L*
                             (luminance) channel of the CIE-Lab colour
                             space, leaving the chromatic channels a* and
                             b* untouched so the global colour balance is
                             approximately preserved.
4. ``gamma_correction``    : pixel-wise gamma mapping  I <- 255 * (I/255)^(1/g)
                             applied per-channel in sRGB space. Gamma < 1
                             brightens dark regions (and the noise in
                             them); gamma > 1 darkens bright regions.

Where relevant, parameters were chosen to be reasonable defaults that
work across all four test images so the comparison is performed under
identical conditions (a homework requirement: "keep the images and
degradations fixed when comparing methods").
"""

from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Helper: linear rescale of a single channel to [0, 255] using percentiles
# ---------------------------------------------------------------------------
def _rescale_channel(chan: np.ndarray,
                     low_pct: float,
                     high_pct: float) -> np.ndarray:
    """Linearly stretch a uint8 single-channel image to [0, 255].

    Uses the ``low_pct`` and ``high_pct`` percentiles as the new min/max
    to be robust against a handful of saturated/outlier pixels (which
    are very common after the synthetic noise has been added). Values
    below / above the percentiles are clipped.
    """
    chan_f = chan.astype(np.float32)
    lo = float(np.percentile(chan_f, low_pct))
    hi = float(np.percentile(chan_f, high_pct))
    if hi - lo < 1e-3:
        # Degenerate case: channel is essentially flat.
        return chan.copy()
    stretched = 255.0 * (chan_f - lo) / (hi - lo)
    return np.clip(stretched, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Method 1: baseline (no processing)
# ---------------------------------------------------------------------------
def baseline(image: np.ndarray) -> np.ndarray:
    """Return the input image unchanged (the 'do nothing' baseline)."""
    return image.copy()


# ---------------------------------------------------------------------------
# Method 2: linear contrast stretching
# ---------------------------------------------------------------------------
def linear_stretch(image: np.ndarray,
                   low_pct: float = 1.0,
                   high_pct: float = 99.0) -> np.ndarray:
    """Per-channel linear contrast stretching.

    Each BGR channel is independently rescaled so that its 1st / 99th
    percentiles map to 0 / 255 respectively. Outliers are clipped.

    Operating per-channel (rather than on a single luminance value)
    has the advantage that the dynamic range of every colour band is
    maximised independently. The drawback is a possible colour shift:
    if one channel is stretched more aggressively than the others, the
    average colour of the image is no longer preserved. We document
    this trade-off in the report.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("linear_stretch expects a BGR image")
    out = np.empty_like(image)
    for c in range(3):
        out[:, :, c] = _rescale_channel(image[:, :, c], low_pct, high_pct)
    return out


# ---------------------------------------------------------------------------
# Method 3: histogram equalization on the L* channel of CIE-Lab
# ---------------------------------------------------------------------------
def histogram_equalize(image: np.ndarray) -> np.ndarray:
    """Histogram equalization applied to the L* (luminance) channel of Lab.

    Pipeline:
      1. Convert BGR -> Lab (the L* channel encodes luminance and is
         approximately perceptually linear).
      2. Equalize the histogram of L* using OpenCV's ``equalizeHist``
         (global histogram equalization on an 8-bit single channel).
      3. Keep the a* and b* chromatic channels unchanged.
      4. Convert Lab -> BGR.

    Working on L* only (instead of equalising every channel
    independently) preserves the global chromatic content much better
    than per-channel HE, but two artefacts remain and are reported:

      * colours can still shift slightly because L* is rescaled
        non-linearly while a* and b* are not;
      * histogram equalisation flattens the brightness histogram, which
        amplifies the visibility of the additive Gaussian noise in
        near-constant regions.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("histogram_equalize expects a BGR image")

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_eq = cv2.equalizeHist(l)
    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Method 4 (additional method): gamma correction
# ---------------------------------------------------------------------------
def gamma_correction(image: np.ndarray, gamma: float = 1.6) -> np.ndarray:
    """Apply per-channel gamma correction in sRGB space.

        I_out = 255 * (I_in / 255) ** (1 / gamma)

    With gamma = 1.6 the exponent is 1/1.6 ≈ 0.625, which lifts dark
    regions (where most of the detail was lost after contrast
    reduction) while leaving bright regions nearly untouched. Because
    the mapping is monotonic and applied identically to all three
    channels, the average colour of the image is preserved much better
    than with per-channel linear stretching.

    Gamma correction is chosen as the fourth method because it is the
    natural inverse of the multiplicative contrast reduction used in
    ``degradation.py``: a multiplicative shrink towards 128 followed by
    a power-law brightening targets exactly the lost detail in the
    shadows without the histogram-flattening artefacts of HE.

    A drawback (discussed in the report) is that any Gaussian noise
    present in the dark regions is also amplified by the non-linear
    lift.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("gamma_correction expects a BGR image")
    if gamma <= 0:
        raise ValueError("gamma must be > 0")

    table = (255.0 * (np.arange(256, dtype=np.float32) / 255.0) ** (1.0 / gamma))
    table = np.clip(table, 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


# ---------------------------------------------------------------------------
# Registry used by run_pipeline.py
# ---------------------------------------------------------------------------
# (display name, callable, short parameter description for the report)
METHODS = [
    ("baseline",          baseline,             "no processing"),
    ("linear_stretch",    linear_stretch,       "per-channel, 1%-99% percentiles"),
    ("histogram_equalize", histogram_equalize,  "Lab L* channel, cv2.equalizeHist"),
    ("gamma_correction",  gamma_correction,     "gamma=1.6, per-channel LUT"),
]
