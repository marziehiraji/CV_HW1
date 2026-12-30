"""
degradation.py
---------------
Synthetic degradation used to obtain reproducible "degraded" versions
of the original images.

The degradation is a two-step process applied per colour image:

  1. Contrast reduction: rescale the intensity in the sRGB [0, 255]
     space towards the mid-grey value 128. The contrast factor
     ``c in [0, 1]`` controls how much the dynamic range is shrunk:

         I_degraded = 128 + c * (I - 128)

     With c = 0.55 the per-channel standard deviation is roughly halved,
     which produces a visibly washed-out, low-contrast image while
     preserving the overall chromatic content.

  2. Additive Gaussian noise: a small amount of zero-mean Gaussian
     noise with standard deviation ``sigma`` (in grey levels) is added
     to every channel independently:

         I_final = clip(I_degraded + N(0, sigma))

All randomness is seeded with a fixed ``SEED`` so the degradation is
fully reproducible from the originals, as required by the homework's
"Minimum reproducibility requirements".

Parameters (also documented in the README):
  * CONTRAST_FACTOR = 0.55   # multiplicative contrast scaling
  * NOISE_SIGMA     = 12     # Gaussian noise std-dev (grey levels, uint8)
  * SEED            = 42     # global RNG seed
"""

from __future__ import annotations

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Reproducible degradation parameters (fixed for all images / experiments)
# ---------------------------------------------------------------------------
SEED: int = 42
CONTRAST_FACTOR: float = 0.55   # 1.0 = no change, 0.0 = flat grey image
NOISE_SIGMA: float = 12.0       # in grey-level units on an 8-bit scale


def degrade(image: np.ndarray,
            contrast_factor: float = CONTRAST_FACTOR,
            noise_sigma: float = NOISE_SIGMA,
            seed: int = SEED) -> np.ndarray:
    """Apply contrast reduction + Gaussian noise to an 8-bit BGR image.

    Parameters
    ----------
    image : np.ndarray
        Input 8-bit image, either BGR (HxWx3) or grayscale (HxW).
    contrast_factor : float
        Multiplicative scaling applied around 128. Must be in [0, 1].
    noise_sigma : float
        Standard deviation of the additive Gaussian noise, expressed in
        grey-level units of the 8-bit output.
    seed : int
        Seed for the global numpy Generator used for the noise.

    Returns
    -------
    np.ndarray
        Degraded 8-bit image of the same shape and dtype as ``image``.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image.dtype}")

    rng = np.random.default_rng(seed)

    # Step 1: contrast reduction around the mid-grey value 128.
    # Working in float32 first to avoid rounding artefacts.
    img_f = image.astype(np.float32)
    contrasted = 128.0 + contrast_factor * (img_f - 128.0)

    # Step 2: additive zero-mean Gaussian noise (per-channel independent).
    noise = rng.normal(loc=0.0, scale=noise_sigma, size=image.shape).astype(np.float32)
    degraded = contrasted + noise

    # Clip to valid range and cast back to uint8.
    return np.clip(degraded, 0, 255).astype(np.uint8)


def describe() -> str:
    """Return a human-readable description of the current parameters."""
    return (f"Contrast factor={CONTRAST_FACTOR}, "
            f"Gaussian noise sigma={NOISE_SIGMA} (grey levels), "
            f"seed={SEED}")


# ---------------------------------------------------------------------------
# Convenience CLI: degrade every image in data/original into data/degraded.
# ---------------------------------------------------------------------------
def main() -> None:
    """Degrade every PNG in data/original into data/degraded."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    in_dir = root / "data" / "original"
    out_dir = root / "data" / "degraded"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Degradation parameters: {describe()}")
    for p in sorted(in_dir.glob("*.png")):
        bgr = cv2.imread(str(p))
        if bgr is None:
            print(f"  ! could not read {p.name}")
            continue
        deg = degrade(bgr)
        cv2.imwrite(str(out_dir / p.name), deg)

        # Sanity metrics on the degraded image vs. the original.
        gray_o = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_d = cv2.cvtColor(deg, cv2.COLOR_BGR2GRAY)
        print(f"  {p.name:14s}  gray_std {gray_o.std():5.2f} -> {gray_d.std():5.2f}, "
              f"mean {gray_o.mean():6.2f} -> {gray_d.mean():6.2f}")
    print(f"Done. Degraded images saved to {out_dir}")


if __name__ == "__main__":
    main()
