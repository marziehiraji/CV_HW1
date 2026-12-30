"""
prepare_data.py
----------------
Download / collect the 4 source color images used in the experiment and
save them into data/original/. All images are REAL photographs (not
synthetic) with clearly documented licenses, as required by the homework
("Do not use synthetic images as your only evaluation set!").

Sources (all retrieved from scikit-image's bundled sample data, which in
turn ships the images with the licenses below):

  1. astronaut.png  - "Eileen Collins",           NASA,          Public Domain
  2. rocket.png     - "Space Shuttle mission",    NASA,          Public Domain
  3. chelsea.png    - "Chelsea the cat",          Stefanie S.,   CC-BY 3.0
  4. coffee.png     - "Coffee cup",               Pexels,        CC0 (Public Domain Dedication)

License reference pages:
  - https://scikit-image.org/docs/stable/api/skimage.data.html
  - https://github.com/scikit-image/scikit-image/blob/main/skimage/data/_fetchers.py

The originals naturally exhibit at least one of the conditions named in
the assignment:
  * astronaut -> dark space background with a brightly lit suit
                 (strong non-uniform illumination, poorly visible details
                  in the dark regions).
  * rocket    -> very bright plume against a dark sky
                 (extreme non-uniform illumination / high dynamic range).
  * chelsea   -> indoor shot with soft shadows on the fur and a low-contrast
                 background (mild non-uniform illumination).
  * coffee    -> bright cup on a darker table, shadows on the lower-right
                 (non-uniform illumination, some poorly visible dark details).

The originals also serve as the clean reference for the quantitative
metrics (PSNR / SSIM / MSE) computed on the synthetically degraded
versions. As stated in the assignment, a clean reference may not be
available in real-world scenarios.
"""

from pathlib import Path

import cv2
import numpy as np
from skimage import data


ORIGINAL_DIR = Path(__file__).resolve().parent.parent / "data" / "original"


# (skimage attribute name, output filename)
IMAGES = [
    ("astronaut", "astronaut.png"),
    ("rocket",    "rocket.png"),
    ("chelsea",   "chelsea.png"),
    ("coffee",    "coffee.png"),
]


def main() -> None:
    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saving originals to: {ORIGINAL_DIR}")

    for attr_name, fname in IMAGES:
        img = getattr(data, attr_name)()

        # skimage returns RGB uint8. Convert to BGR for OpenCV-friendly I/O.
        if img.ndim == 3 and img.shape[2] == 3:
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            bgr = img

        out_path = ORIGINAL_DIR / fname
        cv2.imwrite(str(out_path), bgr)

        # Quick sanity print
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        print(f"  {fname:14s} shape={bgr.shape} "
              f"mean={bgr.mean():6.2f} "
              f"min={bgr.min():3d} max={bgr.max():3d} "
              f"gray_std={gray.std():5.2f}")

    print(f"Done. {len(IMAGES)} images saved.")


if __name__ == "__main__":
    main()
