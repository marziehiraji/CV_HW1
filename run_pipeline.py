"""
run_pipeline.py
---------------
Run the complete image-enhancement experiment end-to-end.

Pipeline:
  1. (Re)generate the original source images into data/original/        (prepare_data)
  2. (Re)generate the degraded versions into data/degraded/             (degradation)
  3. For each image and each method:
       - apply the method to the degraded image;
       - save the processed image into results/processed/<image>__<method>.png;
       - compute PSNR, SSIM, MSE, MAE vs the original reference;
       - record the metrics.
  4. Build the side-by-side comparison figure (results/figures/<image>_compare.png)
     and the per-image metrics bar chart (results/figures/<image>_metrics.png).
  5. Write results/metrics.csv with one row per (image, method).

Reproducibility:
  * The degradation seed is fixed (degradation.SEED = 42).
  * No other randomness is used: every enhancement method here is
    deterministic given its input.

Usage:
  python run_pipeline.py            # runs everything from scratch
  python run_pipeline.py --skip-data # skip regenerating originals/degraded
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

# Make the sibling src/ modules importable both when run as a script
# (python run_pipeline.py) and as a module (python -m src.run_pipeline).
ROOT = Path(__file__).resolve().parent          # project root
SRC_DIR = ROOT / "src"                          # source modules live here
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import prepare_data    # noqa: E402
import degradation     # noqa: E402
import methods         # noqa: E402
import metrics         # noqa: E402
import viz             # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _imread_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return img


def _imwrite_bgr(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(skip_data: bool = False) -> None:
    original_dir = ROOT / "data" / "original"
    degraded_dir = ROOT / "data" / "degraded"
    processed_dir = ROOT / "results" / "processed"
    figures_dir = ROOT / "results" / "figures"
    metrics_csv = ROOT / "results" / "metrics.csv"

    # ------------------------------------------------------------------
    # Step 1 + 2: regenerate inputs (unless --skip-data)
    # ------------------------------------------------------------------
    if not skip_data:
        print("[1/5] Preparing original images ...")
        prepare_data.main()
        print("[2/5] Generating degraded images ...")
        degradation.main()
    else:
        print("[1/5] Skipping data preparation (--skip-data)")
        print("[2/5] Skipping degradation (--skip-data)")

    # ------------------------------------------------------------------
    # Step 3: apply methods + compute metrics
    # ------------------------------------------------------------------
    print("[3/5] Applying methods and computing metrics ...")
    rows = []  # for the CSV
    grouped = {}  # image_name -> list of (method_name, bgr_result)

    image_files = sorted(original_dir.glob("*.png"))
    if not image_files:
        raise RuntimeError(f"No PNG images found in {original_dir}")

    for img_path in image_files:
        name = img_path.stem
        original = _imread_bgr(img_path)
        degraded = _imread_bgr(degraded_dir / img_path.name)

        method_results = []
        metric_values_for_image: dict[str, list[float]] = {m[0]: [] for m in metrics.METRICS}

        for method_name, fn, _desc in methods.METHODS:
            result = fn(degraded)

            # Save processed image
            _imwrite_bgr(processed_dir / f"{name}__{method_name}.png", result)

            # Compute every metric vs the original reference
            row = {"image": name, "method": method_name}
            for metric_name, metric_fn in metrics.METRICS:
                value = metric_fn(original, result)
                row[metric_name] = value
                metric_values_for_image[metric_name].append(value)
            rows.append(row)
            method_results.append((method_name, result))

        grouped[name] = (original, degraded, method_results, metric_values_for_image)
        # Per-method quick log
        for mr, row in zip(method_results, rows[-len(methods.METHODS):]):
            print(f"  {name:10s} | {mr[0]:20s} "
                  f"PSNR={row['PSNR_dB']:6.2f} dB  "
                  f"SSIM={row['SSIM']:.3f}  "
                  f"MSE={row['MSE']:7.2f}")

    # ------------------------------------------------------------------
    # Step 4: write CSV
    # ------------------------------------------------------------------
    print("[4/5] Writing metrics CSV and figures ...")
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image", "method"] + [m[0] for m in metrics.METRICS]
    with metrics_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            # PSNR inf would break CSV readers; encode as a literal
            r_out = dict(r)
            for k, v in r_out.items():
                if isinstance(v, float) and not np.isfinite(v):
                    r_out[k] = "inf"
                else:
                    r_out[k] = f"{v:.6f}" if isinstance(v, float) else v
            w.writerow(r_out)
    print(f"   metrics CSV -> {metrics_csv.relative_to(ROOT)}")

    # ------------------------------------------------------------------
    # Step 5: figures (comparison grid + metrics bar per image)
    # ------------------------------------------------------------------
    method_names = [m[0] for m in methods.METHODS]
    for name, (original, degraded, method_results, metric_values_for_image) in grouped.items():
        cmp_path = figures_dir / f"{name}_compare.png"
        viz.comparison_grid(name, original, degraded, method_results, cmp_path)
        print(f"   figure -> {cmp_path.relative_to(ROOT)}")

        bar_path = figures_dir / f"{name}_metrics.png"
        viz.metrics_bar(name, method_names, metric_values_for_image, bar_path)
        print(f"   figure -> {bar_path.relative_to(ROOT)}")

    print("[5/5] Done.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run the image enhancement pipeline.")
    parser.add_argument("--skip-data", action="store_true",
                        help="Do not regenerate originals/degraded images.")
    args = parser.parse_args()
    run(skip_data=args.skip_data)


if __name__ == "__main__":
    main()
