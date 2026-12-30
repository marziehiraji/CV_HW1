"""
viz.py
------
Functions to build the comparative figures used in the report.

Two figure kinds are produced:

1. ``comparison_grid``  - a single tall figure for ONE image showing the
   original + degraded + one column per enhancement method (baseline,
   linear stretch, histogram equalization, gamma correction). This is
   the "side-by-side visual comparison (original, degraded, result)"
   required by the Evaluation section.

2. ``metrics_bar``      - a grouped bar chart comparing PSNR / SSIM
   across methods for one image. Used as supporting material for the
   discussion of "a case in which a numerical improvement does not
   necessarily correspond to a more visually pleasing result".

All figures are saved as 150-dpi PNGs into results/figures/.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np

# Use a CJK-safe font stack just in case any non-ASCII characters slip in.
import matplotlib.font_manager as fm
for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
    if Path(f).exists():
        fm.fontManager.addfont(f)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Figure 1: side-by-side comparison grid for one image
# ---------------------------------------------------------------------------
def comparison_grid(image_name: str,
                    original: np.ndarray,
                    degraded: np.ndarray,
                    method_results: list[tuple[str, np.ndarray]],
                    out_path: Path) -> None:
    """Build the per-image side-by-side comparison figure.

    Layout: 2 rows x 3 columns, 6 panels total.
      Row 1: Original | Degraded | Baseline
      Row 2: Linear Stretch | Histogram Equalize | Gamma Correction

    This 2x3 grid has a more print-friendly aspect ratio (~2:1) than a
    single row of 6 panels, so the figure stays readable when scaled to
    the report's text-column width.

    Parameters
    ----------
    image_name : str
        Name used in the suptitle.
    original, degraded : np.ndarray
        BGR uint8 reference and degraded inputs.
    method_results : list of (method_name, bgr_image)
        Each method's enhanced output. Expects exactly 4 entries in the
        order (baseline, linear_stretch, histogram_equalize, gamma_correction).
    out_path : Path
        Where to save the PNG figure.
    """
    if len(method_results) != 4:
        raise ValueError(f"comparison_grid expects 4 method results, got {len(method_results)}")

    # Build the 6-panel display list in 2x3 order.
    panels = ([("Original", original), ("Degraded", degraded)]
              + [method_results[0], method_results[1],
                 method_results[2], method_results[3]])

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.6),
                             constrained_layout=True)
    axes_flat = axes.ravel()

    for ax, (title, img) in zip(axes_flat, panels):
        ax.imshow(_bgr_to_rgb(img))
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"{image_name}  -  Original / Degraded / Baseline / Linear Stretch / Histogram Equalize / Gamma Correction",
                 fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: metrics bar chart for one image
# ---------------------------------------------------------------------------
def metrics_bar(image_name: str,
                method_names: list[str],
                metric_values: dict[str, list[float]],
                out_path: Path) -> None:
    """Grouped bar chart of the metrics for one image across methods."""
    metrics_to_plot = [m for m in metric_values if m in ("PSNR_dB", "SSIM")]
    n_metrics = len(metrics_to_plot)
    n_methods = len(method_names)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4.2 * n_metrics, 3.4),
                             constrained_layout=True)
    if n_metrics == 1:
        axes = [axes]

    x = np.arange(n_methods)
    bar_colors = ["#888888", "#1f77b4", "#ff7f0e", "#2ca02c"]
    for ax, metric_name in zip(axes, metrics_to_plot):
        vals = metric_values[metric_name]
        # PSNR can be +inf for the (impossible here) perfect match; clip for plotting
        plot_vals = [v if np.isfinite(v) else 0.0 for v in vals]
        bars = ax.bar(x, plot_vals, color=bar_colors[:n_methods], width=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(method_names, rotation=20, ha="right", fontsize=9)
        ax.set_title(f"{image_name} - {metric_name}", fontsize=11)
        ax.set_ylabel(metric_name)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            label = f"{v:.2f}" if np.isfinite(v) else "inf"
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height(),
                    label,
                    ha="center", va="bottom", fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
