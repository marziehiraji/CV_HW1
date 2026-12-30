# HW1 - Image Enhancement (Computer Vision, Fall 2026)

A small, reproducible image-enhancement pipeline that builds and
compares four classical enhancement methods on synthetically degraded
real photographs.

## What this repository does

1. Loads **4 real color photographs** (no synthetic-only evaluation set,
   as required by the assignment).
2. Builds a **reproducible degraded version** of each original:
   multiplicative contrast reduction around 128 + additive zero-mean
   Gaussian noise, with a fixed RNG seed.
3. Applies **four enhancement methods** to every degraded image:
   - `baseline`            - the degraded image unchanged;
   - `linear_stretch`      - per-channel linear contrast stretching
                             with 1%/99% percentile clipping;
   - `histogram_equalize`  - histogram equalization of the L* channel
                             in CIE-Lab (chroma channels untouched);
   - `gamma_correction`    - per-channel power-law mapping
                             `I <- 255 * (I/255)^(1/1.6)`.
4. Computes **PSNR** (mandatory), **SSIM**, **MSE**, **MAE** between
   every enhanced image and the clean original reference.
5. Saves side-by-side comparison figures, per-image metric bar charts,
   the processed images, and a `results/metrics.csv` table.
6. The PDF report `report/HW1_ImageEnhancement_Report.pdf` summarises
   objective, methods, parameters, figures, the metrics table and a
   critical discussion.

## Python version and dependencies

- Python 3.12 (any 3.10+ should work)
- OpenCV (`opencv-python`) 4.x
- NumPy 2.x
- scikit-image 0.24.x   (only used for the SSIM implementation, as
  explicitly allowed by the assignment)
- Matplotlib 3.9.x      (figures only)
- Pillow                (sanity checks; already pulled in by matplotlib)

Install with:

```bash
pip install -r requirements.txt
```

## Run the experiment

From the repository root:

```bash
python3 run_pipeline.py
```

This runs the **complete pipeline from scratch**:

1. (Re)generates `data/original/*.png` from `scikit-image.data`.
2. (Re)generates `data/degraded/*.png` using the fixed-seed degradation.
3. Applies every method, saves `results/processed/*.png`.
4. Computes metrics, writes `results/metrics.csv`.
5. Builds `results/figures/*_compare.png` and `results/figures/*_metrics.png`.

To skip regenerating the input images (e.g. for a fast re-run of the
methods only):

```bash
python3 run_pipeline.py --skip-data
```

## File structure

```
image_enhancement_hw1/
├── README.md                  <- this file
├── requirements.txt
├── run_pipeline.py            <- entry point: runs the full experiment
├── src/
│   ├── prepare_data.py        <- loads the 4 real source images
│   ├── degradation.py         <- contrast reduction + Gaussian noise
│   ├── methods.py             <- baseline, linear stretch, HE, gamma
│   ├── metrics.py             <- PSNR, SSIM, MSE, MAE
│   └── viz.py                 <- comparison grids + metric bars
├── data/
│   ├── original/              <- 4 clean reference images
│   └── degraded/              <- 4 degraded images (seed=42)
├── results/
│   ├── processed/             <- 16 enhanced images (4 images x 4 methods)
│   ├── figures/               <- comparison + metric figures
│   └── metrics.csv            <- full metrics table
├── tools/                     <- (optional) report PDF generation scripts
│   ├── cover.html             <- Template 03 academic cover HTML
│   ├── build_report_body.py   <- ReportLab body PDF generator
│   └── build_report_merge.py  <- merges cover + body into final PDF
└── report/
    └── HW1_ImageEnhancement_Report.pdf
```

## Repository link (placeholder)

> **Repository URL:** `https://github.com/<your-username>/image_enhancement_hw1`
> (replace with the URL of the git host you push this directory to)

To publish: `git init && git add . && git commit -m "HW1 image enhancement"` then push to
your preferred host (GitHub / GitLab / Bitbucket). All code, data and results
in this directory are safe to redistribute under the licences listed above.

## Regenerating the PDF report

The submitted PDF is `report/HW1_ImageEnhancement_Report.pdf`.
If you edit any of the report text or figures and want to regenerate it:

```bash
# 1. Re-run the pipeline (regenerates figures + metrics.csv)
python3 run_pipeline.py

# 2. Render the cover HTML to PDF (requires Node + Playwright)
node <pdf_skill>/scripts/html2poster.js tools/cover.html \
     --output tools/cover.pdf --width 794px

# 3. Build the body PDF (requires reportlab + pypdf + Pillow)
python3 tools/build_report_body.py

# 4. Merge cover + body into the final PDF
python3 tools/build_report_merge.py
```

Step 2 requires the `pdf` skill's `html2poster.js`; if you do not have it,
a reasonable alternative is to skip the cover and use the body PDF directly.



## Image sources and licenses

All four originals are **real photographs** shipped by `scikit-image`
with the following licenses (see
<https://scikit-image.org/docs/stable/api/skimage.data.html> and the
fetcher source for full attribution):

| File           | Subject                | Author / Source   | License                |
|----------------|------------------------|-------------------|------------------------|
| astronaut.png  | Eileen Collins         | NASA              | Public Domain          |
| rocket.png     | Space Shuttle mission  | NASA              | Public Domain          |
| chelsea.png    | Chelsea the cat        | Stefanie S.       | CC-BY 3.0              |
| coffee.png     | Coffee cup             | Pexels            | CC0 (Public Domain)    |

The originals also exhibit at least one of the conditions named in the
assignment (non-uniform illumination / poorly visible details), and the
synthetic degradation makes those conditions explicit and reproducible.

## Reproducibility

- Degradation RNG seed: **42** (`src/degradation.py`, `SEED = 42`).
- Degradation parameters: `CONTRAST_FACTOR = 0.55`,
  `NOISE_SIGMA = 12.0` (grey levels on an 8-bit scale).
- Every enhancement method is deterministic given its input.
- All images and metrics are regenerated by a single
  `python3 run_pipeline.py` invocation.

## Notes on the design choices

- The `baseline` method is the degraded image with no processing: it is
  included so the metrics for every other method are directly
  comparable to "doing nothing".
- Linear contrast stretching is applied **per-channel** (with 1%/99%
  percentile clipping) so that outliers introduced by the noise do not
  collapse the stretch range. The downside (a possible colour shift
  when one channel is stretched more than another) is discussed in the
  report.
- Histogram equalization is applied to the **L\* channel of CIE-Lab**,
  leaving the a\* and b\* chroma channels untouched. This is the
  standard way to equalise a colour image without drastically changing
  its colours, but it still amplifies noise in flat regions.
- Gamma correction (`gamma = 1.6`, exponent ≈ 0.625) is included as the
  required fourth method. It is the natural tool for lifting shadow
  detail, but, as shown in the report, it is not the algebraic inverse
  of the affine degradation used here, so its PSNR is not expected to
  peak.
