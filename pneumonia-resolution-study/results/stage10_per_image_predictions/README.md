# Stage 10: per-image prediction extraction

Stage 10 applies the six saved baseline checkpoints to every official test
image at each native resolution under the clean condition and each configured
corruption/severity. It does not train models. Inference is CPU, evaluation
mode, batch size 32, zero workers. The official test loader is unshuffled and
retains all 624 test images per resolution.

## Saved files

Two separate, preserved output folders exist:

1. **`extraction/` (original WSL Linux run; environment versions not saved here — companion Stage 11 WSL metadata records Python 3.14.4 / NumPy 2.6.0):**
   - `predictions.csv`: 78,624 image-condition records. Fields are `model`,
     `resolution`, `condition`, `corruption`, `severity`, `image_index`,
     `true_label`, `predicted_class`, `probability_class_0`,
     `probability_class_1`, and `corruption_seed`.
   - `aggregate_metrics.csv`: the seven Stage 7/8 metrics recalculated for all
     126 model/resolution/condition groups.
   - `reference_metric_comparison.csv`: those metrics compared with the original
     Stage 7 clean and Stage 8 corruption reference files (1 AUC mismatch).
   - No `metadata.json` (extraction stopped on the strict `1e-12` reference
     check before writing metadata).

2. **`extraction_windows_py313/` (separate Windows 11 run, Python 3.13.17 / NumPy 2.5.5):**
   - `predictions.csv`, `aggregate_metrics.csv`, and
     `reference_metric_comparison.csv` (all 882 metrics match Stage 7/8 with
     `0.0` maximum absolute difference).
   - `metadata.json`: complete run metadata (`status: "complete"`,
     `mismatches: []`, `maximum_absolute_difference: 0.0`).

`image_index` is the zero-based official test-split position. The extractor
checks exact condition/index coverage, label stability, class-probability
validity, and corruption seeds. Across resolutions, labels and index order
were checked to preserve the official test pairing.

## Reproduction

From `pneumonia-resolution-study/`, provide a new, nonexistent output directory.

**Windows PowerShell (`MedMNIST-main\venv313`):**

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
$env:PYTHONPATH="..\MedMNIST-main"
..\MedMNIST-main\venv313\Scripts\python.exe scripts\extract_stage10_predictions.py `
  --baseline-config configs\baseline.yaml `
  --corruption-config configs\corruptions.yaml `
  --output-dir results\stage10_per_image_predictions\extraction_windows_new
```

**WSL / Bash:**

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../MedMNIST-main ../.venv/bin/python scripts/extract_stage10_predictions.py \
  --baseline-config configs/baseline.yaml \
  --corruption-config configs/corruptions.yaml \
  --output-dir results/stage14_reproduction/stage10_extraction
```

The script defaults to the already-existing `extraction/` directory and
refuses to overwrite it (or any existing `--output-dir`). It compares all seven
metrics with the original references at absolute tolerance `1e-12`.

## Current validation note

The original WSL `extraction/` folder has three CSV files and no
`metadata.json` because the strict comparison failed on one metric: MobileNet,
28×28, Gaussian blur severity 2 ROC-AUC differed from the Stage 8 reference by
`1.0957703265535024e-05` (`0.9105906202060049` vs. `0.9105796625027394`). That
folder was kept untouched and no missing metadata was fabricated for it.

The separate Windows run (`extraction_windows_py313/`) reproduced all 882
metrics with `0.0` difference and wrote all four files including
`metadata.json`. Comparing the two `predictions.csv` files showed **zero
predicted-class differences** across all 78,624 rows (max probability
difference `1.5497207641601562e-05`). In MobileNet 28×28 Gaussian blur
severity 2, two positive-vs-negative pairs — `(51, 370)` and `(421, 370)` —
shifted from `-1.1920928955078125e-07` on Windows (0 credit each) to exact
`0.0` ties on WSL (+0.5 credit each), accounting for exactly
`2 × 0.5 / (234 × 390) = 1.0957703265535024e-05`. This is a cross-platform
floating-point rounding effect, not a change in model performance. No tolerance
or source result was changed.
