# Stage 12: paired statistical analysis

This analysis uses the 78,624 per-image records saved by Stage 10. It does not
train models or rerun inference. The input CSV contains 126 model/resolution/
condition groups, each with the same 624 official test image indices.

## Method

The primary endpoint is balanced accuracy; accuracy is secondary. For each
bootstrap replicate, 234 normal and 390 pneumonia image indices are sampled
with replacement within their true-label strata. The same sampled indices are
used on both sides of every contrast. This is a paired, stratified bootstrap:
it preserves the observed class counts, keeps balanced accuracy defined, and
retains the within-image relationship between clean/corrupted predictions,
resolutions, and models. The 95% intervals are percentile intervals from
10,000 replicates generated with NumPy `default_rng` seed `20261230`.

Every reported difference is comparison A minus comparison B; positive values
favor A. The tables include:

- `clean_vs_corrupted.csv`: each corruption and severity versus its matching
  model/resolution clean condition (120 contrasts).
- `resolution_contrasts.csv`: all three pairwise resolution contrasts for each
  model and matching clean/corruption condition (126 contrasts).
- `architecture_contrasts.csv`: Custom CNN versus MobileNet for each resolution
  and matching clean/corruption condition (63 contrasts).
- `corruption_type_contrasts.csv`: all six pairwise corruption-type contrasts
  at each severity, model, and resolution (180 contrasts).
- `severity_contrasts.csv`: adjacent severity contrasts within each corruption,
  model, and resolution (96 contrasts).
- `condition_point_estimates.csv`: the observed balanced accuracy and accuracy
  for every one of the 126 conditions.

Each contrast table has one row per endpoint, with observed estimates, observed
difference, and the 2.5th/97.5th bootstrap percentiles. These are descriptive
uncertainty intervals for the fixed checkpoints and test cohort; they do not
measure variation from retraining. No independent-dataset assumption is made
for repeated conditions, and no multiplicity-adjusted hypothesis tests are
claimed.

## Input checks and discrepancy handling

Before bootstrapping, the script checks all expected condition keys, exact
0–623 index coverage without duplicates, stable labels across conditions,
matching labels by index across resolutions, class counts, and class
probability/prediction consistency. Prediction-derived balanced accuracy and
accuracy are reconciled with Stage 10 aggregates and Stage 11 Stage 7/8
reproductions at absolute tolerance `1e-12`.

The known Stage 8 ROC-AUC discrepancy is recorded in
`validation_summary.json`: MobileNet 28×28 Gaussian blur severity 2 differs by
`1.0957703265535024e-05` between the original Windows Stage 8 result
(`0.9105796625027394`) and WSL Stage 11 reproduction (`0.9105906202060049`).
This reflects cross-platform floating-point rounding/ties, not a change in
model performance; see [Stage 10 README](../stage10_per_image_predictions/README.md)
for the complete pair-level explanation. ROC-AUC is not a Stage 12 bootstrap
endpoint; accuracy and balanced accuracy reconcile exactly. The source results
are left unchanged.

## Run

From `pneumonia-resolution-study/`:

**Windows PowerShell (`MedMNIST-main\venv313`):**

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
..\MedMNIST-main\venv313\Scripts\python.exe results\stage12_statistical_analysis\run_analysis.py
..\MedMNIST-main\venv313\Scripts\python.exe results\stage12_statistical_analysis\validate_outputs.py
```

**WSL / Bash:**

```bash
../.venv/bin/python results/stage12_statistical_analysis/run_analysis.py
../.venv/bin/python results/stage12_statistical_analysis/validate_outputs.py
```

The script writes new tables under `tables/` and a `validation_summary.json`
beside this document. It refuses to overwrite an existing `tables/` directory,
so `run_analysis.py` was not re-run in place during the Windows audit; two
bootstrap contrasts were reported as independently recomputed in memory and
matching the saved intervals with `0.00e+00` difference. No separate record of
those calculations or validator output is stored here; the saved
`validation_summary.json` documents the output counts and reconciliation
checks.
