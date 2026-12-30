# Stage 13: publication-quality figures

This directory contains six figures in 300-dpi PNG and vector PDF formats.
They use the validated Stage 10 condition estimates and Stage 12 paired
bootstrap contrasts. Balanced accuracy is the primary metric; accuracy is
included as a secondary endpoint in Figure 6.

## Figure guide

1. **Clean versus corrupted balanced accuracy** (`fig01_clean_vs_corrupted_balanced_accuracy`): plots each corrupted-minus-clean balanced-accuracy difference for the matching model and resolution. Negative values indicate degradation. Intervals come from `tables/clean_vs_corrupted.csv` and use the paired Stage 12 bootstrap.
2. **Resolution comparison** (`fig02_resolution_comparisons`): plots the three pairwise resolution differences (28−64, 28−128, 64−128) for each model, corruption, and severity. Positive values favor the first-listed resolution. Intervals come from `tables/resolution_contrasts.csv`.
3. **Architecture comparison** (`fig03_custom_cnn_vs_mobilenet`): plots Custom CNN minus MobileNetV3-Small balanced accuracy at each resolution and condition. Positive values favor Custom CNN. Intervals come from `tables/architecture_contrasts.csv`.
4. **Corruption-type comparison** (`fig04_corruption_type_comparisons`): shows all six pairwise corruption contrasts at matched severity, separately for each model and resolution. Positive values favor corruption A. Intervals come from `tables/corruption_type_contrasts.csv`.
5. **Severity curves** (`fig05_corruption_severity_curves`): the upper panels show Stage 10 balanced-accuracy point estimates across severities. They have no absolute-score intervals because Stage 12 did not estimate those intervals. The lower panels show higher-minus-lower adjacent-severity changes with paired 95% intervals from `tables/severity_contrasts.csv`.
6. **Accuracy and balanced accuracy** (`fig06_accuracy_and_balanced_accuracy`): compares Custom CNN with MobileNet for both metrics across conditions and resolutions. Solid filled marks are primary balanced accuracy; dashed open marks are secondary accuracy. Intervals are the paired Stage 12 architecture contrasts.

All confidence intervals are 95% percentile intervals from the 10,000-replicate,
label-stratified paired bootstrap (seed 20261230). They describe uncertainty for
each named paired contrast over the fixed test cohort and checkpoints. Conditions
reuse the same test images; their intervals are shown separately and are not
combined as if conditions were independent. Connecting lines show the sequence
of condition estimates and are descriptive.

The Stage 8 ROC-AUC discrepancy for MobileNet 28×28 Gaussian blur severity 2
(`1.0957703265535024e-05`) remains recorded in the Stage 12 validation summary.
These figures use accuracy and balanced accuracy, so the AUC discrepancy does
not change the plotted values. Existing Stage 7, Stage 8, Stage 10, and Stage 12
files are unchanged.

## Inputs and commands

- Point estimates: `../stage12_statistical_analysis/tables/condition_point_estimates.csv`
- Paired contrasts: the five CSV files in `../stage12_statistical_analysis/tables/`
- Stage 10 aggregate cross-check: `../stage10_per_image_predictions/extraction/aggregate_metrics.csv`

From the project directory, recreate the figures with:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../MedMNIST-main ../.venv/bin/python results/stage13_visualisations/create_figures.py
```

Rendering uses the system Cairo library through Python `ctypes`; it adds no
Python plotting dependency. The script checks input coverage, stage metadata,
paired interval fields, endpoint labels, and Stage 10/12 point-estimate
agreement before exporting figures.

To check the exported files without modifying them:

```bash
../.venv/bin/python results/stage13_visualisations/validate_outputs.py
```
