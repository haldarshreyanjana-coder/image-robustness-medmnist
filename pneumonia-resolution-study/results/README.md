# Results index

Stages 1–9 retain their existing paths. Stage 10–15 outputs are grouped in
separate stage-named directories; nothing from Stages 1–9 was moved.

| Stage | Directory | Contents |
|---|---|---|
| 1–6 | `training_history/`, `logs/`, `metadata/`; checkpoints at `../checkpoints/` | Dataset/training histories, run logs, metadata, and the six seed-42 baseline checkpoints. |
| 7 | `test_evaluation/baseline_test_evaluation/` | Original clean test metrics, evaluation config/log, confusion matrices, and classification reports. |
| 8 | `corruption_robustness/full_evaluation/` | Original 120 corruption-condition metrics, summaries, metadata, logs, and example images. Smoke-test and visual-verification folders are preserved alongside it. |
| 9 | `analysis/stage9/` | Descriptive analysis report, tables, figures, metadata, and the note explaining why paired bootstrap was not then possible. |
| 10 | `stage10_per_image_predictions/extraction/` and `stage10_per_image_predictions/extraction_windows_py313/` | `extraction/` holds the original WSL run (78,624 predictions, 126 aggregates, 882 comparisons; no `metadata.json` due to the 1 AUC mismatch). `extraction_windows_py313/` holds the separate complete Windows Python 3.13 run (all 4 files including `metadata.json`, `0.0` max diff on all 882 metrics). |
| 11 | `stage11_reproducibility/` | Clean Stage 7 and full Stage 8 CPU reproduction outputs. See its README for exact commands and comparison results. |
| 12 | `stage12_statistical_analysis/` | Paired stratified bootstrap source, validation script/summary, methodology, point estimates, and five contrast tables. |
| 13 | `stage13_visualisations/` | Figure-generation source (Cairo with Windows Matplotlib fallback), validation script/summary, README, preserved original `figures/`, and corrected `figures_fixed/` (six 300-dpi PNG/PDF pairs plus `validation_summary.json`, with `"Clean"` points restored in Figures 2, 3 and 6). |
| 14 | Root `README.md`, `STAGE14_FINAL_VALIDATION_CHECKLIST.md`, and `stage14_final_organisation/validate_final.py` | Project-level reproduction documentation, final checklist, and read-only cross-stage audit. |
| 15 | `stage15_additional_experiment_assessment/` | Additional experiment assessment, final technical review, and read-only evidence validator (`validate_assessment.py`). |

Existing evaluation and extraction scripts refuse to overwrite their output
directories. Stage 12 refuses to overwrite its `tables/` directory, and Stage
13 refuses to overwrite an existing output directory (supporting `--output-dir`,
defaulting to `figures/`). The README in each stage folder gives its run and
validation commands.
