# Stage 15: Additional experiment assessment and final technical review

## Scope and evidence reviewed

This assessment is based on the original study objective and methods in the
root `README.md`, `configs/baseline.yaml`, and `configs/corruptions.yaml`; the
original Stage 7 clean metrics and Stage 8 corruption results; the Stage 10
per-image prediction and reference-comparison tables; the Stage 12 bootstrap
tables and validation summary; the Stage 13 figure guide and validation
summary; and the Stage 14 checklist and cross-stage validator. No training,
inference, evaluation, or existing-output writes were performed for Stage 15.

The current question is narrowly framed: compare clean test performance and
robustness across three native PneumoniaMNIST resolutions, two trained model
families, and four configured synthetic corruption families. The results are
for six seed-42 checkpoints on one official test split. Stage 10 has 78,624
image-condition records (126 conditions × 624 images). Stage 12 uses the same
image indices in paired, label-stratified bootstrap contrasts (10,000
replicates, seed 20261230). Those intervals quantify test-image sampling
uncertainty for the fixed checkpoints, not training-run variability.

## Candidate additions

Cost estimates are relative to this project and assume the existing local CPU
environment. They are planning estimates, not measured runtimes. “No new data”
means the official PneumoniaMNIST split is sufficient; new checkpoints or test
evaluations may still be needed.

| Addition | Scientific purpose and limitation addressed | Cost / retraining / data | Assessment for this question |
|---|---|---|---|
| Multiple training seeds | Measure sensitivity to initialization, data order, and other training randomness. Addresses the largest inferential limitation: one seed per model-resolution setting cannot establish that the observed rankings or resolution patterns are stable across training runs. | Moderate to high on CPU. Each additional seed means six training jobs (two models × three resolutions), checkpoint selection, then clean and corruption evaluation and paired summaries. No new data. | **Strongest optional extension; not essential** for a transparent, explicitly single-seed comparison. It becomes important if the paper makes claims about expected model performance or stable architecture/resolution rankings. A useful follow-up would use several prespecified seeds and summarize seed-level variation, not pool all predictions as independent observations. |
| Corruption-aware training | Test whether training with the specified corruption family improves robustness and what clean-performance trade-off it causes. Addresses the current study’s evaluation-only scope: all existing models were trained on clean training images. | High. Requires defining a training corruption schedule, training new checkpoints for each selected condition/seed, and evaluating clean and corrupted test performance. No new data for synthetic corruption training. | **Unnecessary for the current question; optional future work.** It answers an intervention question (“does training augmentation help?”), which differs from the current assessment of clean-trained models. Do not add it merely to make the current study appear more complete. |
| Additional corruption types | Broaden the tested perturbation suite and check whether conclusions depend on the four chosen families. Addresses the limited synthetic corruption coverage. | Low to moderate for implementing deterministic transforms and evaluation, higher for validation and interpreting severity. Existing checkpoints can be reused; no new data is necessary for synthetic types. | **Optional.** A carefully motivated type is useful only if it represents a distinct imaging nuisance relevant to the claim. Adding several arbitrary transforms does not establish real-world robustness. Existing conclusions must remain limited to Gaussian noise, Gaussian blur, contrast reduction, and speckle noise at the configured severities. |
| Additional model architectures | Check whether the observed resolution patterns extend beyond Custom CNN and MobileNetV3-Small. Addresses narrow architecture coverage. | Moderate to high: architecture integration, training at each resolution, checkpoint selection, and the complete evaluation; higher if pretrained weights or preprocessing differ. No new data is necessary. | **Optional and not essential.** It is needed for claims about architecture classes or broader model generality, but the current comparison can be reported as a two-model study. A third model chosen for a clear scientific contrast would be more useful than a larger model list. |
| External dataset or real-world corruption validation | Assess transportability beyond the one benchmark and synthetic transforms; potentially examine scanner/site or acquisition variation. Addresses the most important external-validity limitation. | High to very high. Requires acquiring and documenting compatible labeled data, harmonizing inputs and labels, and defining a leakage-safe evaluation protocol. May require new approvals/access; the current data are insufficient. Retraining depends on the target protocol and is not automatically required for an external test. | **Not required for the stated benchmark question; essential for clinical or broad deployment claims.** Current results do not support those claims. This is the most consequential future extension if the intended claim shifts toward real-world or cross-site robustness. |
| Repeat Stage 8 scoring on the same fixed checkpoints to investigate the isolated AUC difference | Check numerical reproducibility of one ROC-AUC value. The original Stage 8 per-image probabilities are unavailable, so a repeat cannot identify the exact original pair or fully recreate its score ordering. | Moderate evaluation cost, no retraining or new data. | **Not necessary to support current primary conclusions.** The Stage 11 run reproduces all Stage 7 metrics and all other Stage 8 metrics; Stage 12 primary/secondary endpoints reconcile exactly. Preserve the discrepancy transparently. AUC-sensitive claims for that one condition should mention it. |

## What the current evidence does and does not show

The observed results show that clean and average performance over the configured
corruption suite can favor different resolutions within these six trained
checkpoints. The resolution patterns differ between the two evaluated model
families. The Stage 12 paired intervals correctly retain the shared test-image
pairing and should be interpreted as uncertainty over test examples for the
fixed checkpoints and conditions.

They do not show that one architecture or resolution is generally superior,
that the results are stable across training runs, or that the synthetic
corruptions represent clinical/device variation. The 20 corruption/severity
conditions per model-resolution pair reuse the same test cohort; their mean is
a summary of this configured suite, not 20 independent replications. The
bootstrap intervals do not include retraining variation and are not
multiplicity-adjusted tests.

No confirmed methodological error requiring a new experiment was found in the
reviewed outputs. The checks documented in Stage 10–14 support image-index and
label alignment, matching classification metrics, and paired resampling. The
known Stage 8 ROC-AUC discrepancy is one small, isolated difference:

- Original Stage 8: `0.9105796625027394`.
- Stage 11 reproduction / Stage 10 aggregate: `0.9105906202060049`.
- Absolute difference: `1.0957703265535024e-05`.

It occurs for MobileNet at 28×28 under Gaussian blur severity 2. This is one
ROC-AUC pair quantum (`1 / (234 × 390)`). Comparing the separate Windows Stage
10 run (`extraction_windows_py313/`, matching original Stage 8 with `0.0` diff
and complete `metadata.json`) against the original WSL Stage 10 run
(`extraction/`) showed zero predicted-class differences across all 78,624 rows;
this reflects cross-platform floating-point rounding/ties, not a change in model
performance. See [Stage 10 README](../stage10_per_image_predictions/README.md)
for the complete pair-level explanation. Accuracy and balanced accuracy agree
exactly. Stage 10's original WSL `extraction/` folder still intentionally lacks
`metadata.json` because extraction stopped after writing its CSVs when the
strict comparison found the mismatch. Neither source file was silently repaired
or altered.

The Stage 8 combined comparison file
(`results/corruption_robustness/full_evaluation/clean_and_corrupted_comparison.csv`)
has a duplicated `condition_type` header, but Stage 9 explicitly used the
separate valid Stage 7 and Stage 8 metric tables. This is a file-quality issue
in a derived combined table, not evidence that the reported Stage 9 analysis
used malformed inputs.

## Final technical review

### Completed

- Baseline training and saved checkpoints for two model families at 28×28,
  64×64, and 128×128 using the documented seed-42 configuration.
- Stage 7 clean test evaluation and Stage 8 evaluation of four corruption
  types at five severities.
- Stage 9 descriptive summaries; Stage 10 per-image predictions and aggregate
  comparisons; Stage 11 independent CPU reproductions; Stage 12 paired
  bootstrap tables; Stage 13 publication figures; and Stage 14 organization
  and reproducibility documentation.

### Validation completed

- Stage 11 reproduces all six Stage 7 metric rows exactly. Across 120 Stage 8
  conditions, the only recorded difference is the specified ROC-AUC value.
- Stage 10 checks 78,624 rows, 126 conditions, stable labels and image order,
  and prediction-derived metrics. The aggregate/reference comparison records
  882 metric comparisons and one outside the original strict `1e-12`
  tolerance.
- Stage 12 validates 10,000 paired, label-stratified bootstrap replicates
  with fixed seed 20261230, 585 contrasts, 1,170 metric rows, and exact
  accuracy/balanced-accuracy reconciliation with Stage 10/11.
- Stage 13's saved summary describes six original figure pairs with 300-dpi
  PNG and vector PDF exports. Corrected `figures_fixed/` is present and the
  modified source includes `"Clean"` data in Figures 2, 3 and 6; the README
  reports a Windows Matplotlib generation and visual checks, but no separate
  validation or visual-inspection record is stored.
- The Stage 14 checklist reports a pass on an earlier clean WSL commit. That
  historical run has no saved log. The current audit has not been run for this
  review; its clean `git diff -- results` check can fail while tracked result
  files are modified, and committing alone does not guarantee that all checks
  will pass.

### Remaining limitations

- One training seed per model-resolution setting; no estimate of training
  variability.
- One dataset and official test split; no external/site/device validation.
- Two model families and four synthetic corruption families with selected
  severities; no empirical calibration to real acquisition changes.
- Fixed-checkpoint paired intervals do not include training variation, and the
  contrast tables do not make multiplicity-adjusted claims.
- One small Stage 8/Stage 11 ROC-AUC discrepancy; the original Stage 8 run did
  not save per-image probabilities, though the Windows Stage 10 run
  (`extraction_windows_py313/`) reproduced the exact Stage 8 AUC (see
  [Stage 10 README](../stage10_per_image_predictions/README.md) for the
  Windows-vs-WSL pair-level comparison).

### Submission readiness and future work

The project is technically ready for submission **as a bounded, exploratory
single-seed benchmark study**, provided the manuscript preserves these scope
limits and reports the ROC-AUC discrepancy. No additional experiment is
necessary to correct a demonstrated methodological failure. If a stronger
claim about repeatability is needed, the first recommended extension is
multiple prespecified training seeds. If the intended claim is clinical or
cross-site robustness, external data and realistic acquisition shifts are
needed; the current synthetic suite cannot establish that. Corruption-aware
training and extra architectures are separate research questions and can be
future work.

## Files and validation

Stage 15 adds this assessment and `validate_assessment.py` only. The validator
is read-only and checks that the cited upstream evidence and key Stage 10–14
facts remain present. Run it from `pneumonia-resolution-study/`. A successful
prior run is reported in this README, but no run log is stored in the
repository, so treat that status as documented rather than independently
verified here:

**Windows PowerShell (`MedMNIST-main\venv313`):**

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
..\MedMNIST-main\venv313\Scripts\python.exe results\stage15_additional_experiment_assessment\validate_assessment.py
```

**WSL / Bash:**

```bash
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python results/stage15_additional_experiment_assessment/validate_assessment.py
```
