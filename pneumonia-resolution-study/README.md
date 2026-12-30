# PneumoniaMNIST resolution and corruption study

## Project objective

This project compares clean-test performance and robustness to controlled image
corruptions for two image classifiers at the native PneumoniaMNIST resolutions
28×28, 64×64, and 128×128. The experimental unit is an image from the official
test split. The study evaluates saved checkpoints; later stages extract their
per-image predictions, calculate paired uncertainty intervals, and visualise
the results. Stages 10–14 do not train models or alter the original results.

## Study design and data

The data are the official MedMNIST PneumoniaMNIST files at each native size.
Images are grayscale with one channel. `ToTensor` scales uint8 pixels from
[0, 255] to float32 [0, 1]; there is no additional normalization, resizing
between resolutions, or augmentation. The fixed official split sizes are
4,708 training, 524 validation, and 624 test images per resolution. Labels are
0 = normal and 1 = pneumonia. Training shuffles only the training split;
validation and test loaders use `shuffle=False`, preserve order, and retain the
last batch. In this WSL workspace the files are cached under
`~/.medmnist/pneumoniamnist.npz`, `pneumoniamnist_64.npz`, and
`pneumoniamnist_128.npz`.

The model conditions are `custom_cnn` and `mobilenet` (MobileNetV3-Small), each
trained separately at all three resolutions. Both produce two class logits.
The six best-validation checkpoints are:

```text
checkpoints/baseline/custom_cnn/custom_cnn_size{28,64,128}_seed42.pt
checkpoints/baseline/mobilenet/mobilenet_size{28,64,128}_seed42.pt
```

These are the fixed checkpoints used in Stages 7, 8, 10, and 11. Their
references are also recorded in the Stage 7/8 and Stage 11 evaluation metadata.
No checkpoint was retrained during Stages 10–14.

## Configurations and seeds

`configs/baseline.yaml` is JSON syntax read without a YAML dependency. It sets
seed 42, 10 epochs, batch size 32, zero workers, Adam, CrossEntropyLoss, and
zero weight decay. Checkpoint selection uses highest validation balanced
accuracy, with lower validation loss breaking ties. Custom CNN uses learning
rate 0.001 and dropout 0.3; MobileNetV3-Small uses learning rate 0.0005 and
dropout 0.2. Training uses only the official train and validation splits.

`configs/corruptions.yaml` sets corruption base seed 42 and severities 1–5:

| Corruption | Configured values, severities 1–5 |
|---|---|
| Gaussian noise | normalized σ: 0.02, 0.04, 0.06, 0.08, 0.10 |
| Gaussian blur | σ/image width: 0.01, 0.02, 0.03, 0.04, 0.05; kernel radius 3σ |
| Contrast reduction | factor: 0.90, 0.75, 0.60, 0.45, 0.30 around intensity 0.5 |
| Speckle noise | multiplicative noise SD: 0.05, 0.10, 0.15, 0.20, 0.25 |

Noise seeds are `base_seed + image_index * 1009 + corruption_id * 1000003`,
with IDs 1–4 in the order listed in the config. Severity is not part of the
seed, pairing the noise field across severities. Blur and contrast are
deterministic and do not use their seed. Inference is on CPU, in evaluation
mode; no stochastic inference seed is needed.

## Stage map and outputs

The Stage 1–9 outputs remain in their original directories. See
[`results/README.md`](results/README.md) for the complete stage index.

- Stages 1–6: dataset verification, baseline training, histories, logs,
  metadata, and checkpoints. Main code is under `src/` and `scripts/`;
  training outputs remain under `results/training_history/`,
  `results/logs/`, and `results/metadata/`.
- Stage 7: clean test evaluation in
  `results/test_evaluation/baseline_test_evaluation/` (six rows, 624 test
  images each, confusion matrices and classification reports).
- Stage 8: four corruptions × five severities × six model/resolution pairs in
  `results/corruption_robustness/full_evaluation/` (120 condition rows, plus
  per-model summaries, metadata and example images). Earlier smoke-test and
  visual-verification folders are preserved separately.
- Stage 9: descriptive tables, figures, metadata, and report in
  `results/analysis/stage9/`. Stage 9 had no paired bootstrap because per-image
  predictions were not yet available; its conclusions remain unchanged.
- Stage 10: per-image predictions, aggregate metrics, and reference comparison
  in `results/stage10_per_image_predictions/extraction/`.
- Stage 11: independent CPU reproductions in
  `results/stage11_reproducibility/`.
- Stage 12: paired-bootstrap tables and validation summary in
  `results/stage12_statistical_analysis/`.
- Stage 13: publication figures and validation summary in
  `results/stage13_visualisations/`.
- Stage 14: final organisation and reproducibility checklist in
  `results/STAGE14_FINAL_VALIDATION_CHECKLIST.md`.

Do not use a stage's existing output directory for another run: the evaluation,
extraction, analysis, and figure scripts protect existing outputs. Use a fresh
directory where a script supports `--output-dir`; Stage 12 and Stage 13 currently
have fixed output locations and are intended to run in a clean project copy.

## Reproduction commands

Commands below assume Bash, run from this project directory, and use the
available WSL environment. `PYTHONPATH=../MedMNIST-main` points to the local
MedMNIST source tree. `PYTHONDONTWRITEBYTECODE=1` prevents creation of Python
bytecode caches in the source tree.

### Dataset verification

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../MedMNIST-main ../.venv/bin/python src/verify_dataset.py
```

This checks the official split counts, image and label shapes, and pixel range.
The cached archives are already present in this workspace.

### Stage 7: clean evaluation

The Stage 7 entry point is `scripts/evaluate_baselines.py`; metrics are
calculated in `src/evaluate.py`. The exact Stage 11 reproduction command was:

```bash
PYTHONPATH=../MedMNIST-main ../.venv/bin/python scripts/evaluate_baselines.py \
  --config configs/baseline.yaml \
  --output-dir results/stage11_reproducibility/stage7_clean
```

That output directory now exists, so a repeat in this workspace will stop
without overwriting it. For another run, supply a new, nonexistent output
directory. All six clean metrics in the Stage 11 reproduction matched the
original Stage 7 metrics exactly.

### Stage 8: corruption robustness

The Stage 8 entry point is `scripts/evaluate_corruptions.py`; corruption and
evaluation code are in `src/corruptions.py` and `src/evaluate_robustness.py`.
The exact Stage 11 reproduction command was:

```bash
PYTHONPATH=../MedMNIST-main ../.venv/bin/python scripts/evaluate_corruptions.py \
  --full \
  --baseline-config configs/baseline.yaml \
  --corruption-config configs/corruptions.yaml \
  --output-dir results/stage11_reproducibility/stage8_corruptions
```

That output directory now exists and is protected from overwrite. For another
run, choose a new output directory. The full run evaluates all 120 corrupted
conditions on the official test split.

### Stage 10: per-image predictions

The command below illustrates a fresh output location. Extraction reads the
same six checkpoints, uses the official unshuffled test split, and saves 78,624
rows (126 conditions × 624 images). The Stage 10 extraction directory in this
workspace already exists; do not rerun to it.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../MedMNIST-main ../.venv/bin/python scripts/extract_stage10_predictions.py \
  --baseline-config configs/baseline.yaml \
  --corruption-config configs/corruptions.yaml \
  --output-dir results/stage14_reproduction/stage10_extraction
```

The extractor compares aggregates to the original Stage 7/8 tables at absolute
tolerance `1e-12`. In the recorded WSL reproduction, it disagreed on one metric:
MobileNet 28×28, Gaussian blur severity 2 ROC-AUC. It wrote `predictions.csv`,
`aggregate_metrics.csv`, and `reference_metric_comparison.csv`, then raised on
that mismatch before writing extraction metadata. The current Stage 10
directory contains those three files and **does not contain** `metadata.json`.
Do not change the tolerance to make this comparison pass.

### Stage 11: reproduction outputs

The Stage 11 directories were made by the Stage 7 and Stage 8 commands above.
They are the reproducibility copies and are kept alongside, not in place of,
the original Stage 7/8 outputs. See
[`results/stage11_reproducibility/README.md`](results/stage11_reproducibility/README.md).

### Stage 12: paired bootstrap

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../MedMNIST-main ../.venv/bin/python results/stage12_statistical_analysis/run_analysis.py
../.venv/bin/python results/stage12_statistical_analysis/validate_outputs.py
```

Stage 12 uses 10,000 label-stratified paired bootstrap replicates with NumPy
`default_rng` seed **20261230**. Each resample draws 234 normal and 390
pneumonia image indices within class and reuses those indices across both sides
of every contrast. Balanced accuracy is primary; accuracy is secondary. It
reports 95% percentile intervals for clean versus corrupted performance,
resolution pairs, architecture pairs, corruption-type pairs, and adjacent
severity pairs. This quantifies uncertainty for the fixed checkpoints and
test cohort, not retraining variation. It does not treat repeated conditions as
independent or report multiplicity-adjusted hypothesis tests.

The Stage 12 output path is fixed and protected: `run_analysis.py` refuses to
overwrite its existing `tables/` directory. The commands work in a clean copy
without that output directory. Existing Stage 12 outputs have already passed
`validate_outputs.py`.

### Stage 13: figures

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../MedMNIST-main ../.venv/bin/python results/stage13_visualisations/create_figures.py
../.venv/bin/python results/stage13_visualisations/validate_outputs.py
```

Stage 13 reads Stage 10 aggregate estimates and Stage 12 paired contrasts. It
exports six 300-dpi PNG and vector PDF pairs. The output path is fixed and the
script refuses to overwrite `figures/`; run it in a clean copy to recreate the
figures. See [`results/stage13_visualisations/README.md`](results/stage13_visualisations/README.md)
for each figure's source and interpretation.

## Known ROC-AUC discrepancy

The original Stage 8 reference is `0.9105796625027394`; the Stage 11 WSL
reproduction and Stage 10 aggregate are `0.9105906202060049`. The absolute
difference is `1.0957703265535024e-05`, exactly `1 / (234 × 390)`, one
positive-negative pair's contribution to ROC-AUC for the test class counts.
All other Stage 8 metrics and all Stage 7 metrics reproduced exactly; in
particular Stage 12 accuracy and balanced accuracy reconcile exactly across
Stage 10 and Stage 11. The difference is consistent with a small cross-platform
floating-point score-order/tie effect, but the original Stage 8 per-image
probabilities were not saved, so the affected pair cannot be identified from
the Stage 8 output. The Stage 10 reference comparison records the mismatch, and
Stage 12 records both source values. No source metric or validation tolerance
was changed.

The original Stage 7/8 metadata records Windows 11, Python 3.13.17, PyTorch
2.16.0+cpu, torchvision 0.29.2+cpu, MedMNIST 3.0.2, NumPy 2.5.5, and
scikit-learn 1.10.0. Stage 9 metadata additionally records Matplotlib 3.11.2.
The Stage 11 WSL reproduction records Linux 6.18.33.2-microsoft-standard-WSL2,
Python 3.14.4, PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu, MedMNIST 3.0.2,
NumPy 2.6.0, and scikit-learn 1.10.0. The available WSL environment also has
Pillow 13.0.0; Pillow's version was not recorded in the original Stage 7/8
metadata. Stage 13 uses system Cairo 1.18.4 through Python `ctypes`, not
Matplotlib. No dependency lockfile or requirements file is present in the
project; the versions above are those recorded or queried for these runs.

## Validation and file integrity

Stage 10 validates keys, labels, probabilities, and aggregates before reference
comparison. Stage 11 clean metrics match Stage 7 exactly; Stage 11 corruption
accuracy, balanced accuracy, precision, recall, specificity, and F1 match Stage
8 exactly, with only the documented ROC-AUC difference. Stage 12 validates
image-index coverage, label pairing, and exact Stage 10/11 agreement for
accuracy and balanced accuracy. Stage 13 validates input coverage and PNG/PDF
exports. The final Stage 14 checklist records the checks performed and the
files preserved.

Existing results are protected by output-directory checks. Do not move or
delete the original Stage 1–9 files when reproducing later stages.
