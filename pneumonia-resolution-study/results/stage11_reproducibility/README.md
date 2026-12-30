# Stage 11: clean and corruption reproducibility

Stage 11 reran Stages 7 and 8 using the saved seed-42 checkpoints, baseline
configuration, official test split, CPU, batch size 32, and zero workers. It
did not retrain models. The output directories here are separate reproduction
copies; original Stage 7 and Stage 8 outputs remain in their Stage 7/8 paths.

## Stage 7 clean reproduction

Run from the project directory:

```bash
PYTHONPATH=../MedMNIST-main ../.venv/bin/python scripts/evaluate_baselines.py \
  --config configs/baseline.yaml \
  --output-dir results/stage11_reproducibility/stage7_clean
```

The output contains `test_metrics.csv`, `evaluation_config.json`, a log, six
confusion matrices, and six classification reports. All six model-resolution
rows and all recorded numeric metrics matched the original Stage 7 table
exactly. This output directory already exists and is protected from overwrite.

## Stage 8 full corruption reproduction

```bash
PYTHONPATH=../MedMNIST-main ../.venv/bin/python scripts/evaluate_corruptions.py \
  --full \
  --baseline-config configs/baseline.yaml \
  --corruption-config configs/corruptions.yaml \
  --output-dir results/stage11_reproducibility/stage8_corruptions
```

The output contains 120 corruption condition rows in `corruption_metrics.csv`,
the effective corruption configuration, a run log, metadata, and example
images. All rows and metrics match the original Stage 8 table except one AUC
value: MobileNet 28×28 Gaussian blur severity 2 differs by
`1.0957703265535024e-05`. Accuracy, balanced accuracy, precision, recall,
specificity, and F1 match exactly. The output directory already exists and is
protected from overwrite.

For another reproduction, choose a new, nonexistent `--output-dir` for each
command. The exact environment and checkpoint references are in each output's
`evaluation_config.json` or `experiment_metadata.json`.
