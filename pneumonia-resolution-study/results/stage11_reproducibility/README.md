# Stage 11: clean and corruption reproducibility

Stage 11 reran Stages 7 and 8 using the saved seed-42 checkpoints, baseline
configuration, official test split, CPU, batch size 32, and zero workers. It
did not retrain models. The output directories here are separate reproduction
copies; original Stage 7 and Stage 8 outputs remain in their Stage 7/8 paths.

## Stage 7 clean reproduction

Run from `pneumonia-resolution-study/` with a new `--output-dir`:

**Windows PowerShell (`MedMNIST-main\venv313`):**

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
$env:PYTHONPATH="..\MedMNIST-main"
..\MedMNIST-main\venv313\Scripts\python.exe scripts\evaluate_baselines.py `
  --config configs\baseline.yaml `
  --output-dir results\stage11_reproducibility\stage7_clean_new
```

**WSL / Bash (original Stage 11 command):**

```bash
PYTHONPATH=../MedMNIST-main ../.venv/bin/python scripts/evaluate_baselines.py \
  --config configs/baseline.yaml \
  --output-dir results/stage11_reproducibility/stage7_clean
```

The output contains `test_metrics.csv`, `evaluation_config.json`, a log, six
confusion matrices, and six classification reports. All six model-resolution
rows and all recorded numeric metrics matched the original Stage 7 table
exactly in the saved Stage 11 output. A prior audit note reports a fresh
Windows comparison, but its scratch output and run log are not retained here,
so that additional check cannot be independently inspected from this
repository. The existing `stage7_clean/` output directory is protected from
overwrite.

## Stage 8 full corruption reproduction

**Windows PowerShell (`MedMNIST-main\venv313`):**

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
$env:PYTHONPATH="..\MedMNIST-main"
..\MedMNIST-main\venv313\Scripts\python.exe scripts\evaluate_corruptions.py `
  --full `
  --baseline-config configs\baseline.yaml `
  --corruption-config configs\corruptions.yaml `
  --output-dir results\stage11_reproducibility\stage8_corruptions_new
```

**WSL / Bash (original Stage 11 command):**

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
`1.0957703265535024e-05` (`0.9105906202060049` on WSL vs.
`0.9105796625027394` in original Windows Stage 8). Accuracy, balanced
accuracy, precision, recall, specificity, and F1 match exactly. This reflects
cross-platform floating-point rounding/ties rather than a change in model
performance; see [Stage 10 README](../stage10_per_image_predictions/README.md)
for the full pair-level comparison between the Windows and WSL Stage 10 runs.
Note that full `evaluate_corruptions.py --full` was not re-run on Windows
during the audit (only its overwrite guard and the disputed MobileNet 28×28
Gaussian blur s2 condition were executed). Stage 11 has no standalone validator
script; its existing output directories are protected from overwrite.

For another reproduction, choose a new, nonexistent `--output-dir` for each
command. The exact environment and checkpoint references are in each output's
`evaluation_config.json` or `experiment_metadata.json`.
