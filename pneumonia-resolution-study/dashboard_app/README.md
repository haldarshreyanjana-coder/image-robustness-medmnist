# Pneumonia Robustness Research Dashboard

A local, read-only Flask dashboard for the saved results in `../results/`. It does not import the training/evaluation code, access checkpoints, rerun experiments, or write to research outputs. The dashboard reads the selected CSV, JSON, Markdown, PNG and PDF artifacts directly from their explicit Stage 7, Stage 8, Stage 9, Stage 12, Stage 13 and Stage 15 paths.

## Requirements

- Windows 10/11
- Python 3.10 or newer
- PowerShell

Flask, PyTorch, and torchvision are required for the dashboard and checkpoint inference. The pinned PyTorch versions match the project's recorded Windows environment. Dashboard charts are rendered in the browser with JavaScript and Canvas; no chart package or external data service is needed. The stylesheet optionally loads DM Sans and Manrope from Google Fonts; if offline, the system sans-serif fallback is used.

## Install and run (Windows PowerShell)

Open PowerShell and run these commands from the repository root. The isolated environment installs the three dependencies, including the CPU/GPU wheel selected by pip for the machine:

```powershell
Set-Location ".\pneumonia-resolution-study\dashboard_app"
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

If PowerShell blocks activation in the current session, use the venv's Python directly instead (no execution-policy change is needed):

```powershell
Set-Location ".\pneumonia-resolution-study\dashboard_app"
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open <http://127.0.0.1:5000/> in a browser. The local server binds to loopback and Flask debug/reload mode is disabled. Stop it with **Ctrl+C**.

The dashboard expects the original sibling `results` and `checkpoints` directories to remain in place. It serves only the named Stage 13 `figures_fixed` PNG/PDF artifacts through an allowlisted route. Uploaded files are held in memory for inference and are not saved. There are no edit, training, or result-generation routes.

## Pages

- **Overview** — study design, saved-result counts, clean vs mean-corrupted view.
- **Model comparison** — Stage 7 clean test metrics, with validation metrics clearly shown in separate columns.
- **Resolution analysis** — interactive clean/mean-corrupted comparison by model and resolution, with Stage 12 context.
- **Corruption analysis** — interactive severity profiles and filterable Stage 8 condition-level results.
- **Statistical analysis** — Stage 12 paired bootstrap contrasts, intervals and validation metadata.
- **Research visualisations** — corrected Stage 13 figure previews and vector PDF links.
- **Findings and limitations** — documented Stage 9 findings and Stage 15 scope limitations.
- **Live X-ray prediction** — memory-only PNG/JPG upload and inference through one selected model/resolution or all six baseline checkpoints.

## Data provenance

- Clean metrics: `../results/test_evaluation/baseline_test_evaluation/test_metrics.csv`; the adjacent `evaluation.log` records successful completion for all six Stage 7 test evaluations.
- Corruption condition results: `../results/corruption_robustness/full_evaluation/corruption_metrics.csv` and its model/resolution summary CSV.
- Point estimates and paired contrast tables: `../results/stage12_statistical_analysis/tables/` and `validation_summary.json`.
- Research figures: `../results/stage13_visualisations/figures_fixed/` (corrected export with clean baselines restored in Figures 2, 3 and 6).
- Findings and limitations: Stage 9 report and Stage 15 assessment.

The clean metrics page intentionally labels `accuracy` / `balanced_accuracy` as **test** metrics and `validation_accuracy` / `validation_balanced_accuracy` as **validation** metrics. The Stage 7 log corroborates the test accuracy, balanced accuracy and ROC-AUC for all six models.

## Live prediction notes

Inference instantiates `CustomCNN` and `MobileNetV3Small` from the original `src/models` classes, applies the configured dropout values from `configs/baseline.yaml`, loads the six seed-42 checkpoint state dictionaries strictly, calls `eval()`, and displays the class selected by `argmax(softmax(logits))` with both class probabilities. Inputs are oriented by EXIF metadata, converted to one-channel grayscale, resized with torchvision bilinear antialiasing to the selected checkpoint resolution, and converted to float32 `[0, 1]` tensors. The original evaluation instead uses the official MedMNIST image at its native selected resolution, then grayscale and `ToTensor()`; the dashboard resize step adapts arbitrary user uploads and is disclosed in the page.

Uploads must be real PNG or JPEG files (maximum 10 MB); oversized, invalid, mismatched-extension and unreasonable-dimension images are rejected. Missing checkpoints or per-model inference failures are shown in the output instead of stopping the remaining all-six comparison. Predictions are experimental outputs, not medical diagnoses.
