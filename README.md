# Image Robustness Analysis of Pneumonia Classification Models

A deep learning research project investigating the effects of image resolution and image corruption on the robustness of pneumonia classification models using the PneumoniaMNIST dataset.

## Overview

Medical image classification models may perform well on clean images but experience performance degradation when image quality changes.

This project investigates this problem by evaluating two deep learning architectures at different image resolutions and under multiple synthetic image corruption conditions.

The primary objective is to understand whether higher image resolution consistently improves classification performance and whether models that perform well on clean images also remain reliable under corrupted conditions.

## Research Objectives

- Evaluate pneumonia classification models at different image resolutions.
- Compare clean-image classification performance across model architectures.
- Investigate the effects of different image corruptions.
- Analyse performance changes across corruption severity levels.
- Compare clean performance with mean performance under corrupted conditions.
- Examine the relationship between image resolution and model robustness.

## Dataset

**PneumoniaMNIST — MedMNIST**

- Task: Binary image classification.
- Class 0: Normal.
- Class 1: Pneumonia.
- Image resolutions: 28 × 28, 64 × 64 and 128 × 128.
- Official training, validation and test splits.

Dataset source: [MedMNIST](https://medmnist.com/)

## Models

Two architectures are investigated:

1. **Custom CNN** — A custom three-stage convolutional neural network designed for grayscale image classification.
2. **MobileNetV3-Small** — A lightweight convolutional neural network adapted for single-channel grayscale images and binary classification.

Both architectures are evaluated at all three resolutions, producing six model-resolution combinations.

## Experimental Methodology

The experiments are organised into several stages:

| Stage | Description |
|---|---|
| Stages 1–6 | Dataset verification, model implementation, and baseline training (seed 42) |
| Stage 7 | Clean test evaluation on official PneumoniaMNIST test split |
| Stage 8 | Corruption robustness evaluation (4 corruptions × 5 severities × 6 configurations) |
| Stage 9 | Descriptive statistical and visual analysis of Stage 7/8 metrics |
| Stage 10 | Per-image prediction extraction (78,624 image-condition records) |
| Stage 11 | Independent CPU reproduction of Stages 7 and 8 |
| Stage 12 | Paired, label-stratified bootstrap confidence intervals (10,000 replicates, seed `20261230`) |
| Stage 13 | Publication-quality figures (PNG 300 dpi and vector PDF) |
| Stage 14 | Final organisation, preservation audit, and reproducibility checklist |
| Stage 15 | Additional experiment assessment and final technical review |

### Image Corruptions

Four corruption types are evaluated, each at five severity levels.

- Gaussian Noise
- Gaussian Blur
- Contrast Reduction
- Speckle Noise

This produces 20 corrupted conditions for each model-resolution combination and **120 corrupted evaluation conditions overall**.

## Evaluation Metrics

The experiments record:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Area Under the ROC Curve (AUC)

Balanced accuracy is used to compare performance across the two classes.

## Key Experimental Findings

The Stage 9 analysis validated all six clean evaluation configurations and all 120 corrupted conditions. Each corruption evaluation used 624 test images.

### Clean and Corrupted Performance

| Model | Resolution | Clean Balanced Accuracy | Mean Corrupted Balanced Accuracy |
|---|---:|---:|---:|
| Custom CNN | 28 × 28 | 79.36% | 72.81% |
| Custom CNN | 64 × 64 | 80.98% | **77.07%** |
| Custom CNN | 128 × 128 | **86.24%** | 65.80% |
| MobileNetV3-Small | 28 × 28 | 80.47% | 68.90% |
| MobileNetV3-Small | 64 × 64 | 82.74% | 60.67% |
| MobileNetV3-Small | 128 × 128 | 74.32% | 59.50% |

### Observations

- Custom CNN at 128 × 128 achieved the highest clean balanced accuracy of 86.24%.
- Custom CNN at 64 × 64 achieved the highest mean corrupted balanced accuracy of 77.07%.
- The strongest clean-performing configuration was not the strongest under the evaluated corruption conditions.
- Higher resolution did not consistently improve robustness.
- Contrast reduction produced the lowest mean balanced accuracy at severity level 5 among the four evaluated corruption types.

These findings are descriptive and apply to the experimental configurations in this study.

## Project Structure

```text
Image-Robustness-MedMNIST/
│
├── MedMNIST-main/
│   ├── medmnist/
│   ├── examples/
│   ├── assets/
│   ├── requirements.txt
│   ├── setup.py
│   └── README.md
│
├── pneumonia-resolution-study/
│   ├── configs/
│   ├── checkpoints/
│   ├── results/
│   │   ├── analysis/
│   │   │   └── stage9/
│   │   ├── corruption_robustness/
│   │   │   ├── full_evaluation/
│   │   │   ├── smoke_test/
│   │   │   ├── smoke_test_preflight2/
│   │   │   └── visual_verification/
│   │   ├── logs/
│   │   ├── metadata/
│   │   ├── stage10_per_image_predictions/
│   │   │   ├── extraction/
│   │   │   └── extraction_windows_py313/
│   │   ├── stage11_reproducibility/
│   │   │   ├── stage7_clean/
│   │   │   └── stage8_corruptions/
│   │   ├── stage12_statistical_analysis/
│   │   │   └── tables/
│   │   ├── stage13_visualisations/
│   │   │   ├── figures/
│   │   │   └── figures_fixed/
│   │   ├── stage14_final_organisation/
│   │   ├── stage15_additional_experiment_assessment/
│   │   ├── test_evaluation/
│   │   │   └── baseline_test_evaluation/
│   │   ├── training_history/
│   │   ├── README.md
│   │   └── STAGE14_FINAL_VALIDATION_CHECKLIST.md
│   ├── scripts/
│   ├── src/
│   │   └── models/
│   └── README.md
│
├── runSetup.py
└── .gitignore
```

## Technologies

- Python
- PyTorch
- Torchvision
- MedMNIST
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Research Results and Reproducibility

The repository contains the experimental materials required to inspect the study, including:

- Trained model checkpoints
- Training histories
- Experimental configuration files
- Clean test evaluation results
- Corruption evaluation metrics
- Classification reports and confusion matrices
- Statistical analysis reports
- Research figures and tables
- Per-image predictions and class probabilities (Stage 10: original WSL `extraction/` and complete Windows `extraction_windows_py313/`)
- Independent CPU reproductions of Stages 7 and 8 (Stage 11)
- Paired, label-stratified bootstrap confidence intervals (Stage 12)
- Publication-quality PNG/PDF figures (Stage 13: original `figures/` and corrected `figures_fixed/` with `"Clean"` points restored in Figures 2, 3 and 6)
- Cross-stage audit and checklist (Stage 14) and additional experiment assessment (Stage 15)
- Experiment metadata and logs

The Stage 9 analysis uses previously generated Stage 7 and Stage 8 evaluation results and does not retrain or retune models. Stage 10 subsequently extracted the 78,624 per-image predictions and probabilities, enabling Stage 12's paired, label-stratified bootstrap analysis (10,000 replicates, seed `20261230`).

## Limitations

- Only two model architectures were investigated.
- Each model-resolution configuration used one training seed (42), so bootstrap intervals capture test-image sampling uncertainty for fixed checkpoints, not training-run variability.
- Experiments were conducted using one dataset and its official test split.
- Only four synthetic corruption types were evaluated.
- Stage 9 itself did not calculate paired bootstrap confidence intervals because per-image outputs were not yet available when Stage 9 ran; Stage 12 subsequently computed paired bootstrap intervals from Stage 10's saved per-image predictions (without multiplicity-adjusted hypothesis tests).
- One isolated ROC-AUC discrepancy (`1.0957703265535024e-05` for MobileNet 28×28, Gaussian blur severity 2) exists between the original Windows Stage 8 output (`0.9105796625027394`) and the WSL Stage 10/11 reproduction (`0.9105906202060049`). Comparing the Windows (`extraction_windows_py313/`) and WSL (`extraction/`) Stage 10 runs showed zero predicted-class differences across all 78,624 rows; this reflects cross-platform floating-point rounding/ties, not a change in model performance. Original Stage 8 did not save per-image probabilities. See [Stage 10 README](pneumonia-resolution-study/results/stage10_per_image_predictions/README.md) for the full pair-level explanation.

The findings should therefore be interpreted as descriptive experimental results, not as proof of general clinical performance.

## Documentation

For detailed dataset preparation, model training, evaluation and experiment instructions, see:

**[Pneumonia Resolution Study — Detailed README](pneumonia-resolution-study/README.md)**

For information about the MedMNIST dataset library, see:

**[MedMNIST Documentation](MedMNIST-main/README.md)**

## Repository

[Image-Robustness-MedMNIST on GitHub](https://github.com/haldarshreyanjana-coder/image-robustness-medmnist)

---

*This project is intended for academic research and experimentation. It is not a clinically validated diagnostic system.*
