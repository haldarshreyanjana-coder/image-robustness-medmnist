# Stage 10: per-image prediction extraction

Stage 10 applies the six saved baseline checkpoints to every official test
image at each native resolution under the clean condition and each configured
corruption/severity. It does not train models. Inference is CPU, evaluation
mode, batch size 32, zero workers. The official test loader is unshuffled and
retains all 624 test images per resolution.

## Saved files

The `extraction/` directory contains:

- `predictions.csv`: 78,624 image-condition records. Fields are `model`,
  `resolution`, `condition`, `corruption`, `severity`, `image_index`,
  `true_label`, `predicted_class`, `probability_class_0`,
  `probability_class_1`, and `corruption_seed`.
- `aggregate_metrics.csv`: the seven Stage 7/8 metrics recalculated for all
  126 model/resolution/condition groups.
- `reference_metric_comparison.csv`: those metrics compared with the original
  Stage 7 clean and Stage 8 corruption reference files.

`image_index` is the zero-based official test-split position. The extractor
checks exact condition/index coverage, label stability, class-probability
validity, and corruption seeds. Across resolutions, labels and index order
were checked to preserve the official test pairing.

## Reproduction

From the project directory, provide a new, nonexistent output directory:

```bash
PYTHONPATH=../MedMNIST-main ../.venv/bin/python scripts/extract_stage10_predictions.py \
  --baseline-config configs/baseline.yaml \
  --corruption-config configs/corruptions.yaml \
  --output-dir results/stage14_reproduction/stage10_extraction
```

The script defaults to this already-existing `extraction/` directory and
refuses to overwrite it. It also compares all seven metrics with the original
references at absolute tolerance `1e-12`.

## Current validation note

The current `extraction/` folder has the three CSV files listed above but no
`metadata.json`. The extraction code writes metadata only after reference
comparison succeeds. The comparison failed for one metric: MobileNet, 28×28,
Gaussian blur severity 2 ROC-AUC differed from the Stage 8 reference by
`1.0957703265535024e-05`. The CSV files were saved before that final failure;
the missing metadata was not reconstructed. Accuracy and balanced accuracy
match the Stage 10 aggregate and Stage 11 reproductions exactly. See the root
README and Stage 12 `validation_summary.json` for the original/reproduced AUC
values. No tolerance or source result was changed.
