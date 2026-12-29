# Bootstrap analysis status

Paired bootstrap confidence intervals were not computed. The saved Stage 7 and Stage 8 files contain aggregate metrics and confusion-matrix counts, but no per-image labels, predictions, or class-1 probabilities. These summaries cannot recover the within-image pairing needed for valid clean-versus-corrupted or model-versus-model bootstrap comparisons. No synthetic predictions or confidence intervals were created.

For valid paired bootstrap analysis, save the official test labels and each model-condition's per-image predicted class and class-1 probability, in a stable sample order, then resample the same test-image indices jointly across the compared conditions.
