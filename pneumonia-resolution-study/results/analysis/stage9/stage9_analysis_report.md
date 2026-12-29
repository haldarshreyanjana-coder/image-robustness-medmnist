# Stage 9: Statistical Analysis and Research Findings

## A. Experimental overview

This read-only analysis uses the Stage 7 clean test metrics and Stage 8 corruption metrics. It includes six model-resolution combinations, four separate corruptions, and five severities per corruption: 120 corrupted conditions. Every saved corruption row reports 624 test images. The Stage 8 checkpoint evaluation used the official test split, with class 0 normal and class 1 pneumonia. No models were trained, retuned, or reevaluated during Stage 9.

The clean baseline file contains six rows. Input validation confirmed all required model-resolution-corruption-severity keys, all metric values are finite and within [0,1], and the copied Stage 8 clean reference agrees with Stage 7 test metrics to numerical precision. The Stage 8 directory also contains aggregate per-model-resolution and corruption-severity summaries and confusion matrices from the clean evaluation. Its `clean_and_corrupted_comparison.csv` has 126 data rows but a duplicated `condition_type` header; this Stage 9 analysis did not rely on that malformed combined file and instead read the separate valid Stage 7 and Stage 8 metric tables.

## B. Main findings

Mean corrupted metrics below average across all 20 corruption/severity conditions for each pair. Declines are descriptive and are not inferential claims.

| Model | Resolution | Clean accuracy | Clean balanced accuracy | Mean corrupted accuracy | Mean corrupted balanced accuracy | Decline (pp) | Relative decline |
|---|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 28×28 | 84.13% | 79.36% | 78.65% | 72.81% | 6.54 | 8.25% |
| Custom CNN | 64×64 | 85.10% | 80.98% | 81.63% | 77.07% | 3.91 | 4.83% |
| Custom CNN | 128×128 | 88.14% | 86.24% | 70.08% | 65.80% | 20.44 | 23.70% |
| MobileNetV3-Small | 28×28 | 85.10% | 80.47% | 72.47% | 68.90% | 11.57 | 14.38% |
| MobileNetV3-Small | 64×64 | 86.54% | 82.74% | 61.53% | 60.67% | 22.06 | 26.67% |
| MobileNetV3-Small | 128×128 | 80.29% | 74.32% | 63.36% | 59.50% | 14.81 | 19.93% |

The strongest clean balanced accuracy was 86.24% (Custom CNN, 128×128); the weakest was 74.32% (MobileNetV3-Small, 128×128). The highest mean corrupted balanced accuracy was 77.07% (Custom CNN, 64×64); the lowest was 59.50% (MobileNetV3-Small, 128×128). The clean and corrupted winners differ, so clean balanced accuracy alone does not identify the strongest mean-corruption result in this six-pair comparison.

## C. Resolution effects

For the Custom CNN, clean balanced accuracy rises across the tested resolutions: 28×28 79.36%, 64×64 80.98%, and 128×128 86.24%. Its mean corrupted balanced accuracy instead peaks at 64×64 (77.07%) and is lower at 128×128 (65.80%).

For MobileNetV3-Small, clean balanced accuracy peaks at 64×64 (82.74%) and is lower at 128×128 (74.32%). Its mean corrupted balanced accuracy is highest at 28×28 (68.90%) and lower at 64×64 and 128×128. Thus, within these runs, resolution patterns differ by architecture. Higher resolution does not consistently improve clean performance or corruption robustness. This is descriptive evidence of an architecture-dependent pattern, not proof of an interaction in a broader population.

## D. Corruption effects

Six-pair mean balanced accuracy by corruption and severity:

| Corruption | S1 | S2 | S3 | S4 | S5 |
|---|---:|---:|---:|---:|---:|
| Gaussian Noise | 81.42% | 79.20% | 72.29% | 67.66% | 66.50% |
| Gaussian Blur | 76.29% | 68.68% | 63.69% | 58.96% | 54.96% |
| Contrast Reduction | 77.36% | 69.82% | 62.04% | 56.22% | 54.02% |
| Speckle Noise | 80.71% | 71.32% | 67.81% | 62.18% | 58.06% |

At severity 5, contrast reduction had the lowest six-pair mean balanced accuracy (54.02%), followed by Gaussian blur (54.96%), speckle noise (58.06%), and Gaussian noise (66.50%). This ordering is specific to the configured synthetic corruptions and severity values. - **Gaussian Noise:** six-pair mean balanced accuracy was 81.42% at severity 1 and 66.50% at severity 5 (decline 14.92 points). Best mean-across-severity pair: Custom CNN 64×64 (82.14%); weakest: MobileNetV3-Small 128×128 (62.57%). - **Gaussian Blur:** six-pair mean balanced accuracy was 76.29% at severity 1 and 54.96% at severity 5 (decline 21.32 points). Best mean-across-severity pair: Custom CNN 64×64 (71.82%); weakest: MobileNetV3-Small 128×128 (56.54%). - **Contrast Reduction:** six-pair mean balanced accuracy was 77.36% at severity 1 and 54.02% at severity 5 (decline 23.33 points). Best mean-across-severity pair: Custom CNN 64×64 (77.01%); weakest: MobileNetV3-Small 128×128 (58.51%). - **Speckle Noise:** six-pair mean balanced accuracy was 80.71% at severity 1 and 58.06% at severity 5 (decline 22.64 points). Best mean-across-severity pair: Custom CNN 28×28 (77.44%); weakest: MobileNetV3-Small 64×64 (57.79%).

Across resolutions, the larger architecture-level severity-1-to-5 decline in speckle noise occurred for MobileNetV3-Small (26.37 pp averaged over resolutions); the smaller was Custom CNN (5.64 pp) for gaussian noise. Averaged over all four corruptions, the severity-1-to-5 decline was 17.14 pp for Custom CNN and 23.97 pp for MobileNetV3-Small. These are descriptive summaries and do not imply a universal architecture ranking; per-resolution values are in the separate corruption tables.

## E. Severity effects

The six-pair mean balanced accuracy declines from severity 1 to 5 for each corruption. Individual curves are not always monotonic: 8 of 24 model-resolution-corruption curves contain at least one upward step. For example, Custom CNN at 64×64 under Gaussian noise increases from 80.85% at S1 to 83.46% at S5, while Custom CNN at 128×128 under Gaussian noise falls from 86.67% at S2 to 69.32% at S3 and then rebounds to 70.26% at S5. These fluctuations show that severity response depends on model, resolution, and corruption and is not uniformly linear. `severity_trends_all_combinations.csv` reports the five observations, adjacent changes, least-squares descriptive slope, fit R-squared, maximum deviation from the line, and any upward steps. The slope is a compact description over only five ordered levels; it is not a mechanistic model.

## F. Statistical reliability

No paired bootstrap confidence intervals or significance tests were calculated. Stage 7 and Stage 8 contain aggregate metrics and confusion-matrix counts, but no per-image labels, predictions, or class-1 probabilities. Aggregate scores cannot recover which individual test images changed predictions between clean and corrupted conditions, so a valid paired bootstrap cannot be reconstructed. The 120 conditions reuse the same underlying test images and were not treated as independent datasets.

Valid paired bootstrap analysis would require stable per-image official labels and per-image predictions/probabilities for every model-resolution-condition. The same image indices must be resampled jointly across the compared conditions. Until those outputs exist, all observed differences and severity trends here are descriptive, with no confidence intervals or p-values.

## G. Research implications

The observed pattern suggests that the resolution associated with the strongest clean result need not be the one with the strongest average performance under the tested corruptions. For the Custom CNN, 128×128 gives the best clean balanced accuracy, while 64×64 has its highest mean corrupted balanced accuracy. For MobileNetV3-Small, 64×64 is strongest on clean balanced accuracy, while 28×28 has its highest corrupted mean. This supports investigating architecture-by-resolution behavior in this experiment, but one seed and aggregate-only outcomes limit the strength of the conclusion.

## H. Limitations

- Only two architectures were studied.
- Each architecture-resolution setting used one training seed (42); run-to-run variability is unknown.
- Results come from one dataset, PneumoniaMNIST, and one official test split.
- Only four corruption types were evaluated.
- Corruptions are synthetically generated. Severity settings were not calibrated against real clinical or scanner conditions.
- The official test set is finite and class-imbalanced; results may not transfer to other populations, institutions, devices, or prevalence levels.
- Per-image predictions, labels, and probabilities were not saved for Stage 8, preventing valid paired bootstrap confidence intervals and paired significance testing.
- The means across corruption conditions are summaries of this fixed suite, not independent replications or estimates of a natural corruption distribution.
- No clinical applicability or novelty claim is established by these experiments.

## I. Preliminary conclusion

The results provide **descriptive evidence** that the resolution pattern differs between Custom CNN and MobileNetV3-Small: clean and corrupted performance peak at different resolutions, and the direction is not consistent across architectures. The results do not establish statistical significance or generalize beyond this dataset, seed, and corruption suite. Higher resolution did not consistently improve robustness.

## Outputs and reproducibility

The aggregate input table is Stage 8 `corruption_metrics.csv`; clean metrics are from Stage 7 `test_metrics.csv`. Derived tables, figures, input hashes, software versions, and analysis methods are saved alongside this report. Previous stage outputs were read only.
