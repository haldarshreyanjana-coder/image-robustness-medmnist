# Stage 14 final validation checklist

## Preservation and organisation

- [x] Stage 1–9 result paths remain in place; no original result file was moved.
- [x] Original Stage 7 clean and Stage 8 full-evaluation outputs remain unchanged.
- [x] Stage 10–13 outputs remain grouped in their existing stage-specific directories.
- [x] Stage 11 reproduction outputs are documented as separate copies of Stage 7/8 results.
- [x] Stage 10 aggregate metrics and Stage 13 PNG/PDF pairs are documented as derived/alternate-format outputs, not independent experiments.
- [x] The missing Stage 10 `metadata.json` is stated; no metadata was reconstructed.
- [x] Generated Python bytecode caches were removed; no source, checkpoint, dataset, or scientific result file was deleted.

## Scientific inputs and protocol

- [x] `configs/baseline.yaml` and `configs/corruptions.yaml` are identified in the root README.
- [x] Training seed 42, corruption base seed 42 and per-image formula, and bootstrap seed 20261230 are recorded.
- [x] The six baseline checkpoint references, official dataset sizes, split counts, label mapping, and test-loader ordering are recorded.
- [x] Stage 7/8 evaluation settings, CPU environment versions, current WSL versions, and the unrecorded original Pillow version are distinguished accurately.
- [x] Exact Stage 7/8 and Stage 10–13 execution and validation commands are documented, including output-directory refusal behavior.
- [x] The known Stage 8 ROC-AUC discrepancy is recorded with both values, exact difference, comparison scope, and limitation that Stage 8 per-image probabilities are unavailable.

## Output validation

- [x] Stage 10 prediction row, aggregate row, and metric-comparison counts were checked.
- [x] Stage 11 has six clean rows and 120 corruption rows; Stage 7 matches exactly and Stage 8 has only the recorded AUC difference.
- [x] Stage 12 validation passed: 126 conditions, 78,624 prediction rows, 585 paired contrasts, 10,000 replicates, fixed seed, and exact accuracy/balanced-accuracy reconciliation.
- [x] Stage 13 validation passed: six figures, each with 300-dpi PNG and vector PDF exports; Stage 12 paired intervals are used only for the contrasts they represent.
- [x] Final read-only cross-stage audit passed; no tracked result file changed.

Final audit command:

```bash
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python results/stage14_final_organisation/validate_final.py
```

Stage-specific validators:

```bash
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python results/stage12_statistical_analysis/validate_outputs.py
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python results/stage13_visualisations/validate_outputs.py
```
