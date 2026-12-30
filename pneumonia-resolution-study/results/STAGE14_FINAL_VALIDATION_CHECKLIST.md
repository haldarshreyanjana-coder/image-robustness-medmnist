# Stage 14 final validation checklist

## Preservation and organisation

- [x] Stage 1–9 result paths remain in place; no original result file was moved.
- [x] Original Stage 7 clean and Stage 8 full-evaluation outputs remain unchanged.
- [x] Stage 10–13 outputs remain grouped in their existing stage-specific directories.
- [x] Separate Windows Python 3.13 Stage 10 extraction (`extraction_windows_py313/`) is preserved alongside original WSL `extraction/`.
- [x] Corrected Stage 13 figures (`figures_fixed/`, with `"Clean"` points restored in Figures 2, 3 and 6) are preserved alongside original `figures/`.
- [x] Stage 11 reproduction outputs are documented as separate copies of Stage 7/8 results.
- [x] Stage 10 aggregate metrics and Stage 13 PNG/PDF pairs are documented as derived/alternate-format outputs, not independent experiments.
- [x] The missing Stage 10 `metadata.json` in original WSL `extraction/` is stated; no metadata was reconstructed for it. Complete metadata exists in the separate Windows `extraction_windows_py313/` run.
- [x] Leftover Python bytecode caches (10 `.pyc` files under `src/`) were removed on Windows; no source, checkpoint, dataset, or scientific result file was deleted.

## Scientific inputs and protocol

- [x] `configs/baseline.yaml` and `configs/corruptions.yaml` are identified in the root README.
- [x] Training seed 42, corruption base seed 42 and per-image formula, and bootstrap seed 20261230 are recorded.
- [x] The six baseline checkpoint references, official dataset sizes, split counts, label mapping, and test-loader ordering are recorded.
- [x] Stage 7/8 evaluation settings, CPU environment versions, current WSL versions, and the unrecorded original Pillow version are distinguished accurately.
- [x] Exact Stage 7/8 and Stage 10–13 execution and validation commands are documented, including output-directory refusal behavior.
- [x] The known Stage 8 ROC-AUC discrepancy is recorded with both values, exact difference, comparison scope, and limitation that Stage 8 per-image probabilities are unavailable.

## Output validation

- [x] Stage 10 prediction row, aggregate row, and metric-comparison counts were checked for both `extraction/` (WSL, 1 AUC mismatch) and `extraction_windows_py313/` (Windows, 0 mismatches, `metadata.json` complete).
- [x] Stage 11 has six clean rows and 120 corruption rows; the saved Stage 11 clean metrics match the Stage 7 table, and its corruption metrics contain the recorded AUC difference. A prior note reports a Windows clean comparison, but its scratch output and run log are not retained; the full Stage 8 script was not re-run on Windows.
- [x] Stage 12's saved validation summary records 126 conditions, 78,624 prediction rows, 585 paired contrasts, 10,000 replicates, fixed seed, and exact accuracy/balanced-accuracy reconciliation. Two in-memory contrast checks and a validator pass are reported in documentation but have no separate saved run record; `run_analysis.py` was not re-run in place due to fixed `tables/` overwrite protection.
- [x] Stage 13's original `figures/` has a validation summary and is the directory checked by `validate_outputs.py`. `figures_fixed/` has a generation summary; the README reports additional dimension, PDF-header, visual, and `"Clean"` point checks, but no independent validation record or visual-inspection record is stored.
- [ ] Stage 14 read-only cross-stage audit (`validate_final.py`): the checklist's earlier clean-WSL pass is a historical report without a saved run log. The audit has not been run for this review. Its clean-diff check will detect current tracked changes under `results/`; a later pass depends on all audit checks and is not guaranteed by committing alone.
- [ ] Stage 15 assessment validator (`validate_assessment.py`): a successful run is reported in documentation, but no run log is stored here.

**Windows PowerShell validator commands (run from `pneumonia-resolution-study/`):**

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
..\MedMNIST-main\venv313\Scripts\python.exe results\stage14_final_organisation\validate_final.py
..\MedMNIST-main\venv313\Scripts\python.exe results\stage12_statistical_analysis\validate_outputs.py
..\MedMNIST-main\venv313\Scripts\python.exe results\stage13_visualisations\validate_outputs.py
..\MedMNIST-main\venv313\Scripts\python.exe results\stage15_additional_experiment_assessment\validate_assessment.py
```

**WSL / Bash validator commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python results/stage14_final_organisation/validate_final.py
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python results/stage12_statistical_analysis/validate_outputs.py
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python results/stage13_visualisations/validate_outputs.py
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python results/stage15_additional_experiment_assessment/validate_assessment.py
```
