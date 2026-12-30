#!/usr/bin/env python3
"""Read-only cross-stage file, metric, metadata, and preservation audit."""

from __future__ import annotations

import csv
import json
import math
import struct
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def key_stage8(row: dict[str, str]) -> tuple[str, int, str, int]:
    return row["model"], int(row["resolution"]), row["corruption"], int(row["severity"])


def main() -> None:
    required = [
        "configs/baseline.yaml", "configs/corruptions.yaml",
        "results/test_evaluation/baseline_test_evaluation/test_metrics.csv",
        "results/corruption_robustness/full_evaluation/corruption_metrics.csv",
        "results/analysis/stage9/stage9_analysis_report.md",
        "results/stage10_per_image_predictions/extraction/predictions.csv",
        "results/stage10_per_image_predictions/extraction/aggregate_metrics.csv",
        "results/stage10_per_image_predictions/extraction/reference_metric_comparison.csv",
        "results/stage11_reproducibility/stage7_clean/test_metrics.csv",
        "results/stage11_reproducibility/stage8_corruptions/corruption_metrics.csv",
        "results/stage12_statistical_analysis/validation_summary.json",
        "results/stage13_visualisations/validation_summary.json",
        "results/STAGE14_FINAL_VALIDATION_CHECKLIST.md",
    ]
    missing = [item for item in required if not (ROOT / item).is_file()]
    assert not missing, f"Missing required preserved or new file(s): {missing}"
    checkpoints = [
        ROOT / "checkpoints" / "baseline" / model / f"{model}_size{resolution}_seed42.pt"
        for model in ("custom_cnn", "mobilenet") for resolution in (28, 64, 128)
    ]
    assert all(path.is_file() for path in checkpoints)

    stage10_predictions = rows(RESULTS / "stage10_per_image_predictions/extraction/predictions.csv")
    assert len(stage10_predictions) == 78_624
    aggregates = rows(RESULTS / "stage10_per_image_predictions/extraction/aggregate_metrics.csv")
    assert len(aggregates) == 126
    comparison = rows(RESULTS / "stage10_per_image_predictions/extraction/reference_metric_comparison.csv")
    assert len(comparison) == 882
    failed = [row for row in comparison if row["within_tolerance"].lower() == "false"]
    assert len(failed) == 1
    mismatch = failed[0]
    assert (mismatch["model"], int(mismatch["resolution"]), mismatch["corruption"], int(mismatch["severity"]), mismatch["metric"]) == (
        "mobilenet", 28, "gaussian_blur", 2, "roc_auc_pneumonia_probability"
    )
    assert math.isclose(float(mismatch["absolute_difference"]), 1.0957703265535024e-05, rel_tol=0, abs_tol=1e-16)
    assert not (RESULTS / "stage10_per_image_predictions/extraction/metadata.json").exists()

    old_clean = rows(RESULTS / "test_evaluation/baseline_test_evaluation/test_metrics.csv")
    new_clean = rows(RESULTS / "stage11_reproducibility/stage7_clean/test_metrics.csv")
    assert len(old_clean) == len(new_clean) == 6
    clean_index = {(r["model"], int(r["resolution"])): r for r in new_clean}
    clean_fields = [field for field in old_clean[0] if field != "checkpoint_path"]
    for row in old_clean:
        reproduced = clean_index[(row["model"], int(row["resolution"]))]
        for field in clean_fields:
            if field in {"model", "checkpoint_path"}:
                assert row[field] == reproduced[field], ("Stage 7 mismatch", field, row[field], reproduced[field])
            else:
                assert float(row[field]) == float(reproduced[field]), ("Stage 7 mismatch", field, row[field], reproduced[field])

    old_corrupt = rows(RESULTS / "corruption_robustness/full_evaluation/corruption_metrics.csv")
    new_corrupt = rows(RESULTS / "stage11_reproducibility/stage8_corruptions/corruption_metrics.csv")
    assert len(old_corrupt) == len(new_corrupt) == 120
    reproduced_index = {key_stage8(row): row for row in new_corrupt}
    all_fields = [field for field in old_corrupt[0] if field not in {"model", "resolution", "corruption", "severity"}]
    differences = []
    for row in old_corrupt:
        other = reproduced_index[key_stage8(row)]
        for field in all_fields:
            diff = abs(float(row[field]) - float(other[field]))
            if diff:
                differences.append((key_stage8(row), field, diff))
    assert differences == [(("mobilenet", 28, "gaussian_blur", 2), "roc_auc_pneumonia_probability", 1.0957703265535024e-05)]

    stage12 = json.loads((RESULTS / "stage12_statistical_analysis/validation_summary.json").read_text(encoding="utf-8"))
    assert stage12["status"] == "complete" and stage12["bootstrap_replicates"] == 10_000
    assert stage12["bootstrap_seed"] == 20261230 and stage12["validation"]["prediction_rows"] == 78_624
    assert max(stage12["validation"]["stage10_aggregate_max_abs_difference"].values()) == 0
    assert max(stage12["validation"]["stage11_reproduction_max_abs_difference"]["stage7_clean"].values()) == 0
    assert max(stage12["validation"]["stage11_reproduction_max_abs_difference"]["stage8_corruptions"].values()) == 0

    stage13 = json.loads((RESULTS / "stage13_visualisations/validation_summary.json").read_text(encoding="utf-8"))
    assert stage13["figure_count"] == 6 and stage13["formats"] == ["PNG, 300 dpi", "PDF, vector"]
    figures = RESULTS / "stage13_visualisations/figures"
    assert len(list(figures.glob("*.png"))) == len(list(figures.glob("*.pdf"))) == 6
    for png in figures.glob("*.png"):
        with png.open("rb") as stream:
            header = stream.read(24)
        assert header[:8] == b"\x89PNG\r\n\x1a\n", png
        width, height = struct.unpack(">II", header[16:24])
        assert width >= 4000 and height >= 2900, (png, width, height)
    for pdf in figures.glob("*.pdf"):
        assert pdf.read_bytes()[:5] == b"%PDF-", pdf

    changed_tracked_results = subprocess.run(
        ["git", "diff", "--name-only", "--", "results"], cwd=ROOT,
        check=True, text=True, capture_output=True,
    ).stdout.strip()
    assert not changed_tracked_results, f"Tracked result files were modified: {changed_tracked_results}"
    caches = list((ROOT / "src").rglob("*.pyc"))
    assert not caches, f"Python bytecode caches remain: {caches}"

    print("PASS: all six seed-42 checkpoints and original Stage 7–9 anchor files are present.")
    print("PASS: Stage 10 has 78,624 predictions, 126 aggregates, and the single documented AUC mismatch; metadata absence is recorded.")
    print("PASS: Stage 11 reproductions have 6 clean rows and 120 corruption rows; the only difference is the documented AUC value.")
    print("PASS: Stage 12 bootstrap settings and exact balanced-accuracy/accuracy reconciliations are intact.")
    print("PASS: all six Stage 13 PNG/PDF pairs are readable and high resolution.")
    print("PASS: no tracked results files changed and no Python bytecode caches remain.")


if __name__ == "__main__":
    main()
