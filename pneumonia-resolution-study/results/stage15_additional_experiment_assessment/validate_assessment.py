#!/usr/bin/env python3
"""Read-only checks for Stage 15 claims against saved project evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
REPORT = Path(__file__).with_name("README.md")


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    report = REPORT.read_text(encoding="utf-8")
    assert "single-seed benchmark study" in report
    assert "10,000" in report and "20261230" in report
    assert "Unnecessary for the current question; optional future work." in report
    assert "multiple prespecified training seeds" in report

    predictions = csv_rows(RESULTS / "stage10_per_image_predictions/extraction/predictions.csv")
    aggregates = csv_rows(RESULTS / "stage10_per_image_predictions/extraction/aggregate_metrics.csv")
    comparisons = csv_rows(RESULTS / "stage10_per_image_predictions/extraction/reference_metric_comparison.csv")
    assert len(predictions) == 78_624
    assert len(aggregates) == 126
    assert len(comparisons) == 882
    mismatches = [row for row in comparisons if row["within_tolerance"].lower() == "false"]
    assert len(mismatches) == 1
    mismatch = mismatches[0]
    assert (mismatch["model"], mismatch["resolution"], mismatch["corruption"], mismatch["severity"], mismatch["metric"]) == (
        "mobilenet", "28", "gaussian_blur", "2", "roc_auc_pneumonia_probability"
    )
    assert abs(float(mismatch["absolute_difference"]) - 1.0957703265535024e-05) < 1e-16

    stage12 = json.loads((RESULTS / "stage12_statistical_analysis/validation_summary.json").read_text(encoding="utf-8"))
    assert stage12["status"] == "complete"
    assert stage12["bootstrap_replicates"] == 10_000
    assert stage12["bootstrap_seed"] == 20261230
    assert stage12["validation"]["prediction_rows"] == 78_624

    stage13 = json.loads((RESULTS / "stage13_visualisations/validation_summary.json").read_text(encoding="utf-8"))
    assert stage13["figure_count"] == 6
    assert stage13["formats"] == ["PNG, 300 dpi", "PDF, vector"]

    assert (RESULTS / "STAGE14_FINAL_VALIDATION_CHECKLIST.md").is_file()
    assert (RESULTS / "stage14_final_organisation/validate_final.py").is_file()
    print("PASS: Stage 10 prediction, aggregate, and comparison counts and the sole AUC discrepancy match the assessment.")
    print("PASS: Stage 12 bootstrap seed, replicate count, and prediction coverage match the saved validation summary.")
    print("PASS: Stage 13 six-figure export validation and Stage 14 audit artifacts are present.")
    print("PASS: assessment records the single-seed scope and recommendation without modifying upstream evidence.")


if __name__ == "__main__":
    main()
