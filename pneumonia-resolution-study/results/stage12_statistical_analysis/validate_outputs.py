#!/usr/bin/env python3
"""Read-only structural and numerical checks for Stage 12 output files."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED_CONTRASTS = {
    "clean_vs_corrupted.csv": 120,
    "resolution_contrasts.csv": 126,
    "architecture_contrasts.csv": 63,
    "corruption_type_contrasts.csv": 180,
    "severity_contrasts.csv": 96,
}


def main() -> None:
    metadata = json.loads((ROOT / "validation_summary.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "complete"
    assert metadata["bootstrap_replicates"] == 10_000
    assert metadata["bootstrap_seed"] == 20261230
    validation = metadata["validation"]
    assert validation["prediction_rows"] == 78_624
    assert validation["condition_count"] == 126
    assert validation["unique_indices_per_condition"] is True
    assert validation["labels_stable_within_resolution_across_conditions"] is True
    assert validation["labels_and_index_order_match_across_resolutions"] is True
    assert max(validation["stage10_aggregate_max_abs_difference"].values()) == 0
    assert max(validation["stage11_reproduction_max_abs_difference"]["stage7_clean"].values()) == 0
    assert max(validation["stage11_reproduction_max_abs_difference"]["stage8_corruptions"].values()) == 0

    total_contrasts = 0
    for filename, expected_contrasts in EXPECTED_CONTRASTS.items():
        path = ROOT / "tables" / filename
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == expected_contrasts * 2, (filename, len(rows))
        assert {row["metric"] for row in rows} == {"balanced_accuracy", "accuracy"}
        for row in rows:
            assert int(row["bootstrap_replicates"]) == 10_000
            assert int(row["bootstrap_seed"]) == 20261230
            for field in ("estimate_a", "estimate_b", "difference_a_minus_b", "ci95_lower", "ci95_upper"):
                assert math.isfinite(float(row[field])), (filename, field, row[field])
            difference = float(row["estimate_a"]) - float(row["estimate_b"])
            assert abs(difference - float(row["difference_a_minus_b"])) <= 1e-12
        total_contrasts += expected_contrasts

    with (ROOT / "tables" / "condition_point_estimates.csv").open(newline="", encoding="utf-8") as stream:
        point_rows = list(csv.DictReader(stream))
    assert len(point_rows) == 126
    assert all(math.isfinite(float(row[metric])) for row in point_rows for metric in ("balanced_accuracy", "accuracy"))
    assert total_contrasts == 585
    assert metadata["known_roc_auc_discrepancy"]["absolute_difference"] == 1.0957703265535024e-05
    print("PASS: input alignment, label checks, metric reconciliation, bootstrap metadata, finite CIs, and all table counts.")
    print("PASS: 126 point-estimate conditions; 585 paired contrasts; 1,170 metric rows; 10,000 replicates; seed 20261230.")


if __name__ == "__main__":
    main()
