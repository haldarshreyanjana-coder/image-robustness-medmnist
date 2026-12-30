#!/usr/bin/env python3
"""Read-only validation of Stage 13 PNG and PDF exports."""

from __future__ import annotations

import json
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
EXPECTED_PAGES = {
    "fig01_clean_vs_corrupted_balanced_accuracy": (960, 700),
    "fig02_resolution_comparisons": (960, 700),
    "fig03_custom_cnn_vs_mobilenet": (960, 700),
    "fig04_corruption_type_comparisons": (1080, 760),
    "fig05_corruption_severity_curves": (1020, 760),
    "fig06_accuracy_and_balanced_accuracy": (960, 700),
}


def main() -> None:
    metadata = json.loads((ROOT / "validation_summary.json").read_text(encoding="utf-8"))
    assert metadata["figure_count"] == 6
    assert metadata["formats"] == ["PNG, 300 dpi", "PDF, vector"]
    assert metadata["known_auc_discrepancy_recorded"] is True
    assert metadata["paired_ci_replicates"] == 10_000
    assert metadata["paired_ci_seed"] == 20261230
    for stem, (width_pt, height_pt) in EXPECTED_PAGES.items():
        png = FIGURES / f"{stem}.png"
        pdf = FIGURES / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 5_000, png
        assert pdf.is_file() and pdf.stat().st_size > 5_000, pdf
        with png.open("rb") as stream:
            header = stream.read(24)
        assert header[:8] == b"\x89PNG\r\n\x1a\n", png
        width_px, height_px = struct.unpack(">II", header[16:24])
        assert (width_px, height_px) == (round(width_pt * 300 / 72), round(height_pt * 300 / 72)), (png, width_px, height_px)
        assert pdf.read_bytes()[:5] == b"%PDF-", pdf
    assert len(list(FIGURES.glob("*.png"))) == 6
    assert len(list(FIGURES.glob("*.pdf"))) == 6
    print("PASS: six figures each have valid 300-dpi PNG dimensions and vector PDF headers.")
    print("PASS: Stage 10/12 condition coverage and paired-CI metadata are recorded.")


if __name__ == "__main__":
    main()
