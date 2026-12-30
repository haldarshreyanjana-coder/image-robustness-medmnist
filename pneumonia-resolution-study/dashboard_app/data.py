"""Explicit, read-only loaders for curated study outputs."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


def _csv(results: Path, relative: str) -> list[dict]:
    path = results / relative
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _json(results: Path, relative: str) -> dict:
    with (results / relative).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _number_rows(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    converted = []
    for row in rows:
        item = dict(row)
        for field in fields:
            if field in item and item[field] not in (None, ""):
                item[field] = float(item[field])
        for field in ("resolution", "severity", "test_samples", "bootstrap_replicates", "bootstrap_seed"):
            if field in item and item[field] not in (None, ""):
                item[field] = int(float(item[field]))
        converted.append(item)
    return converted


def _md_sections(path: Path) -> dict[str, str]:
    """Return short plain-text summaries from documented report headings."""
    text = path.read_text(encoding="utf-8-sig")
    sections: dict[str, str] = {}
    current = None
    lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current:
                sections[current] = " ".join(lines).strip()
            current, lines = line[3:].strip(), []
        elif current and line.strip() and not line.startswith("#"):
            clean = re.sub(r"[`*_]", "", line.strip())
            if clean.startswith("|") or clean.startswith("---"):
                continue
            lines.append(clean)
    if current:
        sections[current] = " ".join(lines).strip()
    return sections


def load_dashboard_data(results: Path) -> dict:
    clean = _number_rows(
        _csv(results, "test_evaluation/baseline_test_evaluation/test_metrics.csv"),
        ("validation_accuracy", "validation_balanced_accuracy", "validation_loss", "accuracy", "balanced_accuracy", "precision_pneumonia", "recall_sensitivity_pneumonia", "specificity_normal", "f1_score_pneumonia", "roc_auc_pneumonia_probability"),
    )
    corruptions = _number_rows(
        _csv(results, "corruption_robustness/full_evaluation/corruption_metrics.csv"),
        ("accuracy", "balanced_accuracy", "precision_pneumonia", "recall_sensitivity_pneumonia", "specificity_normal", "f1_score_pneumonia", "roc_auc_pneumonia_probability"),
    )
    summaries = _number_rows(
        _csv(results, "corruption_robustness/full_evaluation/model_resolution_summary.csv"),
        ("mean_accuracy", "mean_balanced_accuracy", "mean_precision_pneumonia", "mean_recall_sensitivity_pneumonia", "mean_specificity_normal", "mean_f1_score_pneumonia", "mean_roc_auc_pneumonia_probability"),
    )
    severity_summary = _number_rows(
        _csv(results, "corruption_robustness/full_evaluation/corruption_severity_summary.csv"),
        ("mean_accuracy", "mean_balanced_accuracy", "mean_precision_pneumonia", "mean_recall_sensitivity_pneumonia", "mean_specificity_normal", "mean_f1_score_pneumonia", "mean_roc_auc_pneumonia_probability"),
    )
    point_estimates = _number_rows(
        _csv(results, "stage12_statistical_analysis/tables/condition_point_estimates.csv"),
        ("balanced_accuracy", "accuracy"),
    )
    contrast_names = ("clean_vs_corrupted", "resolution_contrasts", "architecture_contrasts", "corruption_type_contrasts", "severity_contrasts")
    contrasts = {
        name: _number_rows(_csv(results, f"stage12_statistical_analysis/tables/{name}.csv"),
                           ("estimate_a", "estimate_b", "difference_a_minus_b", "ci95_lower", "ci95_upper"))
        for name in contrast_names
    }
    # Keep test and validation metrics distinct. The evaluation log confirms all six test rows.
    log = (results / "test_evaluation/baseline_test_evaluation/evaluation.log").read_text(encoding="utf-8-sig")
    validation = _json(results, "stage12_statistical_analysis/validation_summary.json")
    figure_stem_names = (
        "fig01_clean_vs_corrupted_balanced_accuracy", "fig02_resolution_comparisons",
        "fig03_custom_cnn_vs_mobilenet", "fig04_corruption_type_comparisons",
        "fig05_corruption_severity_curves", "fig06_accuracy_and_balanced_accuracy",
    )
    figure_files = [f"{stem}.{ext}" for stem in figure_stem_names for ext in ("png", "pdf")]
    figure_titles = [
        "Clean vs corrupted performance", "Resolution comparisons", "Custom CNN vs MobileNetV3-Small",
        "Corruption type comparisons", "Corruption severity curves", "Accuracy and balanced accuracy",
    ]
    figures = [{"title": title, "png": f"{stem}.png", "pdf": f"{stem}.pdf"}
               for title, stem in zip(figure_titles, figure_stem_names)]
    return {
        "models": clean,
        "corruptions": corruptions,
        "model_summaries": summaries,
        "severity_summary": severity_summary,
        "point_estimates": point_estimates,
        "contrasts": contrasts,
        "validation": validation,
        "stage7_log": log,
        "report_sections": _md_sections(results / "analysis/stage9/stage9_analysis_report.md"),
        "stage15_sections": _md_sections(results / "stage15_additional_experiment_assessment/README.md"),
        "figures": figures,
        "figure_files": figure_files,
        "models_count": len(clean),
        "conditions_count": len(corruptions),
        "model_names": sorted({row["model"] for row in clean}),
        "resolutions": sorted({row["resolution"] for row in clean}),
        "corruption_names": sorted({row["corruption"] for row in corruptions}),
    }
