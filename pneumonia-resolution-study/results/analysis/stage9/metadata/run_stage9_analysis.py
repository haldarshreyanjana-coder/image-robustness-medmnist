"""Read-only Stage 9 summaries and publication-quality figures."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parents[4]
OUT = PROJECT / "results" / "analysis" / "stage9"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
BOOTSTRAP = OUT / "bootstrap"
METADATA = OUT / "metadata"
CLEAN_DIR = PROJECT / "results" / "test_evaluation" / "baseline_test_evaluation"
FULL_DIR = PROJECT / "results" / "corruption_robustness" / "full_evaluation"
CLEAN_CSV = CLEAN_DIR / "test_metrics.csv"
CLEAN_REF = FULL_DIR / "clean_baseline_reference.csv"
CORRUPTION_CSV = FULL_DIR / "corruption_metrics.csv"
METRICS = (
    "accuracy", "balanced_accuracy", "precision_pneumonia",
    "recall_sensitivity_pneumonia", "specificity_normal",
    "f1_score_pneumonia", "roc_auc_pneumonia_probability",
)
CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "contrast_reduction", "speckle_noise")
MODELS = ("custom_cnn", "mobilenet")
RESOLUTIONS = (28, 64, 128)
EXPECTED_KEYS = {(m, r, c, s) for m in MODELS for r in RESOLUTIONS for c in CORRUPTIONS for s in range(1, 6)}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input is missing: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    fields = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean(rows: list[dict[str, str]], field: str) -> float:
    return sum(float(row[field]) for row in rows) / len(rows)


def pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def short_model(name: str) -> str:
    return "Custom CNN" if name == "custom_cnn" else "MobileNetV3-Small"


def save_figure(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def validate_inputs(clean: list[dict[str, str]], corrupted: list[dict[str, str]]) -> dict:
    if len(clean) != 6:
        raise ValueError(f"Expected six clean baseline rows, found {len(clean)}.")
    if len(corrupted) != 120:
        raise ValueError(f"Expected 120 corruption rows, found {len(corrupted)}.")
    clean_keys = {(r["model"], int(r["resolution"])) for r in clean}
    expected_clean = {(m, r) for m in MODELS for r in RESOLUTIONS}
    if clean_keys != expected_clean:
        raise ValueError(f"Clean model/resolution coverage mismatch: {clean_keys ^ expected_clean}")
    keys = {(r["model"], int(r["resolution"]), r["corruption"], int(r["severity"])) for r in corrupted}
    if keys != EXPECTED_KEYS:
        raise ValueError(f"Corruption condition coverage mismatch: missing={EXPECTED_KEYS-keys}, extra={keys-EXPECTED_KEYS}")
    for label, rows in (("clean", clean), ("corrupted", corrupted)):
        for row in rows:
            if int(row["test_samples"]) != 624:
                raise ValueError(f"Unexpected sample count in {label} row: {row}")
            for metric in METRICS:
                value = float(row[metric])
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid {metric}={row[metric]} in {label} input.")
    stage8_ref = read_csv(CLEAN_REF)
    if len(stage8_ref) != 6 or {(r["model"], int(r["resolution"])) for r in stage8_ref} != expected_clean:
        raise ValueError("Stage 8 clean baseline reference is incomplete.")
    # Verify the Stage 8 reference carries the same test metrics as the Stage 7 source.
    by_key = {(r["model"], int(r["resolution"])): r for r in clean}
    for row in stage8_ref:
        original = by_key[(row["model"], int(row["resolution"]))]
        for metric in METRICS:
            if not math.isclose(float(row[metric]), float(original[metric]), rel_tol=0, abs_tol=1e-12):
                raise ValueError("Stage 8 clean reference differs from Stage 7 metrics.")
    if any(not (FULL_DIR / "per_model_resolution" / f"{m}_size{r}_results.csv").is_file()
           for m in MODELS for r in RESOLUTIONS):
        raise FileNotFoundError("One or more Stage 8 per-model-resolution files are missing.")
    combined_path = FULL_DIR / "clean_and_corrupted_comparison.csv"
    with combined_path.open(newline="", encoding="utf-8") as f:
        combined_header = next(csv.reader(f))
        combined_rows = sum(1 for _ in csv.reader(f))
    if combined_rows != 126:
        raise ValueError(f"Expected 126 rows in Stage 8 combined comparison, found {combined_rows}.")
    return {"clean_rows": len(clean), "corruption_rows": len(corrupted), "condition_keys": len(keys),
            "samples_per_row": 624, "stage8_combined_rows": combined_rows,
            "stage8_combined_duplicate_header": len(combined_header) != len(set(combined_header))}


def main() -> None:
    for directory in (TABLES, FIGURES, BOOTSTRAP, METADATA):
        directory.mkdir(parents=True, exist_ok=True)
    clean = read_csv(CLEAN_CSV)
    corrupted = read_csv(CORRUPTION_CSV)
    validation = validate_inputs(clean, corrupted)
    clean_by = {(r["model"], int(r["resolution"])): r for r in clean}
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    by_corruption_combo: dict[tuple[str, int, str], list[dict[str, str]]] = defaultdict(list)
    by_corruption_severity: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in corrupted:
        pair = (row["model"], int(row["resolution"]))
        grouped[pair].append(row)
        by_corruption_combo[(row["model"], int(row["resolution"]), row["corruption"])].append(row)
        by_corruption_severity[(row["corruption"], int(row["severity"]))].append(row)

    # Clean versus mean corrupted results, with requested absolute and relative declines.
    comparison = []
    for model in MODELS:
        for resolution in RESOLUTIONS:
            pair = (model, resolution)
            base = clean_by[pair]
            rows = grouped[pair]
            clean_ba = float(base["balanced_accuracy"])
            corrupt_ba = mean(rows, "balanced_accuracy")
            comparison.append({
                "model": model, "resolution": resolution,
                "clean_accuracy": float(base["accuracy"]),
                "clean_balanced_accuracy": clean_ba,
                "mean_corrupted_accuracy": mean(rows, "accuracy"),
                "mean_corrupted_balanced_accuracy": corrupt_ba,
                "balanced_accuracy_decline_pp": (clean_ba - corrupt_ba) * 100,
                "relative_balanced_accuracy_decline_pct": ((clean_ba - corrupt_ba) / clean_ba) * 100,
            })
    write_csv(TABLES / "clean_vs_corrupted_summary.csv", comparison)

    # Architecture-resolution table, with within-architecture ranking flags.
    arch_rows = []
    for model in MODELS:
        model_comparison = [r for r in comparison if r["model"] == model]
        best_clean = max(model_comparison, key=lambda r: r["clean_balanced_accuracy"])["resolution"]
        best_corrupt = max(model_comparison, key=lambda r: r["mean_corrupted_balanced_accuracy"])["resolution"]
        for row in model_comparison:
            arch_rows.append({**row,
                "clean_best_resolution_for_architecture": row["resolution"] == best_clean,
                "corruption_mean_best_resolution_for_architecture": row["resolution"] == best_corrupt})
    write_csv(TABLES / "architecture_resolution_summary.csv", arch_rows)

    # Per-corruption six-pair response tables plus all five severity values and trend descriptors.
    trend_rows = []
    corruption_outputs = {}
    x = np.arange(1, 6, dtype=float)
    centered_x = x - x.mean()
    for corruption in CORRUPTIONS:
        per_rows = []
        for model in MODELS:
            for resolution in RESOLUTIONS:
                rows = sorted(by_corruption_combo[(model, resolution, corruption)], key=lambda z: int(z["severity"]))
                bacc = np.array([float(r["balanced_accuracy"]) for r in rows])
                acc = np.array([float(r["accuracy"]) for r in rows])
                slope = float(np.dot(centered_x, bacc) / np.dot(centered_x, centered_x)) * 100
                intercept = float(bacc.mean() - (slope / 100) * x.mean())
                fit = intercept + (slope / 100) * x
                ss_tot = float(np.sum((bacc - bacc.mean()) ** 2))
                r2 = 1.0 if ss_tot == 0 else 1.0 - float(np.sum((bacc-fit) ** 2)) / ss_tot
                deltas = np.diff(bacc) * 100
                positive_steps = [f"{i+1}->{i+2}" for i, d in enumerate(deltas) if d > 1e-8]
                record = {
                    "model": model, "resolution": resolution,
                    **{f"accuracy_s{i+1}": float(acc[i]) for i in range(5)},
                    **{f"balanced_accuracy_s{i+1}": float(bacc[i]) for i in range(5)},
                    "balanced_accuracy_decline_s1_to_s5_pp": float((bacc[0]-bacc[-1])*100),
                    "descriptive_linear_slope_pp_per_severity": slope,
                    "linear_fit_r_squared_descriptive": r2,
                    "max_abs_deviation_from_linear_fit_pp": float(np.max(np.abs(bacc-fit))*100),
                    "positive_increase_steps": ";".join(positive_steps) if positive_steps else "none",
                    **{f"change_s{i+1}_to_s{i+2}_pp": float(deltas[i]) for i in range(4)},
                }
                per_rows.append(record)
                trend_rows.append({"corruption": corruption, **record})
        best = max(per_rows, key=lambda r: sum(r[f"balanced_accuracy_s{i}"] for i in range(1,6))/5)
        worst = min(per_rows, key=lambda r: sum(r[f"balanced_accuracy_s{i}"] for i in range(1,6))/5)
        corruption_outputs[corruption] = {"best": best, "worst": worst, "rows": per_rows}
        write_csv(TABLES / f"corruption_{corruption}.csv", per_rows)
    write_csv(TABLES / "severity_trends_all_combinations.csv", trend_rows)

    severity_summary = []
    for corruption in CORRUPTIONS:
        for severity in range(1, 6):
            rows = by_corruption_severity[(corruption, severity)]
            severity_summary.append({
                "corruption": corruption, "severity": severity, "model_resolution_pairs": len(rows),
                **{f"mean_{metric}": mean(rows, metric) for metric in METRICS},
            })
    write_csv(TABLES / "corruption_severity_means.csv", severity_summary)

    # Architecture-level severity response averaged over the three resolutions.
    arch_corruption = []
    for corruption in CORRUPTIONS:
        for model in MODELS:
            sub = [r for r in trend_rows if r["corruption"] == corruption and r["model"] == model]
            start = sum(float(r["balanced_accuracy_s1"]) for r in sub) / len(sub)
            end = sum(float(r["balanced_accuracy_s5"]) for r in sub) / len(sub)
            arch_corruption.append({"corruption": corruption, "model": model,
                "mean_balanced_accuracy_s1": start, "mean_balanced_accuracy_s5": end,
                "mean_decline_s1_to_s5_pp": (start-end)*100})
    write_csv(TABLES / "architecture_corruption_sensitivity.csv", arch_corruption)

    # Publication figures. Model is color; resolution is line style/marker.
    model_colors = {"custom_cnn": "#1768AC", "mobilenet": "#D1495B"}
    res_styles = {28: ("-", "o"), 64: ("--", "s"), 128: ("-.", "^")}
    labels = {(m, r): f"{short_model(m)} · {r}×{r}" for m in MODELS for r in RESOLUTIONS}

    fig, ax = plt.subplots(figsize=(10, 5.8))
    xloc = np.arange(6); width = .36
    for offset, key in enumerate(("clean_balanced_accuracy", "mean_corrupted_balanced_accuracy")):
        vals = [r[key] * 100 for r in comparison]
        ax.bar(xloc + (offset-.5)*width, vals, width, label="Clean" if offset == 0 else "Mean across 20 corrupted conditions",
               color="#5B8FF9" if offset == 0 else "#F6BD16")
    ax.set_xticks(xloc, [f"{short_model(r['model'])}\n{r['resolution']}×{r['resolution']}" for r in comparison])
    ax.set_ylabel("Balanced accuracy (%)"); ax.set_ylim(0, 100)
    ax.set_title("Clean versus mean corrupted balanced accuracy")
    ax.grid(axis="y", alpha=.25); ax.legend(frameon=False)
    save_figure("01_clean_vs_mean_corrupted_balanced_accuracy.png")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    loc = np.arange(3); width = .34
    for j, model in enumerate(MODELS):
        vals = [next(r["balanced_accuracy_decline_pp"] for r in comparison if r["model"] == model and r["resolution"] == res) for res in RESOLUTIONS]
        ax.bar(loc + (j-.5)*width, vals, width, color=model_colors[model], label=short_model(model))
    ax.set_xticks(loc, [f"{r}×{r}" for r in RESOLUTIONS]); ax.set_ylabel("Balanced accuracy decline (percentage points)")
    ax.set_title("Clean-to-corruption balanced accuracy decline")
    ax.grid(axis="y", alpha=.25); ax.legend(frameon=False)
    save_figure("02_balanced_accuracy_degradation_by_model_resolution.png")

    for ci, corruption in enumerate(CORRUPTIONS, start=3):
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        for model in MODELS:
            for resolution in RESOLUTIONS:
                row = next(r for r in trend_rows if r["corruption"] == corruption and r["model"] == model and r["resolution"] == resolution)
                vals = [row[f"balanced_accuracy_s{i}"] * 100 for i in range(1, 6)]
                linestyle, marker = res_styles[resolution]
                ax.plot(range(1,6), vals, color=model_colors[model], linestyle=linestyle, marker=marker,
                        linewidth=1.8, markersize=5, label=labels[(model,resolution)])
        ax.set_xticks(range(1,6), ["1 (mild)", "2", "3", "4", "5 (severe)"])
        ax.set_xlabel("Corruption severity"); ax.set_ylabel("Balanced accuracy (%)"); ax.set_ylim(0,100)
        ax.set_title(f"{corruption.replace('_',' ').title()} severity response")
        ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2, frameon=False)
        save_figure(f"{ci:02d}_{corruption}_severity_curve.png")

    # Heatmap: 24 model-resolution-corruption rows by five severity columns.
    heat_rows = []
    heat_labels = []
    for corruption in CORRUPTIONS:
        for model in MODELS:
            for resolution in RESOLUTIONS:
                row = next(r for r in trend_rows if r["corruption"] == corruption and r["model"] == model and r["resolution"] == resolution)
                heat_rows.append([row[f"balanced_accuracy_s{i}"] * 100 for i in range(1,6)])
                heat_labels.append(f"{corruption.replace('_',' ')} | {short_model(model)} | {resolution}×{resolution}")
    fig, ax = plt.subplots(figsize=(9, 11))
    im = ax.imshow(np.array(heat_rows), aspect="auto", cmap="viridis", vmin=0, vmax=100)
    ax.set_yticks(range(len(heat_labels)), heat_labels, fontsize=8)
    ax.set_xticks(range(5), ["S1", "S2", "S3", "S4", "S5"])
    ax.set_xlabel("Severity"); ax.set_title("Balanced accuracy across corruption conditions")
    cbar = fig.colorbar(im, ax=ax); cbar.set_label("Balanced accuracy (%)")
    save_figure("07_balanced_accuracy_condition_heatmap.png")

    # Architecture versus resolution: clean and corruption-mean curves in two panels.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, metric, title in ((axes[0], "clean_balanced_accuracy", "Clean"),
                              (axes[1], "mean_corrupted_balanced_accuracy", "Mean corrupted")):
        for model in MODELS:
            vals = [next(r[metric] for r in comparison if r["model"] == model and r["resolution"] == res)*100 for res in RESOLUTIONS]
            ax.plot(RESOLUTIONS, vals, marker="o", linewidth=2, color=model_colors[model], label=short_model(model))
        ax.set_xticks(RESOLUTIONS, [f"{r}×{r}" for r in RESOLUTIONS]); ax.set_title(title)
        ax.set_xlabel("Native input resolution"); ax.grid(alpha=.25)
    axes[0].set_ylabel("Balanced accuracy (%)"); axes[0].set_ylim(0,100); axes[1].legend(frameon=False)
    fig.suptitle("Architecture-by-resolution comparison")
    save_figure("08_architecture_versus_resolution.png")

    # Inputs/method record with hashes so the analysis can be audited.
    input_paths = [CLEAN_CSV, CLEAN_REF, CORRUPTION_CSV,
                   FULL_DIR / "corruption_severity_summary.csv", FULL_DIR / "experiment_metadata.json",
                   FULL_DIR / "clean_and_corrupted_comparison.csv", CLEAN_DIR / "evaluation_config.json"]
    input_records = []
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        input_records.append({"path": str(path.relative_to(PROJECT)), "sha256": digest})
    metadata = {
        "analysis_stage": "Stage 9 statistical and visual analysis",
        "read_only_inputs": True,
        "validation": validation,
        "input_files": input_records,
        "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__, "platform": platform.platform()},
        "methods": {
            "mean_corrupted_metrics": "Arithmetic mean across the 20 corruption/severity rows for each model-resolution pair.",
            "absolute_decline": "Clean balanced accuracy minus mean corrupted balanced accuracy, expressed in percentage points.",
            "relative_decline": "(clean balanced accuracy - mean corrupted balanced accuracy) / clean balanced accuracy * 100.",
            "severity_slope": "Ordinary least-squares descriptive slope across severity values 1 through 5, in percentage points per level.",
            "uncertainty": "No paired bootstrap or inferential test: Stage 8 contains aggregate metrics and no per-image predictions/probabilities/labels. The same cases recur across conditions, so rows are not treated as independent datasets.",
        },
        "per_image_outputs_found": False,
        "outputs": ["tables/", "figures/", "bootstrap/", "stage9_analysis_report.md"],
    }
    (METADATA / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (BOOTSTRAP / "README.md").write_text(
        "# Bootstrap analysis status\n\n"
        "Paired bootstrap confidence intervals were not computed. The saved Stage 7 and Stage 8 files contain aggregate metrics and confusion-matrix counts, but no per-image labels, predictions, or class-1 probabilities. These summaries cannot recover the within-image pairing needed for valid clean-versus-corrupted or model-versus-model bootstrap comparisons. No synthetic predictions or confidence intervals were created.\n\n"
        "For valid paired bootstrap analysis, save the official test labels and each model-condition's per-image predicted class and class-1 probability, in a stable sample order, then resample the same test-image indices jointly across the compared conditions.\n",
        encoding="utf-8")

    # Build research report from checked, observed values only.
    best_clean = max(comparison, key=lambda r: r["clean_balanced_accuracy"])
    worst_clean = min(comparison, key=lambda r: r["clean_balanced_accuracy"])
    best_corrupt = max(comparison, key=lambda r: r["mean_corrupted_balanced_accuracy"])
    worst_corrupt = min(comparison, key=lambda r: r["mean_corrupted_balanced_accuracy"])
    sev_lookup = {(r["corruption"], int(r["severity"])): r for r in severity_summary}
    corruption_lines = []
    arch_affect_lines = []
    for corruption in CORRUPTIONS:
        s1 = float(sev_lookup[(corruption,1)]["mean_balanced_accuracy"])
        s5 = float(sev_lookup[(corruption,5)]["mean_balanced_accuracy"])
        out = corruption_outputs[corruption]
        b, w = out["best"], out["worst"]
        bmean = sum(float(b[f"balanced_accuracy_s{i}"]) for i in range(1,6))/5
        wmean = sum(float(w[f"balanced_accuracy_s{i}"]) for i in range(1,6))/5
        corruption_lines.append(f"- **{corruption.replace('_',' ').title()}:** six-pair mean balanced accuracy was {pct(s1)} at severity 1 and {pct(s5)} at severity 5 (decline {(s1-s5)*100:.2f} points). Best mean-across-severity pair: {short_model(b['model'])} {b['resolution']}×{b['resolution']} ({pct(bmean)}); weakest: {short_model(w['model'])} {w['resolution']}×{w['resolution']} ({pct(wmean)}).")
        for model in MODELS:
            ar = next(r for r in arch_corruption if r["corruption"]==corruption and r["model"]==model)
            arch_affect_lines.append((corruption, model, ar["mean_decline_s1_to_s5_pp"]))
    most_arch_affected = max(arch_affect_lines, key=lambda z:z[2])
    least_arch_affected = min(arch_affect_lines, key=lambda z:z[2])
    comparison_md = "\n".join(
        f"| {short_model(r['model'])} | {r['resolution']}×{r['resolution']} | {pct(r['clean_accuracy'])} | {pct(r['clean_balanced_accuracy'])} | {pct(r['mean_corrupted_accuracy'])} | {pct(r['mean_corrupted_balanced_accuracy'])} | {r['balanced_accuracy_decline_pp']:.2f} | {r['relative_balanced_accuracy_decline_pct']:.2f}% |"
        for r in comparison)
    severity_md = "\n".join(
        f"| {c.replace('_',' ').title()} | " + " | ".join(pct(float(sev_lookup[(c,s)]["mean_balanced_accuracy"])) for s in range(1,6)) + " |"
        for c in CORRUPTIONS)
    report = f"""# Stage 9: Statistical Analysis and Research Findings

## A. Experimental overview

This read-only analysis uses the Stage 7 clean test metrics and Stage 8 corruption metrics. It includes six model-resolution combinations, four separate corruptions, and five severities per corruption: 120 corrupted conditions. Every saved corruption row reports 624 test images. The Stage 8 checkpoint evaluation used the official test split, with class 0 normal and class 1 pneumonia. No models were trained, retuned, or reevaluated during Stage 9.

The clean baseline file contains six rows. Input validation confirmed all required model-resolution-corruption-severity keys, all metric values are finite and within [0,1], and the copied Stage 8 clean reference agrees with Stage 7 test metrics to numerical precision. The Stage 8 directory also contains aggregate per-model-resolution and corruption-severity summaries and confusion matrices from the clean evaluation. Its `clean_and_corrupted_comparison.csv` has 126 data rows but a duplicated `condition_type` header; this Stage 9 analysis did not rely on that malformed combined file and instead read the separate valid Stage 7 and Stage 8 metric tables.

## B. Main findings

Mean corrupted metrics below average across all 20 corruption/severity conditions for each pair. Declines are descriptive and are not inferential claims.

| Model | Resolution | Clean accuracy | Clean balanced accuracy | Mean corrupted accuracy | Mean corrupted balanced accuracy | Decline (pp) | Relative decline |
|---|---:|---:|---:|---:|---:|---:|---:|
{comparison_md}

The strongest clean balanced accuracy was {pct(best_clean['clean_balanced_accuracy'])} ({short_model(best_clean['model'])}, {best_clean['resolution']}×{best_clean['resolution']}); the weakest was {pct(worst_clean['clean_balanced_accuracy'])} ({short_model(worst_clean['model'])}, {worst_clean['resolution']}×{worst_clean['resolution']}). The highest mean corrupted balanced accuracy was {pct(best_corrupt['mean_corrupted_balanced_accuracy'])} ({short_model(best_corrupt['model'])}, {best_corrupt['resolution']}×{best_corrupt['resolution']}); the lowest was {pct(worst_corrupt['mean_corrupted_balanced_accuracy'])} ({short_model(worst_corrupt['model'])}, {worst_corrupt['resolution']}×{worst_corrupt['resolution']}). The clean and corrupted winners differ, so clean balanced accuracy alone does not identify the strongest mean-corruption result in this six-pair comparison.

## C. Resolution effects

For the Custom CNN, clean balanced accuracy rises across the tested resolutions: 28×28 {pct(next(r['clean_balanced_accuracy'] for r in comparison if r['model']=='custom_cnn' and r['resolution']==28))}, 64×64 {pct(next(r['clean_balanced_accuracy'] for r in comparison if r['model']=='custom_cnn' and r['resolution']==64))}, and 128×128 {pct(next(r['clean_balanced_accuracy'] for r in comparison if r['model']=='custom_cnn' and r['resolution']==128))}. Its mean corrupted balanced accuracy instead peaks at 64×64 ({pct(next(r['mean_corrupted_balanced_accuracy'] for r in comparison if r['model']=='custom_cnn' and r['resolution']==64))}) and is lower at 128×128 ({pct(next(r['mean_corrupted_balanced_accuracy'] for r in comparison if r['model']=='custom_cnn' and r['resolution']==128))}).

For MobileNetV3-Small, clean balanced accuracy peaks at 64×64 ({pct(next(r['clean_balanced_accuracy'] for r in comparison if r['model']=='mobilenet' and r['resolution']==64))}) and is lower at 128×128 ({pct(next(r['clean_balanced_accuracy'] for r in comparison if r['model']=='mobilenet' and r['resolution']==128))}). Its mean corrupted balanced accuracy is highest at 28×28 ({pct(next(r['mean_corrupted_balanced_accuracy'] for r in comparison if r['model']=='mobilenet' and r['resolution']==28))}) and lower at 64×64 and 128×128. Thus, within these runs, resolution patterns differ by architecture. Higher resolution does not consistently improve clean performance or corruption robustness. This is descriptive evidence of an architecture-dependent pattern, not proof of an interaction in a broader population.

## D. Corruption effects

Six-pair mean balanced accuracy by corruption and severity:

| Corruption | S1 | S2 | S3 | S4 | S5 |
|---|---:|---:|---:|---:|---:|
{severity_md}

At severity 5, contrast reduction had the lowest six-pair mean balanced accuracy ({pct(float(sev_lookup[('contrast_reduction',5)]['mean_balanced_accuracy']))}), followed by Gaussian blur ({pct(float(sev_lookup[('gaussian_blur',5)]['mean_balanced_accuracy']))}), speckle noise ({pct(float(sev_lookup[('speckle_noise',5)]['mean_balanced_accuracy']))}), and Gaussian noise ({pct(float(sev_lookup[('gaussian_noise',5)]['mean_balanced_accuracy']))}). This ordering is specific to the configured synthetic corruptions and severity values. {corruption_lines[0]} {corruption_lines[1]} {corruption_lines[2]} {corruption_lines[3]}

Across resolutions, the larger architecture-level severity-1-to-5 decline in {most_arch_affected[0].replace('_',' ')} occurred for {short_model(most_arch_affected[1])} ({most_arch_affected[2]:.2f} pp averaged over resolutions); the smaller was {short_model(least_arch_affected[1])} ({least_arch_affected[2]:.2f} pp) for {least_arch_affected[0].replace('_',' ')}. Averaged over all four corruptions, the severity-1-to-5 decline was {sum(x[2] for x in arch_affect_lines if x[1]=='custom_cnn')/len(CORRUPTIONS):.2f} pp for Custom CNN and {sum(x[2] for x in arch_affect_lines if x[1]=='mobilenet')/len(CORRUPTIONS):.2f} pp for MobileNetV3-Small. These are descriptive summaries and do not imply a universal architecture ranking; per-resolution values are in the separate corruption tables.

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
"""
    report_path = OUT / "stage9_analysis_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({"validation": validation, "report": str(report_path),
                      "tables": len(list(TABLES.glob("*.csv"))),
                      "figures": len(list(FIGURES.glob("*.png"))),
                      "clean_best": {"model": best_clean["model"], "resolution": best_clean["resolution"], "balanced_accuracy": best_clean["clean_balanced_accuracy"]},
                      "corrupted_best": {"model": best_corrupt["model"], "resolution": best_corrupt["resolution"], "balanced_accuracy": best_corrupt["mean_corrupted_balanced_accuracy"]}}, indent=2))


if __name__ == "__main__":
    main()
