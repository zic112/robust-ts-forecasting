"""Summarize completed pairs and render the D2 baseline plots."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import write_csv
from protocol import DATASETS, ETT_DATASETS

ARCHITECTURES = ("Informer", "Autoformer", "iTransformer", "GAT")
PALETTE = dict(zip(ARCHITECTURES, ("tab:blue", "tab:orange", "tab:green", "tab:purple")))


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def pooled(rows):
    count = sum(int(row["count"]) for row in rows)
    return {
        "mae": sum(float(row["sum_abs"]) for row in rows) / count,
        "rmse": np.sqrt(sum(float(row["sum_squared"]) for row in rows) / count),
        "delta_mae": sum(float(row["sum_abs"]) - float(row["clean_sum_abs"]) for row in rows) / count,
        "delta_rmse": np.sqrt(sum(float(row["sum_squared"]) for row in rows) / count)
        - np.sqrt(sum(float(row["clean_sum_squared"]) for row in rows) / count),
    }


def report(root):
    clean, ledger = [], []
    curves = defaultdict(list)
    regime_severity, recovery = defaultdict(list), defaultdict(list)
    manifests = {name: root / f"{name}-data.json" for name in DATASETS}
    extended = tuple(name for name in DATASETS if name not in ETT_DATASETS)
    has_extended = any(manifests[name].is_file() for name in extended)
    has_ett = any(manifests[name].is_file() for name in ETT_DATASETS)
    datasets = ETT_DATASETS if has_ett or not has_extended else ()
    if has_extended:
        datasets += extended
    for dataset in datasets:
        for name in ARCHITECTURES:
            folder = root / dataset / name
            item = dict(dataset=dataset, model=name, training="pending", evaluation="pending",
                        epochs="", parameters="", best_validation_mse="", fit_seconds="",
                        evaluation_seconds="", checkpoint="", metrics="")
            ledger.append(item)
            if not (folder / "best.pt").is_file():
                continue
            trained = json.loads((folder / "training.json").read_text())
            item.update(training="complete", epochs=trained["recorded_epochs"],
                        parameters=trained["parameters"], best_validation_mse=trained["best_validation_mse"],
                        fit_seconds=trained["fit_seconds"], checkpoint=str((folder / "best.pt").relative_to(root)))
            if not (folder / "evaluation.json").is_file():
                continue
            evaluated = json.loads((folder / "evaluation.json").read_text())
            item.update(evaluation="complete", evaluation_seconds=evaluated["seconds"],
                        metrics=str((folder / "metrics.csv").relative_to(root)))
            rows = list(read(folder / "metrics.csv"))
            clean_row, = (row for row in rows if row["scenario"] == "clean")
            clean.append(clean_row)
            for row in rows:
                scenario = row["scenario"]
                if scenario in ("drift", "outage") and row["stratum"] == "all":
                    curves[dataset, name, scenario].append({
                        "severity": float(row["severity"]),
                        **{metric: float(row[metric]) for metric in ("mae", "rmse")},
                    })
            for row in read(folder / "origins.csv"):
                if row["scenario"] != "regime":
                    continue
                severity = float(row["severity"])
                regime_severity[dataset, name, severity].append(row)
                if severity == 1:
                    recovery[dataset, name, float(row["hours_from_event"])].append(row)
    write_csv(root / "run_ledger.csv", ledger)
    if not clean:
        print(f"No completed evaluations under {root}.", flush=True)
        return
    write_csv(root / "clean_baselines.csv", clean)

    for (dataset, name, severity), rows in regime_severity.items():
        curves[dataset, name, "regime"].append({"severity": severity, **pooled(rows)})
    transition = [
        dict(dataset=dataset, model=name, hours_from_event=int(hours) if hours.is_integer() else hours,
             **pooled(rows))
        for (dataset, name, hours), rows in sorted(recovery.items())
    ]
    write_csv(root / "regime_response.csv", transition)

    for dataset in datasets:
        available = [row["model"] for row in clean if row["dataset"] == dataset]
        if not available:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
        manifest = manifests[dataset]
        minutes = json.loads(manifest.read_text()).get("step_minutes", 60) if manifest.is_file() else 60
        for column, (scenario, label) in enumerate((
            ("drift", "Gradual drift severity"), ("regime", "Regime change severity"),
            ("outage", "Outage duration (hours)"),
        )):
            for row, metric in enumerate(("mae", "rmse")):
                ax = axes[row, column]
                for model in available:
                    values = sorted(curves[dataset, model, scenario], key=lambda item: item["severity"])
                    x = [v["severity"] * minutes / 60 if scenario == "outage" else v["severity"]
                         for v in values]
                    ax.plot(x, [v[metric] for v in values],
                            label=model, color=PALETTE[model], marker="o", markersize=3)
                ax.set(xlabel=label, ylabel=f"Standardized {metric.upper()}")
                ax.grid(alpha=0.25)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"{dataset} D2 baseline robustness")
        fig.savefig(root / f"{dataset}-severity.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        for model in available:
            values = [row for row in transition if row["dataset"] == dataset and row["model"] == model]
            ax.plot([v["hours_from_event"] for v in values], [v["delta_rmse"] for v in values],
                    label=model, color=PALETTE[model])
        ax.axvline(0, color="black", linestyle=":", linewidth=1, label="Change point")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set(xlabel="Forecast origin relative to change point (hours)", ylabel="RMSE change vs. matched clean",
               title=f"{dataset} response at maximum regime severity")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.savefig(root / f"{dataset}-regime.png", dpi=160)
        plt.close(fig)
    print(f"Reported {len(clean)} of {len(datasets) * len(ARCHITECTURES)} model–dataset pairs in {root}.", flush=True)
