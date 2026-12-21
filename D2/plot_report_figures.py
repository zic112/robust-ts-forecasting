"""Render the figures embedded in the D2 progress report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report import ARCHITECTURES, read

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "baseline-extended"
OUT = ROOT / "report_figures"
DATASETS = ("Electricity", "METR-LA")
COLORS = ("#0072B2", "#B64F00", "#008260", "#9B3E83")
STYLES = ("-", "--", "-.", ":")
MARKERS = ("o", "s", "^", "D")


def render(kind):
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.10), sharey=True)
    fig.subplots_adjust(left=0.125, right=0.98, bottom=0.23, top=0.76, wspace=0.15)
    for dataset, ax in zip(DATASETS, axes):
        if kind == "regime":
            rows = [row for row in read(RUN / "regime_response.csv") if row["dataset"] == dataset]
            ax.axvline(0, color="0.45", linestyle="--", linewidth=0.7)
        ax.axhline(0, color="0.5", linewidth=0.6)
        for model, color, style, marker in zip(ARCHITECTURES, COLORS, STYLES, MARKERS):
            if kind == "outage":
                rows = read(RUN / dataset / model / "metrics.csv")
                hours_per_step = 1 if dataset == "Electricity" else 1 / 12
                points = [(float(row["severity"]) * hours_per_step, float(row["delta_rmse"]))
                          for row in rows if row["scenario"] == "outage" and row["stratum"] == "all"]
            else:
                points = [(float(row["hours_from_event"]), float(row["delta_rmse"]))
                          for row in rows if row["model"] == model]
            expected = 5 if kind == "outage" else 97
            if len({x for x, _ in points}) != expected:
                raise ValueError(f"Incomplete {kind} data for {dataset}/{model}")
            x, y = zip(*sorted(points))
            ax.plot(x, y, label=model, color=color, linestyle=style, linewidth=1.25,
                    marker=marker if kind == "outage" else None, markersize=3.0)
        ax.set_title(dataset, fontsize=9)
        ax.tick_params(labelsize=8, length=2.5)
        ax.grid(axis="y", color="0.87", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(x if kind == "outage" else (
            [-192, -96, 0, 96, 192] if dataset == "Electricity" else [-16, -8, 0, 8, 16]
        ))
        ax.set_xlabel("Outage duration (hours)" if kind == "outage" else "Forecast origin relative to shift (hours)",
                      fontsize=8)
    axes[0].set_ylabel("RMSE change vs. clean", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.savefig(OUT / f"{kind}.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for kind in ("outage", "regime"):
        render(kind)
