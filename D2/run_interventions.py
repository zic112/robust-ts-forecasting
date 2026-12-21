"""Evaluate fixed D2 interventions on all four frozen forecasters and datasets."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

# Apply the baseline runner's MPS environment before importing torch.
import run
import torch

from interventions import (
    PRIOR_COUNT, RECENT, VARIANTS, fit_uncertainty, gap_statistics, observation_ages,
    past_reading_indices, predictions,
)
from protocol import OUTAGE_STEPS, SEVERITIES, WINDOW, drift, event_origins, event_strata, origins, outage, outage_mask, regime, windows

DATASETS = run.SUPPORTED_DATASETS
MODELS = run.MODELS
CLEAN_TOLERANCE = 0.02
CALIBRATION_BINS = ((1, 6), (7, 12), (13, 24), (25, 48), (49, WINDOW - 1))


def baseline_folder(dataset, name):
    group = "baseline" if dataset in run.DATASETS else "baseline-extended"
    return run.D2 / "runs" / group / dataset / name


def checkpoint_model(data, name, device):
    path = baseline_folder(data.name, name) / "best.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    contract = payload["contract"]
    current = run.contract(data, name, device, smoke=False)
    fields = ("data", "model", "profile", "hparams", "window", "seed", "budget", "batch_size")
    if any(contract[key] != current[key] for key in fields):
        raise ValueError(f"Unexpected frozen checkpoint contract at {path}")
    code = current["code"]
    legacy = {**code, **run.LEGACY_ETT_CODE} if data.name in run.DATASETS else code
    if contract["code"] not in (code, legacy):
        raise ValueError(f"Baseline sources differ from the frozen checkpoint contract at {path}")
    model = run.open_model(name, device, data)
    model.load_state_dict(payload["model"])
    return model.eval(), run.fingerprint(path)


def calibration(data, expected):
    lo, hi = data.bounds[1]
    observed = None if data.observed is None else data.observed[lo:hi]
    totals, counts = gap_statistics(data.series[lo:hi], observed)
    for first, last in CALIBRATION_BINS:
        section = slice(first, last + 1)
        n = int(counts[section].sum())
        if n:
            yield dict(dataset=data.name, min_age=first, max_age=last, scored=n,
                       expected_mse=float((expected[section] * counts[section]).sum() / n),
                       observed_mse=float(totals[section].sum() / n))


def score(model, data, at, device, lookup, lo, prior, *,
          target_series=None, input_series=None, synthetic_mask=None):
    result = defaultdict(list)
    targets = data.series if target_series is None else target_series
    with torch.inference_mode():
        for first in range(0, len(at), run.BATCH):
            batch = at[first:first + run.BATCH]
            x, y = windows(targets, batch)
            if input_series is not None:
                x, _ = windows(input_series, batch)
            if synthetic_mask is not None:
                x = outage(x, synthetic_mask)
            starts = batch - WINDOW
            time = starts[:, None] + np.arange(WINDOW)
            observed = (np.ones(x.shape, dtype=bool) if data.observed is None else data.observed[time])
            if synthetic_mask is not None:
                observed &= synthetic_mask
            local = starts - lo
            previous = np.full((len(batch), x.shape[-1]), -1, dtype=np.int32)
            if prior is not None:
                available = local > 0
                previous[available] = prior[local[available] - 1]
            ages = observation_ages(observed, local, previous)
            uncertainty = lookup[ages, np.arange(x.shape[-1])]
            target_mask = data.target_mask(batch)
            valid = True if target_mask is None else target_mask
            count = np.full(len(batch), WINDOW * x.shape[-1]) if target_mask is None else valid.sum(axis=(1, 2))
            # With every reading observed, both masking arms equal their
            # unmasked counterparts. Avoid redundant frozen-network forwards.
            fully_observed = observed.all()
            variants = ("baseline", "adaptive") if fully_observed else VARIANTS
            for name, pred in predictions(model, torch.from_numpy(x).to(device),
                                          torch.from_numpy(observed).to(device),
                                          torch.from_numpy(uncertainty).to(device), variants):
                forecast = pred.cpu().numpy()
                if forecast.shape != y.shape or not np.isfinite(forecast).all():
                    raise ValueError(f"{data.name}/{name}: invalid prediction")
                error = np.abs(forecast - y)
                absolute = error.sum(axis=(1, 2), dtype=np.float64, where=valid)
                squared = np.square(error).sum(axis=(1, 2), dtype=np.float64, where=valid)
                stats = np.column_stack((count, absolute, squared))
                result[name].append(stats)
                if fully_observed and name == "baseline":
                    result["binary_mask"].append(stats)
                    result["uncertainty"].append(stats)
                elif fully_observed and name == "adaptive":
                    result["combined"].append(stats)
    return {name: np.concatenate(result[name]) for name in VARIANTS}


def metrics(stats):
    n, absolute, square = stats.sum(axis=0)
    if not n:
        raise ValueError("Evaluation group has no observed targets.")
    return float(absolute / n), float(np.sqrt(square / n))


def evaluate(model, data, split, device, out, lookup, smoke):
    lo, hi = data.bounds[split]
    base = origins((lo, hi), 4)
    events = list(event_origins((lo, hi)))
    if smoke:
        base = base[np.linspace(0, len(base) - 1, min(12, len(base)), dtype=int)]
        events = [(event, at[::12]) for event, at in events]
    universal = np.unique(np.concatenate([base, *(at for _, at in events)]))
    prior = None if data.observed is None else past_reading_indices(data.observed[lo:hi])
    clean = score(model, data, universal, device, lookup, lo, prior)
    result, per_origin, regime_transition = [], [], defaultdict(list)

    def add(variant, condition, severity, event, stratum, values, control):
        mae, rmse = metrics(values)
        clean_mae, clean_rmse = metrics(control)
        result.append(dict(dataset=data.name, split="validation" if split == 1 else "test",
                           model=model.model_architecture, variant=variant, scenario=condition,
                           severity=severity, event=event,
                           stratum=stratum, origins=len(values), mae=mae, rmse=rmse,
                           clean_mae=clean_mae, clean_rmse=clean_rmse,
                           delta_mae=mae-clean_mae, delta_rmse=rmse-clean_rmse))

    def record(condition, severity, at, values, event=None):
        positions = np.searchsorted(universal, at)
        for variant, stats in values.items():
            control = clean[variant][positions]
            np.testing.assert_array_equal(stats[:, 0], control[:, 0])
            if severity == 0:
                np.testing.assert_allclose(stats, control, rtol=2e-5, atol=1e-4)
            add(variant, condition, severity, "" if event is None else event, "all", stats, control)
            if event is not None:
                for name, include in event_strata(at, event).items():
                    if include.any():
                        add(variant, condition, severity, event, name, stats[include], control[include])
                        if name == "transition":
                            regime_transition[variant, severity].append((stats[include], control[include]))
            for origin, row, ref in zip(at, stats, control):
                per_origin.append(dict(dataset=data.name, model=model.model_architecture,
                                       variant=variant, scenario=condition, severity=severity,
                                       origin=int(origin), event="" if event is None else event,
                                       count=int(row[0]), sum_abs=row[1], sum_squared=row[2],
                                       clean_sum_abs=ref[1], clean_sum_squared=ref[2]))

    base_clean = {name: values[np.searchsorted(universal, base)] for name, values in clean.items()}
    record("clean", 0, base, base_clean)
    record("drift", 0, base, base_clean)
    for severity in SEVERITIES[1:]:
        series = drift(data.series[:hi], lo, data.panel, severity)
        record("drift", severity, base, score(model, data, base, device, lookup, lo, prior, input_series=series))
    print(f"{data.name}/{model.model_architecture}/{out.name}: drift complete", flush=True)
    record("outage", 0, base, base_clean)
    for length in OUTAGE_STEPS[1:]:
        mask = outage_mask(data.panel, length, len(data.channels))
        values = score(model, data, base, device, lookup, lo, prior, synthetic_mask=mask)
        record("outage", length, base, values)
    print(f"{data.name}/{model.model_architecture}/{out.name}: outage complete", flush=True)
    for event, at in events:
        for severity in SEVERITIES:
            if not severity:
                values = {v: s[np.searchsorted(universal, at)] for v, s in clean.items()}
            else:
                shifted = regime(data.series[:hi], event, severity)
                values = score(model, data, at, device, lookup, lo, prior, target_series=shifted)
            record("regime", severity, at, values, event)
    for (variant, severity), groups in regime_transition.items():
        add(variant, "regime", severity, "", "transition", np.concatenate([s for s, _ in groups]),
            np.concatenate([c for _, c in groups]))
    run.write_csv(out / "origins.csv", per_origin)
    run.write_csv(out / "metrics.csv", result)
    return result


def check_frozen_replay(data, name, results):
    path = baseline_folder(data.name, name) / "metrics.csv"
    with path.open(newline="") as stream:
        reference = {(r["scenario"], float(r["severity"]), r["event"], r["stratum"]): r
                     for r in csv.DictReader(stream)}
    checked = set()
    for row in results:
        key = (row["scenario"], float(row["severity"]), str(row["event"]), row["stratum"])
        if row["variant"] == "baseline" and key in reference:
            original = reference[key]
            assert row["origins"] == int(original["origins"])
            fields = ("mae", "rmse", "clean_mae", "clean_rmse")
            np.testing.assert_allclose([row[k] for k in fields], [float(original[k]) for k in fields],
                                       atol=2e-5, rtol=2e-5, err_msg=f"{data.name}/{name}: {key}")
            checked.add(key)
    required = {key for key in reference if key[0] != "drift" or key[3] == "all"}
    if checked != required:
        raise ValueError(f"Frozen replay coverage differs for {data.name}/{name}: {required - checked}")
    return len(checked)


def plot_curves(data, rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data_by_variant = defaultdict(list)
    for row in rows:
        scenario = row["scenario"]
        stratum = "transition" if scenario == "regime" else "all"
        if scenario != "clean" and row["stratum"] == stratum and row["event"] == "":
            severity = row["severity"] * data.step_minutes / 60 if scenario == "outage" else row["severity"]
            data_by_variant[scenario, row["variant"]].append((severity, row["mae"], row["rmse"]))
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), layout="constrained")
    for col, scenario in enumerate(("drift", "regime", "outage")):
        for i, variant in enumerate(VARIANTS):
            x, mae, rmse = zip(*sorted(data_by_variant[scenario, variant]))
            for ax, y in zip(axes[:, col], (mae, rmse)):
                ax.plot(x, y, marker="o", markersize=3, color=f"C{i}", label=variant.replace("_", " "))
        subtitle = "Regime transition" if scenario == "regime" else scenario.capitalize()
        axes[0, col].set_title(subtitle)
        axes[1, col].set_xlabel("Outage duration (hours)" if scenario == "outage" else "Severity")
    for ax, label in zip(axes[:, 0], ("Standardized MAE", "Standardized RMSE")):
        ax.set_ylabel(label)
    axes[0, 0].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle(f"{data.name} · Frozen {rows[0]['model']} · {rows[0]['split'].capitalize()}")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def selection(rows):
    clean = {r["variant"]: r["rmse"] for r in rows if r["scenario"] == "clean"}
    shifted = {(r["variant"], r["scenario"], r["severity"]): r["rmse"] for r in rows if r["severity"] > 0
               and ((r["scenario"] == "regime" and r["event"] == "" and r["stratum"] == "transition")
                    or (r["scenario"] in ("drift", "outage") and r["stratum"] == "all"))}
    variants = []
    for name in VARIANTS:
        scores = defaultdict(list)
        for (v, scenario, severity), value in shifted.items():
            if v == name:
                scores[scenario].append(value / shifted["baseline", scenario, severity])
        average = np.mean([np.mean(group) for group in scores.values()])
        penalty = clean[name] / clean["baseline"] - 1
        variants.append(dict(variant=name, clean_rmse=clean[name], clean_relative_change=penalty,
                             mean_shifted_rmse_ratio=float(average), eligible=penalty <= CLEAN_TOLERANCE))
    winner = min((r for r in variants if r["eligible"]), key=lambda r: r["mean_shifted_rmse_ratio"])
    return [dict(**r, selected=r is winner) for r in variants]


def preflight(model, data, lookup, device):
    x, _ = windows(data.series, np.array([data.bounds[0][0] + WINDOW]))
    x = torch.from_numpy(x).to(device)
    with torch.inference_mode():
        observed = torch.ones_like(x, dtype=torch.bool)
        forecast = dict(predictions(model, x, observed, torch.zeros_like(x), VARIANTS))
        for name in ("binary_mask", "uncertainty"):
            torch.testing.assert_close(forecast[name], forecast["baseline"])
        missing = dict(predictions(model, x, ~observed, torch.ones_like(x), VARIANTS))
        if not all(torch.isfinite(v).all().item() and v.shape == x.shape for v in missing.values()):
            raise ValueError("Nonfinite forecasts with an empty observed window.")
    assert np.all(lookup[0] == 0) and np.all(np.isfinite(lookup)) and np.all(lookup >= 0)
    masks = np.array([[[False], [True], [False]]])
    np.testing.assert_array_equal(observation_ages(masks, np.array([5]), np.array([[3]])), [[[2], [0], [1]]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "smoke", "validate", "test", "run"))
    parser.add_argument("--device", choices=("mps", "cpu", "auto"), default="auto")
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this process. Use the local Terminal.")
    device = torch.device("mps" if args.device != "cpu" and torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(2)
    smoke = args.stage == "smoke"
    profile = "interventions-all-smoke" if smoke else "interventions-all"
    default = f"{profile}-{device.type}"
    root = (args.run_dir or run.D2 / "runs" / default).resolve()
    print(f"D2 interventions {args.stage} on {device}: {root}", flush=True)
    with run.run_lock(root):
        for dataset in args.dataset or DATASETS:
            data = run.load_data(run.PROJECT / "data", dataset)
            lookup = fit_uncertainty(data)
            for name in args.model or MODELS:
                run_pair(data, name, device, root, lookup, args.stage)


def run_pair(data, name, device, root, lookup, stage):
    model, digest = checkpoint_model(data, name, device)
    preflight(model, data, lookup, device)
    label = f"{data.name}/{name}"
    print(f"{label}: preflight passed", flush=True)
    if stage == "preflight":
        return

    smoke = stage == "smoke"
    folder = root / data.name / name
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(dataset=data.name, model=name, checkpoint_sha256=digest, data_sha256=data.digest,
                device=str(device), torch=str(torch.__version__), smoke=smoke, variants=list(VARIANTS),
                recent=RECENT, prior_count=PRIOR_COUNT, clean_tolerance=CLEAN_TOLERANCE,
                sources={file: run.fingerprint(run.D2 / file)
                         for file in ("interventions.py", "run_interventions.py")})
    manifest = folder / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError(f"Run contract differs at {manifest}. Use a fresh --run-dir.")
    run.json_file(manifest, spec)
    for split, split_name, stages in ((1, "validation", ("validate", "run", "smoke")),
                                      (2, "test", ("test", "run", "smoke"))):
        if stage not in stages:
            continue
        out = folder / split_name
        files = ("metrics.csv", "origins.csv", "curves.png")
        if split == 1:
            files += ("calibration.csv", "selection.csv")
        done = out / "complete.json"
        if done.is_file() and all((out / file).is_file() for file in files):
            print(f"{label}/{split_name}: already complete", flush=True)
            continue
        if split == 2 and not all((folder / "validation" / file).is_file()
                                  for file in ("complete.json", "selection.csv")):
            raise ValueError(f"Validate {label} before testing.")
        out.mkdir(exist_ok=True)
        done.unlink(missing_ok=True)
        started = perf_counter()
        rows = evaluate(model, data, split, device, out, lookup, smoke)
        if split == 1:
            run.write_csv(out / "calibration.csv", calibration(data, lookup))
            run.write_csv(out / "selection.csv", (dict(dataset=data.name, model=name, **row)
                                                 for row in selection(rows)))
        checked = check_frozen_replay(data, name, rows) if split == 2 and not smoke else 0
        plot_curves(data, rows, out / "curves.png")
        run.json_file(done, dict(seconds=perf_counter()-started, rows=len(rows),
                                 original_baseline_rows_checked=checked))
        print(f"{label}/{split_name}: complete in {perf_counter()-started:.1f}s", flush=True)



if __name__ == "__main__":
    main()
