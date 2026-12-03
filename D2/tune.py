"""Select a D2 learning rate on clean validation data, then continue the winning run."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

# Import the existing runner before torch so its MPS fallback setting is applied.
import run as baseline
import torch

RATES = (0.0001, 0.0005)
PILOT_EPOCHS = 5


@contextmanager
def learning_rate(name, rate):
    """Supply one candidate to the existing model and optimizer factories."""
    original = baseline.HPARAMS[name]
    baseline.HPARAMS[name] = {**original, "lr": rate}
    try:
        yield
    finally:
        baseline.HPARAMS[name] = original


def trial_contract(data, name, device, smoke, pilot_epochs):
    configuration = baseline.contract(data, name, device, smoke)
    configuration["code"][str(Path(__file__).resolve().relative_to(baseline.PROJECT))] = (
        baseline.fingerprint(Path(__file__))
    )
    configuration["lr_search"] = {
        "rates": list(RATES), "pilot_epochs": pilot_epochs,
        "criterion": "minimum_clean_validation_mse", "tie_break": "lower_learning_rate",
    }
    return configuration


def fit_pair(data, name, device, out, smoke):
    pilot_epochs = 1 if smoke else PILOT_EPOCHS
    trials = []
    for rate in RATES:
        folder = out / "lr_trials" / f"{rate:g}"
        with learning_rate(name, rate):
            configuration = trial_contract(data, name, device, smoke, pilot_epochs)
            configuration["budget"] = {**configuration["budget"], "epochs": pilot_epochs}
            print(f"{data.name}/{name}: pilot lr={rate:g}", flush=True)
            baseline.train(data, name, device, folder, configuration)
        trial = json.loads((folder / "training.json").read_text())
        trials.append({
            "lr": rate, "pilot_epochs": trial["recorded_epochs"],
            "best_epoch": trial["best_epoch"], "best_validation_mse": trial["best_validation_mse"],
            "fit_seconds": trial["fit_seconds"], "checkpoint": str((folder / "latest.pt").relative_to(out)),
        })

    winner = min(trials, key=lambda item: (item["best_validation_mse"], item["lr"]))
    baseline.write_csv(out / "lr_trials.csv", ({**trial, "selected": trial is winner} for trial in trials))
    print(f"{data.name}/{name}: selected lr={winner['lr']:g}, pilot val MSE="
          f"{winner['best_validation_mse']:.5f}", flush=True)

    with learning_rate(name, winner["lr"]):
        configuration = trial_contract(data, name, device, smoke, pilot_epochs)
        if smoke:
            configuration["budget"] = {**configuration["budget"], "epochs": 2}
        latest, best = out / "latest.pt", out / "best.pt"
        if not latest.exists() and not best.exists():
            pilot = torch.load(out / winner["checkpoint"], map_location="cpu", weights_only=True)
            pilot_contract = {**configuration, "budget": {**configuration["budget"], "epochs": pilot_epochs}}
            if pilot["contract"] != pilot_contract or len(pilot["history"]) != pilot_epochs:
                raise ValueError(f"{out}: winning pilot checkpoint differs from the trial contract.")
            # Carry optimizer state, the validation history, and the best weights
            # into the full run. Pilot epochs count toward its training cap.
            baseline.torch_file(latest, {**pilot, "contract": configuration})
        baseline.train(data, name, device, out, configuration)
        baseline.run_evaluation(data, name, device, out, configuration, smoke)


def selected_rates(root):
    import csv

    rows = []
    for path in sorted(root.glob("*/*/lr_trials.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                rows.append({"dataset": path.parent.parent.name, "model": path.parent.name, **row})
    if rows:
        baseline.write_csv(root / "lr_selection.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "smoke", "run"))
    parser.add_argument("--device", choices=("mps", "cpu", "auto"), default="auto")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--dataset", choices=baseline.DATASETS, action="append")
    parser.add_argument("--model", choices=baseline.MODELS, action="append")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this process. Use --device cpu or run from the Mac Terminal.")
    use_mps = args.device != "cpu" and torch.backends.mps.is_available()
    device = torch.device("mps" if use_mps else "cpu")
    torch.set_num_threads(2)
    directories = {"preflight": "lr-preflight", "smoke": "lr-smoke", "run": "lr-tuned"}
    root = (args.run_dir or baseline.D2 / "runs" / directories[args.stage]).resolve()
    historic = baseline.D2 / "runs" / "baseline"
    if root == historic or historic in root.parents:
        parser.error("Use an output directory outside the original D2 baseline.")
    sources = json.loads((baseline.D2 / "data_sources.json").read_text())
    print(f"D2 learning-rate {args.stage} on {device}: {root}", flush=True)
    with baseline.run_lock(root):
        checks = []
        for dataset in args.dataset or baseline.DATASETS:
            data = baseline.load_data(baseline.PROJECT / "data", dataset)
            source = sources[dataset]
            if data.digest != source["sha256"]:
                raise ValueError(f"{dataset} does not match the recorded source checksum.")
            baseline.json_file(root / f"{dataset}-data.json", {**data.metadata(), "source": source})
            if args.stage != "run":
                baseline.validate_protocol(data)
            for name in args.model or baseline.MODELS:
                if args.stage != "run":
                    for rate in RATES:
                        with learning_rate(name, rate):
                            checks.append({**baseline.model_check(data, name, device), "lr": rate})
                    print(f"{dataset}/{name}: both learning-rate preflights passed", flush=True)
                if args.stage != "preflight":
                    fit_pair(data, name, device, root / dataset / name, args.stage == "smoke")
                    selected_rates(root)
        if checks:
            baseline.json_file(root / "checks.json", checks)
        if args.stage != "preflight":
            from report import report
            report(root)


if __name__ == "__main__":
    main()
