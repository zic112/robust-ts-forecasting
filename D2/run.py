"""Run the D2 baseline locally with a frozen, matched protocol."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch

from evaluate import evaluate, write_csv
from protocol import (
    CHANNELS, DATASETS as SUPPORTED_DATASETS, ETT_DATASETS as DATASETS, OUTAGE_STEPS, SEED, WINDOW,
    drift, event_origins, event_strata,
    forward_fill, load_data, origins, outage, outage_mask, regime, windows,
)

D2 = Path(__file__).resolve().parent
PROJECT = D2.parent
BENCHMARK = PROJECT / "SensorFault-Bench"
sys.path[:0] = [str(PROJECT), str(BENCHMARK)]

import d2_forecasters
from d2_benchmark import HPARAMS

MODELS = ("iTransformer", "GAT", "Autoformer", "Informer")
EXPECTED = {"Informer": 52615, "Autoformer": 53642, "iTransformer": 53584, "GAT": 54560}
# Match parameter counts by resizing only the two channel-dependent backbones.
# Each tuple stores model width, feed-forward width, and trainable parameters.
WIDE_MODELS = {
    "Electricity": {"Informer": (28, 64, 54245), "Autoformer": (20, 64, 53934)},
    "METR-LA": {"Informer": (32, 68, 54075), "Autoformer": (24, 96, 54150)},
}
LEGACY_ETT_CODE = {
    "D2/run.py": "04bc47b4d16dd171e75a580ffe547fbe74bd8772469eca5e9e90a0589038bb23",
    "D2/protocol.py": "1e069634719edf86502e7e5c5c31d69ced33363a81b72c0f3d144a4e5b2de6ef",
    "D2/evaluate.py": "3db4217bea03151aec54ecee43a042de6d260f77717d771eaa2d897645d4cf3a",
}
BATCH = 16
FULL = dict(epochs=200, train_windows=10000, val_windows=3000, patience=10)
SMOKE = dict(FULL, epochs=1, train_windows=32, val_windows=16)
OUTPUTS = ("metrics.csv", "leads.csv", "channels.csv", "origins.csv", "scenario_inputs.npz")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def json_file(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def torch_file(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


@contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A D2 process already holds the lock for {root}.") from exc
        yield


def model_settings(name, dataset=None):
    widths = WIDE_MODELS.get(dataset, {}).get(name)
    if widths is None:
        return HPARAMS[name], EXPECTED[name]
    width, hidden, size = widths
    return {**HPARAMS[name], "d_model": width, "d_ff": hidden}, size


def open_model(name, device, data=None):
    params, expected = model_settings(name, data.name if data else None)
    channels = len(data.channels) if data else len(CHANNELS)
    torch.manual_seed(SEED)
    model = getattr(d2_forecasters, name)(
        d_input_features=channels, d_target_features=channels,
        d_seq_in=WINDOW, d_seq_out=WINDOW, target_indices=list(range(channels)),
        **params,
    )
    size = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if size != expected:
        raise ValueError(f"{name} has {size} trainable parameters, expected {expected}.")
    return model.to(device)


def contract(data, name, device, smoke):
    source_files = [D2 / file for file in ("run.py", "protocol.py", "evaluate.py")]
    source_files += [PROJECT / file for file in ("d2_forecasters.py", "d2_benchmark.py")]
    source_files += sorted((BENCHMARK / "models" / "components").glob("*.py"))
    source_files.append(BENCHMARK / "models" / "base_module.py")
    return {
        "data": data.metadata(), "model": name, "hparams": model_settings(name, data.name)[0],
        "seed": SEED, "window": WINDOW, "batch_size": BATCH,
        "budget": SMOKE if smoke else FULL, "profile": "smoke" if smoke else "full",
        "device": str(device), "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": np.__version__,
        "mps_cpu_fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
        "code": {str(path.relative_to(PROJECT)): fingerprint(path) for path in source_files},
    }


def compatible(saved, current):
    if saved == current:
        return True
    previous = {"D2/run.py": "a5f136219d72ecfe8f3949df3031c31c8b5cba322f082a1a3cd70abe14cf5adc",
                "D2/evaluate.py": "5032cbc2bc214c4cab846ec3c6e339dbd0571393948980047475e4858d3e7aff"}
    if "arm" not in current and saved == {**current, "code": {**current["code"], **previous}}:
        return True
    if current["data"]["dataset"] not in DATASETS:
        return False
    # The ETTh data, objective, and evaluation are unchanged. Accept the
    # recorded pre-extension runner hashes while still checking every field.
    return saved == {**current, "code": {**current["code"], **LEGACY_ETT_CODE}}


def sampled_origins(data, count, split):
    rng = np.random.default_rng([SEED, split])
    return rng.choice(origins(data.bounds[split]), size=count, replace=True)


def validate_protocol(data):
    assert np.isfinite(data.series).all()
    training = data.series[:data.bounds[0][1]]
    if data.observed is not None:
        training = np.where(data.observed[:len(training)], training, np.nan)
    np.testing.assert_allclose(np.nanmean(training, axis=0, dtype=np.float64), 0, atol=2e-6)
    for bounds in data.bounds:
        at = origins(bounds)
        assert at[0] - WINDOW == bounds[0] and at[-1] + WINDOW == bounds[1]
    test = data.bounds[-1]
    at = origins(test, 4)[-4:]
    x, y = windows(data.series, at)
    for hours in OUTAGE_STEPS:
        mask = outage_mask(data.panel, hours, len(data.channels))
        assert (~mask).sum() == hours * len(data.panel)
        fixed = outage(x, mask)
        np.testing.assert_array_equal(fixed[:, mask], x[:, mask])
        if hours:
            expected = x[:, -hours - 1:-hours, data.panel]
            np.testing.assert_array_equal(fixed[:, -hours:, data.panel], np.repeat(expected, hours, axis=1))
        else:
            np.testing.assert_array_equal(fixed, x)
    toy = np.array([[[9.], [8.], [7.], [6.]]], dtype=np.float32)
    np.testing.assert_array_equal(
        forward_fill(toy, np.array([[[False], [True], [False], [True]]])),
        np.array([[[0.], [8.], [8.], [6.]]], dtype=np.float32),
    )
    neutral = drift(data.series, test[0], data.panel, 0)
    np.testing.assert_array_equal(neutral, data.series)
    severe = drift(data.series, test[0], data.panel, 1)
    np.testing.assert_array_equal(severe[:test[0]], data.series[:test[0]])
    untouched = np.setdiff1d(np.arange(len(data.channels)), data.panel)
    np.testing.assert_array_equal(severe[:, untouched], data.series[:, untouched])
    np.testing.assert_allclose(severe[-1, data.panel], 1.5 * data.series[-1, data.panel] + 1)
    np.testing.assert_array_equal(windows(data.series, at)[1], y)
    for event, event_at in event_origins(test):
        np.testing.assert_array_equal(regime(data.series, event, 0), data.series)
        changed = regime(data.series, event, 1)
        np.testing.assert_array_equal(changed[:event], data.series[:event])
        np.testing.assert_allclose(changed[event], .35 * (data.series[event] + .75) + .65 * data.series[event-1])
        wx, wy = windows(changed, np.array([event]))
        cx, cy = windows(data.series, np.array([event]))
        np.testing.assert_array_equal(wx, cx)
        assert not np.array_equal(wy, cy)
        masks = event_strata(event_at, event)
        assert np.all(masks["pre"].astype(int) + masks["transition"] + masks["post"] == 1)
        assert np.array_equal(masks["transition"], masks["transition_unseen"] | masks["transition_observed"])


def batch_loss(model, x, y, mask):
    if mask is None:
        result = model._shared_step(x, y)
        return result["pred"], result["loss"], y.numel()
    count = int(mask.sum())
    pred = model._shared_step(x, None)["pred"]
    observed = torch.from_numpy(mask).to(y.device)
    square = (pred - y).square()
    return pred, torch.where(observed, square, 0).sum() / max(count, 1), count


def model_check(data, name, device):
    at = sampled_origins(data, 2, 0)
    x, y = windows(data.series, at)
    model = open_model(name, device, data)
    optimizer = torch.optim.Adam(model.parameters(), lr=HPARAMS[name]["lr"])
    x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    pred, loss, count = batch_loss(model, x, y, data.target_mask(at))
    if pred.shape != y.shape:
        raise ValueError(f"{name}: invalid forecast shape {pred.shape}.")
    if not count:
        raise ValueError(f"{name}: no observed targets in preflight.")
    loss.backward()
    if not loss.isfinite().item() or any(
        p.grad is None or not torch.isfinite(p.grad).all().item() for p in model.parameters()
    ):
        raise ValueError(f"{name}: non-finite or missing gradients.")
    optimizer.step()
    model.eval()
    with torch.inference_mode():
        if not model(x).isfinite().all().item():
            raise ValueError(f"{name}: non-finite forecast after optimizer step.")
    return {"dataset": data.name, "model": name, "parameters": model_settings(name, data.name)[1],
            "device": str(device)}


def batches(data, at, device, rng=None):
    for i in range(0, len(at), BATCH):
        batch = at[i:i + BATCH]
        x, y = windows(data.series, batch)
        if rng is not None:
            from training_arms import augment
            augment(x, len(data.panel), rng)
        yield torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), data.target_mask(batch)


def epoch_loss(model, data, at, device, optimizer=None, arm=None, epoch=None):
    update = optimizer is not None
    model.train(update)
    total = 0.0
    count = 0
    with torch.set_grad_enabled(update):
        rng = None
        if update and arm == "outage":
            from training_arms import outage_rng
            rng = outage_rng(epoch)
        for i, (x, y, mask) in enumerate(batches(data, at, device, rng)):
            if update:
                optimizer.zero_grad(set_to_none=True)
            if arm == "adaptive":
                from training_arms import adaptive_predict
                pred = adaptive_predict(model, x, data, at[i*BATCH:(i+1)*BATCH])
                scored = y.numel() if mask is None else int(mask.sum())
                square = (pred-y).square()
                if mask is not None:
                    square = torch.where(torch.from_numpy(mask).to(device), square, 0)
                mse = square.sum() / max(scored, 1)
            else:
                _, mse, scored = batch_loss(model, x, y, mask)
            value = mse.detach().item()
            if not np.isfinite(value):
                raise ValueError("Training or validation encountered non-finite MSE.")
            if update and scored:
                mse.backward()
                optimizer.step()
            weight = len(x) if mask is None else scored
            total += value * weight
            count += weight
    if not count:
        raise ValueError("Training or validation has no observed targets.")
    return total / count


def train(data, name, device, out, configuration):
    out.mkdir(parents=True, exist_ok=True)
    latest, best = out / "latest.pt", out / "best.pt"
    if best.exists():
        payload = torch.load(best, map_location="cpu", weights_only=True)
        if not compatible(payload["contract"], configuration):
            raise ValueError(f"Checkpoint contract differs at {best}. Use a fresh --run-dir.")
        print(f"{data.name}/{name}: training already complete.", flush=True)
        return

    model = open_model(name, device, data)
    optimizer = torch.optim.Adam(model.parameters(), lr=HPARAMS[name]["lr"])
    budget = configuration["budget"]
    train_at = sampled_origins(data, budget["train_windows"], 0)
    val_at = sampled_origins(data, budget["val_windows"], 1)
    # Match the benchmark's full-batch validation convention.
    val_at = val_at[:(len(val_at) // BATCH) * BATCH]
    history, best_state, best_loss, best_epoch = [], None, float("inf"), -1
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if not compatible(state["contract"], configuration):
            raise ValueError(f"Resume contract differs at {latest}. Use a fresh --run-dir.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_state = state["history"], state["best_model"]
        best_loss, best_epoch = state["best_loss"], state["best_epoch"]

    for epoch in range(len(history), budget["epochs"]):
        if epoch - 1 - best_epoch >= budget["patience"]:
            break
        started = perf_counter()
        torch.manual_seed(SEED + epoch + 1)
        order = np.random.default_rng([SEED, epoch]).permutation(train_at)
        train_mse = epoch_loss(model, data, order, device, optimizer, configuration.get("arm"), epoch)
        val_mse = epoch_loss(model, data, val_at, device, arm=configuration.get("arm"))
        if val_mse < best_loss:
            best_loss, best_epoch = val_mse, epoch
            best_state = {key: weight.detach().cpu().clone() for key, weight in model.state_dict().items()}
        seconds = perf_counter() - started
        history.append(dict(epoch=epoch, train_mse=train_mse, val_mse=val_mse, seconds=seconds))
        torch_file(latest, dict(
            contract=configuration, model=model.state_dict(), optimizer=optimizer.state_dict(),
            history=history, best_model=best_state, best_loss=best_loss, best_epoch=best_epoch,
        ))
        write_csv(out / "training.csv", history)
        print(f"{data.name}/{name} epoch {epoch + 1}: train={train_mse:.5f} val={val_mse:.5f} "
              f"best={best_loss:.5f} ({seconds:.1f}s)", flush=True)

    write_csv(out / "training.csv", history)
    json_file(out / "training.json", dict(
        parameters=model_settings(name, data.name)[1], best_validation_mse=best_loss, best_epoch=best_epoch,
        recorded_epochs=len(history), fit_seconds=sum(row["seconds"] for row in history),
    ))
    torch_file(best, dict(contract=configuration, model=best_state, best_epoch=best_epoch, best_loss=best_loss))


def run_evaluation(data, name, device, out, configuration, smoke):
    checkpoint = out / "best.pt"
    trained = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not compatible(trained["contract"], configuration):
        raise ValueError(f"Evaluation contract differs at {checkpoint}. Use the original run configuration.")
    model = open_model(name, device, data)
    model.load_state_dict(trained["model"])
    checkpoint_hash = fingerprint(checkpoint)
    manifest = out / "evaluation.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["checkpoint_sha256"] == checkpoint_hash and all((out / file).exists() for file in OUTPUTS):
            return
        manifest.unlink()
    started = perf_counter()
    evaluate(model, data, device, out, checkpoint_hash, BATCH, smoke=smoke, adaptive=configuration.get("arm") == "adaptive")
    json_file(manifest, dict(checkpoint_sha256=checkpoint_hash, seconds=perf_counter() - started))
    print(f"{data.name}/{name}: evaluation complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "smoke", "train", "evaluate", "run", "report"))
    parser.add_argument("--device", choices=("mps", "cpu", "auto"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, action="append")
    parser.add_argument("--model", choices=MODELS, action="append")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this process. Use --device cpu or run outside the sandbox.")
    use_mps = args.device != "cpu" and torch.backends.mps.is_available()
    device = torch.device("mps" if use_mps else "cpu")
    torch.set_num_threads(2)
    smoke = args.stage == "smoke"
    datasets = args.dataset or DATASETS
    folder = args.stage if args.stage in ("preflight", "smoke") else "baseline"
    if any(dataset not in DATASETS for dataset in datasets):
        folder += "-extended"
    root = (args.run_dir or D2 / "runs" / folder).resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"D2 {args.stage} on {device}: {root}", flush=True)

    with run_lock(root):
        if args.stage == "report":
            from report import report
            report(root)
            return
        checks = []
        sources = json.loads((D2 / "data_sources.json").read_text())
        for dataset in datasets:
            data = load_data(args.data_dir, dataset)
            source = sources[dataset]
            if data.digest != source["sha256"]:
                raise ValueError(f"{dataset} does not match the recorded source checksum.")
            json_file(root / f"{dataset}-data.json", {**data.metadata(), "source": source})
            if args.stage in ("preflight", "smoke"):
                validate_protocol(data)
            for name in args.model or MODELS:
                if args.stage in ("preflight", "smoke"):
                    checks.append(model_check(data, name, device))
                    print(f"{dataset}/{name}: forward, backward, and optimizer preflight passed", flush=True)
                if args.stage == "preflight":
                    continue
                out = root / dataset / name
                configuration = contract(data, name, device, smoke)
                if args.stage in ("smoke", "train", "run"):
                    train(data, name, device, out, configuration)
                if args.stage in ("smoke", "evaluate", "run"):
                    run_evaluation(data, name, device, out, configuration, smoke)
        if checks:
            json_file(root / "checks.json", checks)
        if args.stage in ("smoke", "evaluate", "run"):
            from report import report
            report(root)


if __name__ == "__main__":
    main()
