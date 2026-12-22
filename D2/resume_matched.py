import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK","1")
"""Paired clean and shifted evaluation and reproducible output tables."""

import csv
import io
from pathlib import Path

import numpy as np
import torch

from protocol import (
    OUTAGE_STEPS, SEVERITIES, WINDOW, drift, event_origins, event_strata,
    origins, outage, outage_mask, regime, windows,
)


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        raise ValueError(f"No rows for {path}")
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    temp.replace(path)


def errors(model, series, at, device, batch_size, *, input_series=None, observed=None, target_mask=None, adaptive_data=None):
    absolute = np.empty((len(at), WINDOW, series.shape[1]), dtype=np.float32)
    start = 0
    with torch.inference_mode():
        for batch in np.array_split(at, (len(at) + batch_size - 1) // batch_size):
            x, y = windows(series, batch)
            if input_series is not None:
                x, _ = windows(input_series, batch)
            if observed is not None:
                x = outage(x, observed)
            tensor = torch.from_numpy(x).to(device)
            if adaptive_data is None:
                pred = model(tensor).cpu().numpy()
            else:
                from training_arms import adaptive_predict
                pred = adaptive_predict(model, tensor, adaptive_data, batch, observed).cpu().numpy()
            if pred.shape != y.shape or not np.isfinite(pred).all():
                raise ValueError(f"Expected finite predictions with shape {y.shape}; got {pred.shape}")
            err = np.abs(pred - y)
            mask = None if target_mask is None else target_mask(batch)
            if mask is not None:
                err[~mask] = np.nan
            absolute[start:start + len(batch)] = err
            start += len(batch)
    return absolute


def metrics(shifted, clean, masked=False):
    if masked:
        valid = np.isfinite(clean)
        shifted, clean = shifted[valid], clean[valid]
    if not clean.size:
        return dict.fromkeys(("mae", "rmse", "clean_mae", "clean_rmse", "delta_mae", "delta_rmse",
                              "relative_mae", "relative_rmse"), "")
    mae, clean_mae = shifted.mean(dtype=np.float64), clean.mean(dtype=np.float64)
    rmse = np.sqrt(np.square(shifted).mean(dtype=np.float64))
    clean_rmse = np.sqrt(np.square(clean).mean(dtype=np.float64))
    return {
        "mae": mae, "rmse": rmse, "clean_mae": clean_mae, "clean_rmse": clean_rmse,
        "delta_mae": mae - clean_mae, "delta_rmse": rmse - clean_rmse,
        "relative_mae": (mae - clean_mae) / clean_mae if clean_mae else "",
        "relative_rmse": (rmse - clean_rmse) / clean_rmse if clean_rmse else "",
    }


def evaluate(model, data, device, out, checkpoint, batch_size, *, smoke=False, adaptive=False):
    model.eval()
    test = data.bounds[-1]
    base_at = origins(test, 4)
    if smoke:
        base_at = base_at[np.linspace(0, len(base_at) - 1, min(64, len(base_at)), dtype=int)]
    events = list(event_origins(test))
    if smoke:
        events = [(event, at[::8]) for event, at in events]

    universal = np.unique(np.concatenate([base_at, *(at for _, at in events)]))
    masked = data.observed is not None

    def predict(series, at, **kwargs):
        return errors(model, series, at, device, batch_size, target_mask=data.target_mask if masked else None,
                      adaptive_data=data if adaptive else None, **kwargs)

    clean_errors = predict(data.series, universal)
    identity = dict(dataset=data.name, model=model.model_architecture, checkpoint=checkpoint)
    summary, leads, channels, per_origin = [], [], [], []

    def control(at, series, observed=None):
        if not np.array_equal(series, data.series):
            raise ValueError("Zero severity changed the input or targets")
        if observed is not None:
            if not observed.all():
                raise ValueError("Zero outage unexpectedly masked inputs")
            for i in range(0,len(at),batch_size):
                x,_=windows(series,at[i:i+batch_size])
                if not np.array_equal(outage(x,observed),x):
                    raise ValueError("Zero outage modified the inputs")
        indices=np.searchsorted(universal,at)
        if not np.array_equal(universal[indices],at):
            raise ValueError("Unmatched control origins")
        return clean_errors[indices]

    def record(name, severity, at, shifted, subsets=None, event=None):
        clean = clean_errors[np.searchsorted(universal, at)]
        keys = {**identity, "scenario": name, "severity": severity, "event": "" if event is None else event}
        if severity == 0 and not np.allclose(shifted, clean, atol=2e-5, rtol=1e-5, equal_nan=True):
            raise ValueError(f"{name}: severity-zero predictions differ from clean.")
        groups = {"all": np.ones(len(at), dtype=bool), **(subsets or {})}
        for stratum, mask in groups.items():
            if mask.any():
                summary.append({**keys, "stratum": stratum, "origins": int(mask.sum()),
                                **metrics(shifted[mask], clean[mask], masked)})
        for lead in range(WINDOW):
            leads.append({**keys, "lead": lead + 1, "origins": len(at),
                          **metrics(shifted[:, lead], clean[:, lead], masked)})
        for i, channel in enumerate(data.channels):
            for units, scale in (("standardized", 1), ("original", data.scale[i])):
                channels.append({**keys, "channel": channel, "units": units,
                                 **metrics(shifted[:, :, i] * scale, clean[:, :, i] * scale, masked)})
        for origin, s, c in zip(at, shifted, clean):
            if masked:
                valid = np.isfinite(c)
                s, c = s[valid], c[valid]
            hours = (origin - event) * data.step_minutes / 60 if event is not None else None
            per_origin.append({
                **keys, "origin": int(origin), "forecast_time": str(data.dates.iloc[origin]),
                "hours_from_event": "" if hours is None else int(hours) if hours.is_integer() else hours,
                "count": s.size, "sum_abs": s.sum(dtype=np.float64),
                "sum_squared": np.square(s).sum(dtype=np.float64),
                "clean_sum_abs": c.sum(dtype=np.float64),
                "clean_sum_squared": np.square(c).sum(dtype=np.float64),
            })

    base_clean = clean_errors[np.searchsorted(universal, base_at)]
    record("clean", 0, base_at, base_clean)
    test_fraction = (base_at - test[0]) / (test[1] - test[0])
    thirds = {"early": test_fraction < 1/3, "middle": (test_fraction >= 1/3) & (test_fraction < 2/3),
              "late": test_fraction >= 2/3}
    for severity in SEVERITIES:
        shifted = drift(data.series, test[0], data.panel, severity)
        record("drift", severity, base_at, control(base_at, shifted) if severity == 0 else predict(data.series, base_at, input_series=shifted), thirds)
    masks = {f"outage_{steps}": outage_mask(data.panel, steps, len(data.channels)) for steps in OUTAGE_STEPS}
    for steps in OUTAGE_STEPS:
        record("outage", steps, base_at, control(base_at, data.series, masks["outage_0"]) if steps == 0 else predict(data.series, base_at, observed=masks[f"outage_{steps}"]))
    for event, at in events:
        for severity in SEVERITIES:
            shifted = regime(data.series, event, severity)
            record("regime", severity, at, control(at, shifted) if severity == 0 else predict(shifted, at), event_strata(at, event), event=event)

    # Retain a compact example per scenario for input/target inspection.
    sample_at = base_at[len(base_at) // 2:len(base_at) // 2 + 1]
    x, y = windows(data.series, sample_at)
    event, event_at = events[1]
    transition_at = event_at[np.abs(event_at - event).argmin():][:1]
    regime_x, regime_y = windows(regime(data.series, event, 1), transition_at)
    target_masks = {}
    if masked:
        target_masks = {"base_target_observed": data.target_mask(sample_at),
                        "regime_target_observed": data.target_mask(transition_at)}
    trace = io.BytesIO()
    np.savez_compressed(
        trace, base_origins=base_at, sample_origin=sample_at, panel=data.panel,
        observed_true_means_present=True, clean_input=x, clean_target=y, **masks,
        drift_input=windows(drift(data.series, test[0], data.panel, 1), sample_at)[0],
        outage_input=outage(x, masks["outage_48"]), regime_event=event,
        regime_origin=transition_at, regime_input=regime_x, regime_target=regime_y,
        regime_clean_input=windows(data.series, transition_at)[0],
        regime_clean_target=windows(data.series, transition_at)[1],
        **{f"regime_origins_{index}": at for index, (_, at) in enumerate(events)}, **target_masks,
    )
    temp = out / "scenario_inputs.npz.tmp"
    temp.write_bytes(trace.getvalue())
    temp.replace(out / "scenario_inputs.npz")
    for file, rows in (("metrics.csv", summary), ("leads.csv", leads), ("channels.csv", channels),
                       ("origins.csv", per_origin)):
        write_csv(out / file, rows)

def resume():
    import argparse
    import matched
    import run
    parser=argparse.ArgumentParser()
    parser.add_argument("host",choices=["m4","m5"])
    host=parser.parse_args().host
    if not torch.backends.mps.is_available():
        parser.error("MPS unavailable")
    if run.fingerprint(run.D2/"evaluate.py")!="5c93e33dd5af7d769054469ea2fd223522663a436e063c3e742f86540cfcbae8":
        parser.error("Unexpected evaluator version. Keep the original D2-Matched files intact.")
    torch.set_num_threads(2)
    root=run.PROJECT/f"matched-{host}-mps"
    if not (root/"manifest.json").exists():
        parser.error("Expected an existing matched run")
    run.evaluate=evaluate
    run.json_file(root/"control_fix.json",dict(evaluator=run.fingerprint(Path(__file__)),
        change="Reuse clean error after exact zero-input and origin checks for pending evaluations"))
    matched.run_queue(host,torch.device("mps"),False)

if __name__=="__main__":
    resume()
