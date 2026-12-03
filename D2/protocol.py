"""Data and deterministic scenario definitions for the D2 baseline."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ETT_DATASETS = ("ETTh1", "ETTh2")
DATASETS = (*ETT_DATASETS, "Electricity", "METR-LA")
DATA_FILES = {"Electricity": "electricity_hourly_dataset.zip", "METR-LA": "METR-LA.csv"}
CHANNELS = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
WINDOW = 96
OFFSETS = np.arange(-WINDOW, WINDOW)
SEVERITIES = (0.0, 0.25, 0.5, 0.75, 1.0)
OUTAGE_STEPS = (0, 6, 12, 24, 48)
OUTAGE_HOURS = OUTAGE_STEPS
SEED = 42


@dataclass
class Data:
    name: str
    series: np.ndarray
    dates: pd.Series
    mean: np.ndarray
    scale: np.ndarray
    bounds: tuple
    panel: np.ndarray
    digest: str
    channels: tuple
    step_minutes: int
    observed: np.ndarray | None = None

    def target_mask(self, at):
        if self.observed is None:
            return None
        return self.observed[at[:, None] + OFFSETS[WINDOW:]]

    def metadata(self):
        result = {
            "dataset": self.name, "sha256": self.digest, "channels": list(self.channels),
            "mean": self.mean.tolist(), "scale": self.scale.tolist(),
            "split_ranges": {
                name: {"start": lo, "end_exclusive": hi,
                       "first": str(self.dates.iloc[lo]), "last": str(self.dates.iloc[hi - 1])}
                for name, (lo, hi) in zip(("train", "validation", "test"), self.bounds)
            },
            "sensor_panel": [self.channels[i] for i in self.panel],
        }
        if self.name not in ETT_DATASETS:
            result.update(step_minutes=self.step_minutes, fault_panel_size=len(self.panel),
                          missing_fraction=0.0 if self.observed is None else float(1 - self.observed.mean()))
        return result


def read_electricity(path):
    names, starts, values = [], [], []
    with ZipFile(path) as archive, archive.open("electricity_hourly_dataset.tsf") as stream:
        for raw in stream:
            line = raw.decode("windows-1252").strip()
            if not line or line.startswith(("#", "@")):
                continue
            name, start, series = line.split(":", 2)
            names.append(name)
            starts.append(start)
            values.append(np.fromstring(series, sep=",", dtype=np.float64))
    if len(set(names)) != 321 or len(names) != 321 or any(len(series) != 26304 for series in values) or len(set(starts)) != 1:
        raise ValueError(f"{path}: expected 321 aligned hourly customer series with 26,304 values each.")
    first = pd.to_datetime(starts[0], format="%Y-%m-%d %H-%M-%S")
    dates = pd.date_range(first, periods=26304, freq="h")
    frame = pd.DataFrame(np.stack(values, axis=1), columns=names)
    frame.insert(0, "date", dates)
    return frame


def read_frame(path, name):
    if name == "Electricity":
        return read_electricity(path)
    frame = pd.read_csv(path, float_precision="round_trip")
    if name == "METR-LA":
        if frame.shape != (34272, 208) or frame.columns[0] != "Unnamed: 0":
            raise ValueError(f"{path}: expected the DCRNN CSV mirror with 34,272 rows and 207 sensors.")
        return frame.rename(columns={frame.columns[0]: "date"})
    if tuple(frame.columns) != ("date", *CHANNELS):
        raise ValueError(f"{path}: unexpected CSV columns.")
    return frame


def load_data(root, name):
    path = Path(root) / DATA_FILES.get(name, f"{name}.csv")
    frame = read_frame(path, name)
    channels = tuple(frame.columns[1:])
    step_minutes = 5 if name == "METR-LA" else 60
    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.isna().any() or not dates.diff().iloc[1:].eq(pd.Timedelta(minutes=step_minutes)).all():
        raise ValueError(f"{path}: expected unique chronological timestamps every {step_minutes} minutes.")
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    observed = None
    if name == "METR-LA":
        observed = np.isfinite(values) & (values > 0)
        values = np.where(observed, values, np.nan)
    elif not np.isfinite(values).all():
        raise ValueError(f"{path}: expected finite sensor readings.")
    size = len(values)
    train_end, val_end = size * 3 // 5, size * 4 // 5
    bounds = ((0, train_end), (train_end, val_end), (val_end, size))
    if any(hi - lo < 2 * WINDOW for lo, hi in bounds):
        raise ValueError(f"{path}: all splits need at least {2 * WINDOW} rows.")
    training = values[:train_end]
    if observed is not None and (observed[:train_end].sum(axis=0) < 2).any():
        raise ValueError(f"{path}: every sensor needs at least two observed training readings.")
    mean = training.mean(axis=0) if observed is None else np.nanmean(training, axis=0)
    scale = training.std(axis=0, ddof=1) if observed is None else np.nanstd(training, axis=0, ddof=1)
    scale[scale == 0] = 1
    panel_size = round(len(channels) * 3 / len(CHANNELS))
    panel = np.sort(np.random.default_rng([SEED, DATASETS.index(name)]).choice(len(channels), panel_size, replace=False))
    series = ((values - mean) / scale).astype(np.float32)
    if observed is not None:
        # Forward fill within each split. Standardized zero is the training mean.
        for lo, hi in bounds:
            series[lo:hi] = pd.DataFrame(series[lo:hi]).ffill().fillna(0).to_numpy()
    return Data(name, series, dates, mean, scale, bounds, panel,
                sha256(path.read_bytes()).hexdigest(), channels, step_minutes, observed)


def origins(bounds, stride=1):
    lo, hi = bounds
    return np.arange(lo + WINDOW, hi - WINDOW + 1, stride, dtype=np.int64)


def windows(series, at):
    values = series[at[:, None] + OFFSETS]
    return values[:, :WINDOW], values[:, WINDOW:]


def drift(series, test_start, panel, severity):
    shifted = series.copy()
    ramp = np.linspace(0, 1, len(series) - test_start, dtype=np.float32)[:, None]
    values = shifted[test_start:, panel]
    shifted[test_start:, panel] = (1 + 0.5 * severity * ramp) * values + severity * ramp
    return shifted


def regime(series, event, severity):
    shifted = series.copy()
    if severity:
        memory, offset = 0.65 * severity, 0.75 * severity
        for t in range(event, len(series)):
            shifted[t] = (1 - memory) * (series[t] + offset) + memory * shifted[t - 1]
    return shifted


def forward_fill(inputs, observed):
    # In standardized coordinates the frozen training mean is zero.
    filled = inputs.copy()
    previous = np.zeros_like(filled[:, 0])
    for step in range(filled.shape[1]):
        previous = np.where(observed[:, step], inputs[:, step], previous)
        filled[:, step] = previous
    return filled


def outage_mask(panel, steps, channels=len(CHANNELS)):
    observed = np.ones((WINDOW, channels), dtype=bool)
    if steps:
        observed[-steps:, panel] = False
    return observed


def outage(inputs, observed):
    return forward_fill(inputs, np.broadcast_to(observed, inputs.shape))


def event_origins(test):
    lo, hi = test
    for fraction in (0.25, 0.5, 0.75):
        event = lo + int((hi - lo) * fraction)
        at = np.arange(event - 192, event + 193, 4, dtype=np.int64)
        at = at[(at - WINDOW >= lo) & (at + WINDOW <= hi)]
        yield event, at


def event_strata(at, event):
    return {
        "pre": at + WINDOW <= event,
        "transition": (at + WINDOW > event) & (at - WINDOW < event),
        "transition_unseen": (at + WINDOW > event) & (at <= event),
        "transition_observed": (at > event) & (at - WINDOW < event),
        "post": at - WINDOW >= event,
    }
