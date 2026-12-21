"""Forecast-time ablations using observed history and training-only statistics."""

import numpy as np
import torch

from protocol import WINDOW

VARIANTS = ("baseline", "adaptive", "binary_mask", "uncertainty", "combined")
RECENT = 48
PRIOR_COUNT = 12
EPS = 1e-5


def gap_statistics(series, observed, max_age=WINDOW - 1):
    """Simulate hiding every intermediate reading after each observed anchor."""
    channels = series.shape[1]
    sums = np.zeros((max_age + 2, channels), dtype=np.float64)
    counts = np.zeros(sums.shape, dtype=np.int64)
    for age in range(1, max_age + 1):
        difference = series[age:] - series[:-age]
        valid = True if observed is None else observed[age:] & observed[:-age]
        sums[age] = np.square(difference, dtype=np.float64).sum(axis=0, where=valid)
        counts[age] = len(difference) if observed is None else valid.sum(axis=0)
    # When there is no observed anchor, the baseline fills with the training mean.
    valid = True if observed is None else observed
    sums[-1] = np.square(series, dtype=np.float64).sum(axis=0, where=valid)
    counts[-1] = len(series) if observed is None else valid.sum(axis=0)
    return sums, counts


def fit_uncertainty(data):
    lo, hi = data.bounds[0]
    observed = None if data.observed is None else data.observed[lo:hi]
    totals, counts = gap_statistics(data.series[lo:hi], observed)
    pooled = totals.sum(axis=1, keepdims=True) / counts.sum(axis=1, keepdims=True).clip(min=1)
    return ((totals + PRIOR_COUNT * pooled) / (counts + PRIOR_COUNT)).astype(np.float32)


def past_reading_indices(observed):
    """Return the latest observed index at or before each step of one split."""
    steps = np.arange(len(observed), dtype=np.int32)[:, None]
    return np.maximum.accumulate(np.where(observed, steps, -1), axis=0)


def observation_ages(observed, starts, previous):
    """Age zero marks observed readings. WINDOW marks absence of a past anchor."""
    steps = starts[:, None, None] + np.arange(observed.shape[1], dtype=np.int32)[None, :, None]
    actual = np.where(observed, steps, previous[:, None, :])
    last = np.maximum.accumulate(actual, axis=1)
    age = np.minimum(steps - last, WINDOW - 1)
    return np.where(last < 0, WINDOW, age)


def full_window_stats(x):
    center = x.mean(dim=1, keepdim=True)
    scale = ((x - center).var(dim=1, keepdim=True, unbiased=False) + EPS).sqrt()
    return center, scale


def adaptive_stats(x, observed):
    values, valid = x[:, -RECENT:], observed[:, -RECENT:]
    denom = valid.sum(dim=1, keepdim=True).to(x.dtype) + PRIOR_COUNT
    # The standardization prior has mean 0 and second moment 1. Blend moments
    # before subtracting the squared blended mean to retain between-group spread.
    values = torch.where(valid, values, 0.0)
    center = values.sum(dim=1, keepdim=True) / denom
    second_moment = (values.square().sum(dim=1, keepdim=True) + PRIOR_COUNT) / denom
    scale = ((second_moment - center.square()).clamp_min(0) + EPS).sqrt()
    return center, scale


def predictions(model, x, observed, uncertainty, variants):
    """Apply interventions to a frozen forecaster in normalized coordinates."""
    default_center, default_scale = full_window_stats(x)
    recent_center, recent_scale = adaptive_stats(x, observed)
    weight = (1 + uncertainty).reciprocal()
    for variant in variants:
        if variant == "baseline":
            yield variant, model(x)
            continue
        center, scale = (recent_center, recent_scale) if variant in ("adaptive", "combined") else (
            default_center, default_scale
        )
        normalized = (x - center) / scale
        if variant == "binary_mask":
            normalized = torch.where(observed, normalized, 0.0)
        elif variant in ("uncertainty", "combined"):
            normalized = normalized * weight
        yield variant, model.project_targets(model.forecast(normalized) * scale + center)
