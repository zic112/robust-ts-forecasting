"""Single-factor training interventions for D2."""
import numpy as np
import torch
from interventions import adaptive_stats
from protocol import OFFSETS, WINDOW, OUTAGE_STEPS, SEED


def augment(x, panel_size, rng):
    # Independent RNG keeps dropout and the baseline shuffle paired.
    for row in x:
        if rng.random() < 0.5:
            length = int(rng.choice(OUTAGE_STEPS[1:]))
            sensors = rng.choice(row.shape[1], panel_size, replace=False)
            row[-length:, sensors] = row[-length-1, sensors]
    return x


def adaptive_predict(model, x, data, at, synthetic=None):
    mask = np.ones(tuple(x.shape), dtype=bool) if data.observed is None else (
        data.observed[at[:, None] + OFFSETS[:WINDOW]])
    if synthetic is not None:
        mask &= synthetic
    center, scale = adaptive_stats(x, torch.from_numpy(mask).to(x.device))
    return model.project_targets(model.forecast((x-center)/scale)*scale + center)


def outage_rng(epoch):
    return np.random.default_rng([SEED, epoch, 721])
