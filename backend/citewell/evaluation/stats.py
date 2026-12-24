"""Small statistics helpers for reporting evaluation results honestly."""

from typing import Sequence, Tuple

import numpy as np


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> Tuple[float, float, float]:
    """
    Mean and a percentile bootstrap confidence interval: (mean, low, high).

    With a few dozen questions a single question moves a headline number by several points, so a
    bare "MRR 0.92" overstates what the evaluation can tell apart. Resampling the per-question
    scores with replacement shows how much the mean would plausibly vary. Deterministic for a
    fixed seed, so reports are reproducible.
    """
    data = np.asarray(list(values), dtype="float64")
    if data.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(data.mean())
    if data.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    resampled = rng.choice(data, size=(n_resamples, data.size), replace=True).mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(resampled, [tail, 1.0 - tail])
    return mean, float(low), float(high)
