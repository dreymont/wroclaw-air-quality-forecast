"""Statistical comparison of forecast errors."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm


def diebold_mariano(
    errors_a: ArrayLike, errors_b: ArrayLike, lags: int = 7
) -> tuple[float, float]:
    """Diebold–Mariano test on absolute errors, with a Newey–West variance.

    A positive statistic means model B has smaller errors than model A.
    """
    d = np.abs(np.asarray(errors_a, dtype=float)) - np.abs(
        np.asarray(errors_b, dtype=float)
    )
    n = len(d)
    centred = d - d.mean()

    variance = centred @ centred / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        variance += 2 * weight * (centred[lag:] @ centred[:-lag]) / n

    statistic = d.mean() / np.sqrt(variance / n)
    p_value = 2 * norm.sf(abs(statistic))
    return float(statistic), float(p_value)


def block_bootstrap_mae(
    errors: ArrayLike, block_days: int = 7, n_resamples: int = 1000, seed: int = 42
) -> tuple[float, float]:
    """95% interval for MAE, resampling blocks of consecutive days."""
    absolute = np.abs(np.asarray(errors, dtype=float))
    n = len(absolute)
    n_blocks = int(np.ceil(n / block_days))
    rng = np.random.default_rng(seed)

    maes = []
    for _ in range(n_resamples):
        starts = rng.integers(0, n - block_days + 1, size=n_blocks)
        sample = np.concatenate(
            [absolute[start : start + block_days] for start in starts]
        )[:n]
        maes.append(sample.mean())

    low, high = np.percentile(maes, [2.5, 97.5])
    return float(low), float(high)
