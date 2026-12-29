"""Seeded fixtures retaining unmasked truth."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Simulation:
    complete: pd.DataFrame
    returns: pd.DataFrame
    covariance: pd.DataFrame
    seed: int


def synthetic(n: int = 500, seed: int = 7, *, gaps: bool = True) -> Simulation:
    """Generate zero-mean Gaussian daily returns with a late start and optional holes."""
    if n < 6:
        raise ValueError("Need six or more rows")
    rng = np.random.default_rng(seed)
    names = ["Old", "New", "Fund"]
    loading = np.array([0.01, 0.012, 0.008])
    cov = np.outer(loading, loading) + np.eye(3) * 0.0001
    x = pd.DataFrame(
        rng.multivariate_normal(np.zeros(3), cov, n),
        columns=names,
        index=pd.bdate_range("2000-01-03", periods=n),
    )
    y = x.copy()
    y.iloc[: n // 2, 1] = np.nan
    if gaps:
        y.iloc[2::13, 2] = np.nan
    return Simulation(x, y, pd.DataFrame(cov, index=names, columns=names), seed)
