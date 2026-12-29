"""Joint empirical conditional residual draws."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..exceptions import InsufficientOverlapError, NumericalStabilityError
from .em import Array, groups


@dataclass(frozen=True)
class Completion:
    panels: tuple[pd.DataFrame, ...]
    seed: int | None
    donors: int
    warnings: tuple[str, ...]
    method: str = "Joint residual recycling"
    assumptions: tuple[str, ...] = (
        "Exchangeable residual days",
        "Fixed fitted parameters",
        "One day only",
    )
    version: str = "0.1.0.dev0"


def count(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive integer")


def samples(
    x: Array, mu: Array, s: Array, seed: int | None, min_donors: int
) -> Iterator[Array]:
    count(min_donors)
    rng = np.random.default_rng(seed)
    donors = x[np.isfinite(x).all(axis=1)]
    plans = []
    for rows, o, h in groups(x):
        if not h.size:
            continue
        required = max(min_donors, x.shape[1] + 1)
        if len(donors) < required:
            raise InsufficientOverlapError(required, len(donors))
        beta = np.linalg.solve(s[np.ix_(o, o)], s[np.ix_(o, h)])
        center = mu[h] + (x[np.ix_(rows, o)] - mu[o]) @ beta
        errors = donors[:, h] - mu[h] - (donors[:, o] - mu[o]) @ beta
        if np.linalg.matrix_rank(errors - errors.mean(axis=0)) < len(h):
            raise NumericalStabilityError("Donor residual vectors have deficient rank")
        plans.append((rows, h, center, errors))
    while True:
        y = x.copy()
        for rows, h, center, errors in plans:
            y[np.ix_(rows, h)] = (
                center + errors[rng.integers(len(donors), size=len(rows))]
            )
        if not np.isfinite(y).all():
            raise NumericalStabilityError("Nonfinite completed return")
        yield y
