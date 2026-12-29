"""Independent conditional regression factorization."""

import numpy as np
from numpy.typing import NDArray

from ..exceptions import (
    InsufficientOverlapError,
    NonMonotonePatternError,
    NumericalStabilityError,
)

Array = NDArray[np.float64]


def monotone(x: Array) -> tuple[Array, Array]:
    missing = np.isnan(x).sum(axis=0)
    order = np.argsort(missing, kind="stable")
    y = x[:, order]
    p = len(order)
    mu = np.zeros(p)
    s = np.zeros((p, p))
    for j, col in enumerate(order):
        block = y[missing[col] :, : j + 1]
        if np.isnan(block).any():
            raise NonMonotonePatternError("Only leading gaps supported")
        n = len(block)
        if n <= j + 1:
            raise InsufficientOverlapError(j + 2, n)
        design = np.column_stack((np.ones(n), block[:, :j]))
        coeff, _, rank, _ = np.linalg.lstsq(design, block[:, j], rcond=None)
        if rank < j + 1:
            raise NumericalStabilityError("Rank deficient regression")
        residual = block[:, j] - design @ coeff
        beta = coeff[1:]
        mu[j] = coeff[0] + mu[:j] @ beta
        s[j, :j] = s[:j, j] = s[:j, :j] @ beta
        s[j, j] = s[j, :j] @ beta + residual @ residual / n
    restore = np.argsort(order)
    return mu[restore], s[np.ix_(restore, restore)]
