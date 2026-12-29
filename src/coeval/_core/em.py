"""Observed Gaussian likelihood and EM sufficient statistics."""

import numpy as np
from numpy.typing import NDArray

from ..exceptions import ConvergenceError, NumericalStabilityError

Array = NDArray[np.float64]
Groups = list[tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]]


def groups(x: Array) -> Groups:
    masks, ids = np.unique(np.isfinite(x), axis=0, return_inverse=True)
    return [
        (np.flatnonzero(ids == i), np.flatnonzero(mask), np.flatnonzero(~mask))
        for i, mask in enumerate(masks)
    ]


def expectation(
    x: Array, parts: Groups, mu: Array, s: Array
) -> tuple[Array, Array, float]:
    filled = x.copy()
    uncertainty = np.zeros_like(s)
    ll = 0.0
    for rows, o, h in parts:
        factor = np.linalg.cholesky(s[np.ix_(o, o)])
        centered = x[np.ix_(rows, o)] - mu[o]
        # One triangular system for both standardized data and cross-covariance.
        rhs = np.column_stack((centered.T, s[np.ix_(o, h)]))
        solved = np.linalg.solve(factor, rhs)
        z, b = solved[:, : len(rows)], solved[:, len(rows) :]
        ll -= 0.5 * (
            np.sum(z * z)
            + len(rows)
            * (len(o) * np.log(2 * np.pi) + 2 * np.log(np.diag(factor)).sum())
        )
        if h.size:
            filled[np.ix_(rows, h)] = mu[h] + z.T @ b
            uncertainty[np.ix_(h, h)] += len(rows) * (s[np.ix_(h, h)] - b.T @ b)
    return filled, uncertainty, float(ll)


def check(s: Array) -> float:
    np.linalg.cholesky(s)
    cond = float(np.linalg.cond(s))
    if not np.isfinite(cond) or cond >= 1 / np.finfo(float).eps:
        raise NumericalStabilityError(
            f"Numerically singular covariance (condition {cond})"
        )
    return cond


def em(
    x: Array, tol: float, max_iter: int
) -> tuple[Array, Array, tuple[float, ...], tuple[float, ...]]:
    parts = groups(x)
    mu = np.nanmean(x, axis=0)
    s = np.diag(np.nanvar(x, axis=0))
    y, c, ll = expectation(x, parts, mu, s)
    history = [ll]
    changes = []
    for _ in range(max_iter):
        mean = y.mean(axis=0)
        residual = y - mean
        cov = (residual.T @ residual + c) / len(x)
        check(cov)
        change = max(
            float(np.linalg.norm(cov - s) / np.linalg.norm(s)),
            float(
                np.linalg.norm(mean - mu)
                / max(np.linalg.norm(mu), np.sqrt(np.trace(s)))
            ),
        )
        mu, s = mean, cov
        y, c, ll = expectation(x, parts, mu, s)
        if not np.isfinite(ll) or ll < history[-1] - 1e-10 * max(1, abs(history[-1])):
            raise NumericalStabilityError(
                "Observed log likelihood decreased or became nonfinite"
            )
        history.append(ll)
        changes.append(change)
        # A small step may still leave several steps of error under slow convergence.
        if change < 0.01 * tol or not np.isnan(x).any():
            return mu, s, tuple(history), tuple(changes)
    raise ConvergenceError(
        f"EM failed after {max_iter} steps, relative change {change:g}"
    )
