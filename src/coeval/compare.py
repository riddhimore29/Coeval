"""Explicit ML-normalized baselines."""

from collections.abc import Sequence
from decimal import Decimal
from time import perf_counter

import numpy as np
import pandas as pd

from ._core.em import Array
from .estimate import fit
from .exceptions import CoevalError
from .panel import Panel, _validate
from .risk import Weights, align, tails


def pairwise(x: Array) -> Array:
    """Center each pair on its own intersection and divide by overlap count."""
    p = x.shape[1]
    s = np.full((p, p), np.nan)
    for j in range(p):
        for k in range(j + 1):
            pair = x[:, [j, k]]
            pair = pair[np.isfinite(pair).all(axis=1)]
            if len(pair) >= 2:
                a, b = (pair - pair.mean(axis=0)).T
                s[j, k] = s[k, j] = a @ b / len(pair)
    return s


def compare(
    returns: Panel,
    weights: Weights,
    methods: Sequence[str] = ("drop", "pairwise", "em"),
    *,
    alpha: float = 0.975,
    seed: int | None = None,
    names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compare daily risk. Request zero explicitly. Undefined entries carry warnings."""
    assumptions = {
        "drop": "Complete days representative",
        "zero": "Missing treated as zero for comparison only",
        "pairwise": "Pair-specific observation windows",
        "em": "Stable Gaussian moments and exchangeable residuals",
    }
    if (
        not methods
        or len(set(methods)) != len(methods)
        or set(methods) - assumptions.keys()
        or not 0 < alpha < 1
    ):
        raise ValueError("Check methods and alpha")
    frame, notes = _validate(returns, names)
    w = align(tuple(frame.columns), weights)
    x = frame.to_numpy(dtype=float)
    mask = np.isfinite(x).astype(int)
    minimum = int((mask.T @ mask).min())
    rows = []
    for method in methods:
        start = perf_counter()
        warnings = notes.copy()
        valid = False
        vol = var = es = np.nan
        n = 0
        try:
            if method == "em":
                model = fit(frame)
                n = model.n_obs
                valid = True
                vol = float(np.sqrt(w @ model.covariance.to_numpy() @ w))
                risk = model.risk(weights, alpha, seed=seed)
                var, es = risk.var, risk.es
                warnings.extend(risk.warnings)
            else:
                if method == "pairwise":
                    n = minimum
                    s = pairwise(x)
                    warnings.append("No joint sample for empirical VaR or ES")
                else:
                    if method == "zero":
                        warnings.append("Explicit zero baseline can understate risk")
                        y = frame.fillna(0).to_numpy(dtype=float)
                    else:
                        y = frame.dropna().to_numpy(dtype=float)
                    n = len(y)
                    if n < 2:
                        raise CoevalError("Too few joint days")
                    centered = y - y.mean(axis=0)
                    s = centered.T @ centered / n
                    mass = float(Decimal(n) * (1 - Decimal(str(alpha))))
                    var, es = tails(-(y @ w), mass)
                    if mass < 10:
                        warnings.append("Fewer than ten effective tail days")
                if not np.isfinite(s).all():
                    raise CoevalError("Missing or insufficient pair overlap")
                eig = np.linalg.eigvalsh(s)
                if eig[0] < -1e-12 * eig[-1]:
                    raise CoevalError("Indefinite covariance; volatility undefined")
                valid = True
                v = float(w @ s @ w)
                if v < 0:
                    raise CoevalError("Negative portfolio variance")
                vol = float(np.sqrt(v))
        except CoevalError as exc:
            warnings.append(str(exc))
        rows.append(
            dict(
                method=method,
                covariance_valid=valid,
                n_obs=n,
                min_overlap=minimum,
                volatility=vol,
                var=var,
                es=es,
                warnings=tuple(warnings),
                assumptions=assumptions[method],
                seconds=perf_counter() - start,
            )
        )
    return pd.DataFrame(rows).set_index("method")
