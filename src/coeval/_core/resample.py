"""Experimental stationary percentile intervals."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ..exceptions import CoevalError
from .complete import count

if TYPE_CHECKING:
    from ..estimate import Fit
    from ..risk import Risk, Weights


@dataclass(frozen=True)
class Intervals:
    level: float
    block: float
    requested: int
    effective: int
    failures: tuple[tuple[str, int], ...]
    precision_misses: int
    volatility: tuple[float, float] | None
    var: tuple[float, float] | None
    es: tuple[float, float] | None
    method: str = "Experimental stationary percentile bootstrap"

    var_precision_misses: int = 0
    es_precision_misses: int = 0

    def summary(self) -> str:
        """Show percentile bounds and conditional precision for successful refits."""
        lines = [
            f"{self.method} | nominal {self.level:.1%} | {self.effective}/{self.requested} successful refits | mean block {self.block:g} days"
        ]
        for name, pair in (
            ("Volatility", self.volatility),
            ("VaR", self.var),
            ("ES", self.es),
        ):
            text = "withheld" if pair is None else f"{pair[0]:.4%} to {pair[1]:.4%}"
            lines.append(f"{name} interval {text}")
        lines.append(
            f"Refits missing MC precision target: {self.precision_misses} overall, {self.var_precision_misses} VaR, {self.es_precision_misses} ES"
        )
        return "\n".join(lines)


def indices(n: int, length: float, rng: np.random.Generator) -> NDArray[np.int64]:
    positions = np.arange(n)
    starts = rng.random(n) < 1 / length
    starts[0] = True
    last = np.maximum.accumulate(np.where(starts, positions, 0))
    anchors = rng.integers(n, size=n, dtype=np.int64)
    return np.asarray((anchors[last] + positions - last) % n, dtype=np.int64)


def bootstrap(
    model: Fit,
    result: Risk,
    w: Weights,
    level: float,
    block: str | float,
    reps: int,
    draws: int,
    cap: int,
    minimum: int,
) -> Risk:
    from ..estimate import fit

    count(reps)
    n = len(model._frame)
    length = float(round(n ** (1 / 3))) if block == "auto" else float(block)
    if not 0 < level < 1 or reps < 2 or not 1 <= length <= n:
        raise ValueError("Check interval, replicates and block length")
    notes = list(result.warnings)
    notes.append("Experimental intervals; ES coverage uncalibrated")
    if length == 1:
        notes.append("Independent rows ignore serial dependence")
    if length > n / 5:
        notes.append("Long blocks relative to history")
    if model._frame.isna().any().any():
        notes.append(
            "Resampling masks assumes stationarity; fixed inception dates violate this assumption"
        )
    rng = np.random.default_rng(np.random.SeedSequence(result.seed).spawn(1)[0])
    values = []
    failed: Counter[str] = Counter()
    misses = var_misses = es_misses = 0
    for _ in range(reps):
        sample = model._frame.iloc[indices(n, length, rng)]
        if model.method == "monotone":
            sample = sample.iloc[
                np.argsort(sample.notna().sum(axis=1).to_numpy(), kind="stable")
            ]
        child = int(rng.integers(2**62))
        try:
            fitted = fit(
                sample.reset_index(drop=True),
                model.method,
                tol=model._tol,
                max_iter=model._max_iter,
            )
            r = fitted.risk(
                w,
                result.alpha,
                seed=child,
                draws=draws,
                max_draws=cap,
                min_donors=minimum,
            )
        except CoevalError as err:
            failed[type(err).__name__] += 1
            continue
        values.append((r.volatility, r.var, r.es))
        misses += int(not r.precision_met)
        var_misses += int(not r.var_precision_met)
        es_misses += int(not r.es_precision_met)
    effective = len(values)
    if failed:
        notes.append(f"{reps - effective} failed replicates: {dict(failed)}")
    if misses:
        notes.append(f"{misses} replicates missed Monte Carlo target")
    if effective * (1 - level) / 2 < 10:
        notes.append("Fewer than ten replicates per interval tail")
    bounds: list[tuple[float, float] | None] = [None] * 3
    if effective >= max(2, 0.9 * reps):
        q = (1 - level) / 2
        bounds = [
            (float(lo), float(hi))
            for lo, hi in np.quantile(values, [q, 1 - q], axis=0).T
        ]
    else:
        notes.append("Intervals withheld due to failed replicates")
    interval = Intervals(
        level,
        length,
        reps,
        effective,
        tuple(sorted(failed.items())),
        misses,
        bounds[0],
        bounds[1],
        bounds[2],
        var_precision_misses=var_misses,
        es_precision_misses=es_misses,
    )
    return replace(result, intervals=interval, warnings=tuple(notes))
