"""Experimental stationary percentile intervals."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from decimal import Decimal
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
    complete_row_range: tuple[int, int] | None = None
    distinct_donor_range: tuple[int, int] | None = None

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
        if self.complete_row_range and self.distinct_donor_range:
            lo, hi = self.complete_row_range
            a, b = self.distinct_donor_range
            lines.append(
                f"All resamples: {lo}–{hi} complete rows, {a}–{b} distinct donor dates"
            )
        return "\n".join(lines)


def indices(n: int, length: float, rng: np.random.Generator) -> NDArray[np.int64]:
    positions = np.arange(n)
    starts = rng.random(n) < 1 / length
    starts[0] = True
    last = np.maximum.accumulate(np.where(starts, positions, 0))
    anchors = rng.integers(n, size=n, dtype=np.int64)
    return np.asarray((anchors[last] + positions - last) % n, dtype=np.int64)


@dataclass
class _Replicates:
    values: list[tuple[float, float, float]] = field(default_factory=list)
    failures: Counter[str] = field(default_factory=Counter)
    misses: int = 0
    var_misses: int = 0
    es_misses: int = 0

    def add(self, r: Risk) -> None:
        self.values.append((r.volatility, r.var, r.es))
        self.misses += int(not r.precision_met)
        self.var_misses += int(not r.var_precision_met)
        self.es_misses += int(not r.es_precision_met)


def bootstrap(
    model: Fit,
    portfolios: list[tuple[Risk, Weights]],
    level: float,
    block: str | float,
    reps: int,
    draws: int,
    cap: int,
    minimum: int,
) -> list[Risk]:
    """Share refits across portfolios while tracking each completion separately."""
    from ..estimate import fit

    count(reps)
    n = len(model._frame)
    length = float(round(n ** (1 / 3))) if block == "auto" else float(block)
    if not 0 < level < 1 or reps < 2 or not 1 <= length <= n:
        raise ValueError("Check interval, replicates and block length")
    notes: list[str] = []
    notes.append("Experimental intervals; ES coverage uncalibrated")
    if length == 1:
        notes.append("Independent rows ignore serial dependence")
    if length > n / 5:
        notes.append("Long blocks relative to history")
    if model._frame.isna().any().any():
        notes.append(
            "Resampling masks assumes stationarity; fixed inception dates violate this assumption"
        )
    rng = np.random.default_rng(
        np.random.SeedSequence(portfolios[0][0].seed).spawn(1)[0]
    )
    records = [_Replicates() for _ in portfolios]
    complete = model._frame.notna().all(axis=1).to_numpy(dtype=bool)
    row_counts = []
    unique_counts = []
    for _ in range(reps):
        positions = indices(n, length, rng)
        donor_positions = positions[complete[positions]]
        row_counts.append(len(donor_positions))
        unique_counts.append(len(np.unique(donor_positions)))
        sample = model._frame.iloc[positions]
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
        except CoevalError as err:
            for record in records:
                record.failures[type(err).__name__] += 1
            continue
        for (result, w), record in zip(portfolios, records, strict=True):
            try:
                record.add(
                    fitted.risk(
                        w,
                        result.alpha,
                        seed=child,
                        draws=draws,
                        max_draws=cap,
                        min_donors=minimum,
                    )
                )
            except CoevalError as err:
                record.failures[type(err).__name__] += 1
    row_range = min(row_counts), max(row_counts)
    unique_range = min(unique_counts), max(unique_counts)
    return [
        _finish(result, record, notes, level, length, reps, row_range, unique_range)
        for (result, _), record in zip(portfolios, records, strict=True)
    ]


def _finish(
    result: Risk,
    record: _Replicates,
    common: list[str],
    level: float,
    length: float,
    reps: int,
    row_range: tuple[int, int],
    unique_range: tuple[int, int],
) -> Risk:
    notes = [*result.warnings, *common]
    values = record.values
    failed = record.failures
    misses = record.misses
    var_misses = record.var_misses
    es_misses = record.es_misses
    effective = len(values)
    if failed:
        notes.append(f"{reps - effective} failed replicates: {dict(failed)}")
    if misses:
        notes.append(f"{misses} replicates missed Monte Carlo target")
    if effective * (1 - Decimal(str(level))) / 2 < 10:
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
        complete_row_range=row_range,
        distinct_donor_range=unique_range,
    )
    return replace(result, intervals=interval, warnings=tuple(notes))
