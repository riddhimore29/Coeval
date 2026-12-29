"""Public covariance estimators."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._core.complete import Completion, count, samples
from ._core.em import check, em
from ._core.monotone import monotone
from ._core.resample import bootstrap
from .exceptions import (
    InsufficientOverlapError,
    InvalidPanelError,
    NoOverlapError,
    NumericalStabilityError,
)
from .panel import Panel, _validate, audit
from .risk import Risk, Weights, evaluate


@dataclass(frozen=True)
class Fit:
    labels: tuple[str, ...]
    _mu: tuple[float, ...]
    _cov: tuple[tuple[float, ...], ...]
    method: str
    condition_number: float
    log_likelihood: tuple[float, ...]
    relative_changes: tuple[float, ...]
    warnings: tuple[str, ...]
    n_obs: int
    _frame: pd.DataFrame = field(repr=False, compare=False)

    _tol: float
    _max_iter: int

    def risk(
        self,
        weights: Weights,
        alpha: float = 0.975,
        *,
        seed: int | None = None,
        draws: int = 20,
        max_draws: int = 1000,
        min_donors: int = 20,
        interval: float | None = None,
        block: str | float = "auto",
        replicates: int = 500,
    ) -> Risk:
        """Daily volatility and positive-loss VaR and ES. Weights are never normalized."""
        point = evaluate(self, weights, alpha, seed, draws, max_draws, min_donors)
        if interval is None:
            return point
        return bootstrap(
            self,
            [(point, weights)],
            interval,
            block,
            replicates,
            draws,
            max_draws,
            min_donors,
        )[0]

    def risk_batch(
        self,
        weights: pd.DataFrame,
        alpha: float = 0.975,
        *,
        seed: int | None = None,
        draws: int = 20,
        max_draws: int = 1000,
        min_donors: int = 20,
        interval: float | None = None,
        block: str | float = "auto",
        replicates: int = 500,
    ) -> pd.DataFrame:
        """Evaluate one portfolio per row, optionally sharing stationary refits.

        Use a seed for reproducible completions. Each intervals cell holds
        marginal bounds and diagnostics for its portfolio. These experimental
        intervals do not provide simultaneous coverage across portfolios.
        """
        if weights.empty or not weights.index.is_unique:
            raise ValueError("Supply unique portfolio rows")
        portfolios: list[tuple[Risk, Weights]] = [
            (evaluate(self, w, alpha, seed, draws, max_draws, min_donors), w)
            for _, w in weights.iterrows()
        ]
        results = (
            [point for point, _ in portfolios]
            if interval is None
            else bootstrap(
                self,
                portfolios,
                interval,
                block,
                replicates,
                draws,
                max_draws,
                min_donors,
            )
        )
        return pd.concat([r.to_frame() for r in results], ignore_index=True).set_axis(
            weights.index
        )

    def complete(
        self, draws: int = 20, seed: int | None = None, *, min_donors: int = 20
    ) -> Completion:
        """Draw hypothetical panels using complete donor days, including for blank dates."""
        count(draws)
        x = self._frame.to_numpy(dtype=float)
        stream = samples(
            x, np.asarray(self._mu), np.asarray(self._cov), seed, min_donors
        )
        panels = tuple(
            pd.DataFrame(
                next(stream),
                index=self._frame.index.copy(deep=True),
                columns=list(self.labels),
            )
            for _ in range(draws)
        )
        donors = int(np.isfinite(x).all(axis=1).sum())
        notes = self.warnings
        if donors < len(x) and donors < 60:
            notes += ("Fewer than 60 complete donors",)
        return Completion(panels, seed, donors, notes)

    converged: bool = True
    assumptions: tuple[str, ...] = ("Stable Gaussian moments", "Ignorable missingness")
    seed: None = None
    version: str = "0.1.0.dev0"

    @property
    def covariance(self) -> pd.DataFrame:
        return pd.DataFrame(
            self._cov, index=list(self.labels), columns=list(self.labels)
        )

    @property
    def mean(self) -> "pd.Series[float]":
        return pd.Series(self._mu, index=list(self.labels))

    @property
    def iterations(self) -> int:
        return len(self.relative_changes)


def fit(
    returns: Panel,
    method: str = "em",
    *,
    names: Sequence[str] | None = None,
    tol: float = 1e-6,
    max_iter: int = 1000,
    min_overlap: int = 60,
) -> Fit:
    """Estimate Gaussian ML moments from returns under ignorable missingness.

    Use em for arbitrary gaps or monotone for staggered starts. Supply names
    for arrays. tol bounds relative change and max_iter limits EM steps.
    min_overlap controls warnings. Empty days contribute no information.
    Raises CoevalError subclasses on unsupported data or failed convergence.
    """
    if (
        method not in ("em", "monotone")
        or not 0 < tol < 1
        or not isinstance(max_iter, int)
        or max_iter < 1
    ):
        raise ValueError("Check method, tol and max_iter")
    frame, notes = _validate(returns, names)
    a = audit(frame, min_overlap=min_overlap)
    if a.no_overlap:
        raise NoOverlapError(a.no_overlap)
    if a.errors:
        raise InvalidPanelError("; ".join(a.errors))
    x = frame.dropna(how="all").to_numpy(dtype=float)
    n, p = x.shape
    if n <= p:
        raise InsufficientOverlapError(p + 1, n)
    if p > 1:
        shared = int(a.overlap.to_numpy()[np.triu_indices(p, 1)].min())
        if shared < 3:
            raise InsufficientOverlapError(3, shared)
    # Each observed subset needs enough joint rows for conditional regressions.
    present = np.isfinite(x)
    for pattern in a.patterns:
        observed = np.asarray(pattern, dtype=bool)
        if not observed.any() or observed.all():
            continue
        common = present[:, observed].all(axis=1)
        required = int(observed.sum()) + 2
        available = present[common][:, ~observed].sum(axis=0)
        lacking = available[available < required]
        if lacking.size:
            raise InsufficientOverlapError(required, int(lacking[0]))
    history: tuple[float, ...] = ()
    changes: tuple[float, ...] = ()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if method == "em":
                mu, s, history, changes = em(x, tol, max_iter)
            else:
                mu, s = monotone(x)
            cond = check(s)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise NumericalStabilityError(
            "Singular covariance or numerical overflow"
        ) from exc
    notes.extend(a.warnings)
    if cond > 1e10:
        notes.append(f"Ill-conditioned covariance: {cond:g}")
    return Fit(
        tuple(frame.columns),
        tuple(mu.tolist()),
        tuple(tuple(row) for row in s.tolist()),
        method,
        cond,
        history,
        changes,
        tuple(notes),
        n,
        frame.copy(deep=True),
        tol,
        max_iter,
    )
