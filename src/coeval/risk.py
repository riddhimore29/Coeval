"""One-day loss risk from empirical completed panels."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._core.complete import count, samples
from ._core.em import Array
from ._core.resample import Intervals
from .exceptions import InvalidWeightsError, NumericalStabilityError

if TYPE_CHECKING:
    from .estimate import Fit

Weights = Mapping[str, float] | pd.Series


@dataclass(frozen=True)
class Risk:
    volatility: float
    var: float
    es: float
    alpha: float
    tail_days: float
    draws: int
    var_mcse: float
    es_mcse: float
    precision_met: bool
    method: str
    warnings: tuple[str, ...]
    seed: int | None
    assumptions: tuple[str, ...]
    version: str
    donors: int
    observed_portfolio_days: int
    imputed_tail_share: float
    intervals: Intervals | None = None
    joint_gap_days: int = 0
    joint_gap_tail_share: float = 0.0

    @property
    def var_precision_met(self) -> bool:
        """Whether VaR reached the conditional simulation tolerance."""
        return _precise(self.var, self.var_mcse)

    @property
    def es_precision_met(self) -> bool:
        """Whether ES reached the conditional simulation tolerance."""
        return _precise(self.es, self.es_mcse)

    def to_frame(self) -> pd.DataFrame:
        """Return one labelled row, with daily returns expressed in decimal units."""
        return pd.DataFrame(
            [
                {
                    **asdict(self),
                    "var_precision_met": self.var_precision_met,
                    "es_precision_met": self.es_precision_met,
                }
            ]
        )

    def summary(self) -> str:
        """Describe daily losses, simulation precision and limitations."""
        return "\n".join(
            (
                f"One day | {self.method} | {self.draws} draws",
                f"Volatility {self.volatility:.4%} | VaR ({self.alpha:.2%}) {self.var:.4%} | ES {self.es:.4%}",
                f"MC standard errors: VaR {self.var_mcse:.3g}, ES {self.es_mcse:.3g}",
                f"Fully observed portfolio days {self.observed_portfolio_days} | ES tail weight on imputed days {self.imputed_tail_share:.1%}",
                f"Days missing multiple active returns {self.joint_gap_days} | ES tail weight on those days {self.joint_gap_tail_share:.1%}",
                *([self.intervals.summary()] if self.intervals else []),
                *self.warnings,
            )
        )

    def annualized_volatility(self, periods: int = 252) -> float:
        """Square-root scaling assumes uncorrelated equal-variance returns."""
        count(periods)
        return float(self.volatility * np.sqrt(periods))


def _precise(value: float, error: float) -> bool:
    return bool(error <= max(1e-8, 0.01 * abs(value)))


def align(labels: tuple[str, ...], weights: Weights) -> Array:
    if (
        not isinstance(weights, (Mapping, pd.Series))
        or len(weights) != len(labels)
        or set(weights.keys()) != set(labels)
    ):
        raise InvalidWeightsError(f"Supply exactly one weight for each asset {labels}")
    values = [weights[k] for k in labels]
    if any(not isinstance(v, Real) or isinstance(v, bool) for v in values):
        raise InvalidWeightsError("Expected real weights")
    w = np.asarray(values, dtype=float)
    if not np.isfinite(w).all():
        raise InvalidWeightsError("Weights must be finite")
    return w


def tails(loss: Array, mass: float) -> tuple[float, float]:
    """Inverse empirical CDF and integral over the upper mass observations."""
    if not np.isfinite(loss).all():
        raise NumericalStabilityError("Nonfinite portfolio loss")
    if mass == len(loss):
        return float(np.min(loss)), float(np.mean(loss))
    k = int(mass)
    index = len(loss) - 1 - k
    ordered = np.partition(loss, index)
    q = float(ordered[index])
    return q, float((ordered[index + 1 :].sum() + (mass - k) * q) / mass)


def _tail_share(
    loss: Array, mass: float, var: float, imputed: np.typing.NDArray[np.bool_]
) -> float:
    """Average ES probability weight on days with inferred active returns."""
    above = loss > var
    ties = loss == var
    boundary = mass - np.count_nonzero(above)
    share = np.count_nonzero(above & imputed) + boundary * (
        int(np.count_nonzero(ties & imputed)) / int(np.count_nonzero(ties))
    )
    return float(share / mass)


def evaluate(
    model: Fit,
    weights: Weights,
    alpha: float,
    seed: int | None,
    draws: int,
    max_draws: int,
    min_donors: int,
) -> Risk:
    count(draws)
    count(max_draws)
    if draws < 2 or draws > max_draws or not 0 < alpha < 1:
        raise ValueError("Need 0 < alpha < 1 and 2 <= draws <= max_draws")
    w = align(model.labels, weights)
    s = np.array(model._cov)
    variance = float(w @ s @ w)
    if variance < 0 or not np.isfinite(variance):
        raise NumericalStabilityError("Invalid portfolio variance")
    x = model._frame.dropna(how="all").to_numpy(dtype=float)
    tail_probability = 1 - Decimal(str(alpha))
    mass = float(Decimal(len(x)) * tail_probability)
    donors = int(np.isfinite(x).all(axis=1).sum())
    notes = list(model.warnings)
    if mass < 10:
        notes.append("Fewer than ten effective tail days")
    if donors < len(x) and donors * tail_probability < 10:
        notes.append("Fewer than ten expected tail days among complete donors")
    missing_count = np.isnan(x[:, w != 0]).sum(axis=1)
    imputed = missing_count > 0
    joint = missing_count >= 2
    joint_days = int(joint.sum())
    joint_weight = 0.0
    observed_days = len(x) - int(imputed.sum())
    tail_weight = 0.0
    stream = samples(x, np.asarray(model._mu), s, seed, min_donors)
    estimates: list[tuple[float, float]] = []
    target = 1 if donors == len(x) else draws
    while True:
        while len(estimates) < target:
            loss = -(next(stream) @ w)
            pair = tails(loss, mass)
            estimates.append(pair)
            if observed_days < len(x):
                tail_weight += _tail_share(loss, mass, pair[0], imputed)
                if joint_days:
                    joint_weight += _tail_share(loss, mass, pair[0], joint)
        point = np.mean(estimates, axis=0)
        se = (
            np.std(estimates, axis=0, ddof=1) / np.sqrt(target)
            if target > 1
            else np.zeros(2)
        )
        met = _precise(point[0], se[0]) and _precise(point[1], se[1])
        if met or target == max_draws:
            break
        target = min(max_draws, target * 2)
    if not met:
        missed = ", ".join(
            name
            for name, index in (("VaR", 0), ("ES", 1))
            if not _precise(point[index], se[index])
        )
        notes.append(f"{missed} Monte Carlo precision target missed at draw cap")
    return Risk(
        float(np.sqrt(variance)),
        float(point[0]),
        float(point[1]),
        alpha,
        mass,
        target,
        float(se[0]),
        float(se[1]),
        met,
        model.method + " + empirical losses",
        tuple(notes),
        seed,
        model.assumptions + ("Exchangeable residual days", "Fixed parameters"),
        model.version,
        donors,
        observed_days,
        tail_weight / target,
        joint_gap_days=joint_days,
        joint_gap_tail_share=joint_weight / target,
    )
