"""Validation and support diagnostics."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import Any

import numpy as np
import pandas as pd

from .exceptions import DuplicateDateError, InvalidPanelError

Panel = pd.DataFrame | np.ndarray[Any, Any]


@dataclass(frozen=True)
class Audit:
    n_obs: int
    n_assets: int
    observed: int
    missing: int
    missing_pct: float
    assets: pd.DataFrame
    overlap: pd.DataFrame
    patterns: dict[tuple[bool, ...], int]
    empty_rows: tuple[Any, ...]
    no_overlap: tuple[tuple[str, str], ...]
    short_pairs: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    method: str = "presence counts"
    version: str = "0.1.0.dev0"


def _irregular(index: pd.DatetimeIndex) -> bool:
    with warnings.catch_warnings():
        # Both proposed return types indicate a recognized frequency.
        warnings.filterwarnings(
            "ignore",
            message="A future version of pandas will return a BaseOffset object.*",
        )
        return pd.infer_freq(index) is None


def _validate(
    returns: Panel, names: Sequence[str] | None
) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    if isinstance(returns, np.ndarray):
        if (
            returns.ndim != 2
            or names is None
            or isinstance(names, str)
            or len(names) != returns.shape[1]
        ):
            raise InvalidPanelError("Supply a 2D array and one name per column")
        x = pd.DataFrame(returns, columns=list(names))
    elif isinstance(returns, pd.DataFrame) and names is None:
        x = returns.copy()
    else:
        raise InvalidPanelError("Use a DataFrame or named array")
    if (
        x.empty
        or not x.columns.is_unique
        or any(not isinstance(c, str) or not c.strip() for c in x.columns)
    ):
        raise InvalidPanelError("Need rows and unique nonempty asset names")
    if isinstance(x.index, pd.MultiIndex) or x.index.hasnans:
        raise InvalidPanelError("Invalid observation index")
    if not x.index.is_unique:
        raise DuplicateDateError(
            f"Duplicate dates: {x.index[x.index.duplicated()].tolist()}"
        )
    if not x.index.is_monotonic_increasing:
        x = x.sort_index()
        notes.append("Sorted observations by index")
    if isinstance(x.index, pd.DatetimeIndex) and len(x) >= 3 and _irregular(x.index):
        notes.append("Irregular dates; check trading calendars")
    for c in x:
        s = x[c]
        if s.dtype.kind not in "iuf":
            for date, v in s.items():
                if pd.api.types.is_scalar(v) and pd.isna(v):
                    continue
                if isinstance(v, (bool, np.bool_)) or not isinstance(
                    v, (int, float, np.integer, np.floating)
                ):
                    raise InvalidPanelError(f"Non-numeric return at {date}, {c}")
            x[c] = s.where(s.notna(), np.nan).astype(float)
    values = x.to_numpy(dtype=float, na_value=np.nan)
    bad = np.argwhere(np.isinf(values))
    if len(bad):
        i, j = map(int, bad[0])
        raise InvalidPanelError(f"Infinite return at {x.index[i]}, {x.columns[j]}")
    return pd.DataFrame(values, index=x.index, columns=x.columns), notes


def audit(
    returns: Panel,
    *,
    names: Sequence[str] | None = None,
    min_overlap: int = 60,
    zero_run: int = 5,
) -> Audit:
    """Inspect periodic returns, sorting a copy by index.

    Supply names for arrays. min_overlap and zero_run count observations.
    Patterns use True for observed assets in input column order.
    Raises InvalidPanelError for malformed input. Inspect errors for unsupported fits.
    """
    x, notes = _validate(returns, names)
    if min_overlap < 1 or zero_run < 1:
        raise InvalidPanelError("Thresholds must be positive")
    mask = x.notna()
    m = mask.astype("int64")
    overlap = m.T @ m
    n, p = x.shape
    errors = []
    stats = []
    for c in x:
        pos = np.flatnonzero(mask[c].to_numpy())
        k = len(pos)
        first, last = (int(pos[0]), int(pos[-1])) if k else (n, n - 1)
        interior = last - first + 1 - k
        trailing = n - last - 1
        run = max((sum(1 for _ in g) for z, g in groupby(x[c].eq(0)) if z), default=0)
        if not k:
            errors.append(f"{c}: entirely missing")
        elif x[c].nunique() == 1:
            errors.append(f"{c}: constant observed returns")
        if k < min_overlap:
            notes.append(f"{c}: only {k} observations")
        if k and first:
            notes.append(f"{c}: late start")
        if interior:
            notes.append(f"{c}: interior gaps; check trading calendars")
        if trailing:
            notes.append(
                f"{c}: trailing gaps; possible delisting or nonrandom missingness"
            )
        if run >= zero_run:
            notes.append(f"{c}: {run} consecutive zeros, possible stale prices")
        stats.append(
            [
                k,
                n - k,
                100 * (n - k) / n,
                x[c].first_valid_index(),
                x[c].last_valid_index(),
                first,
                interior,
                trailing,
                run,
            ]
        )
    assets = pd.DataFrame(
        stats,
        index=x.columns,
        columns="observed missing missing_pct first last leading interior trailing longest_zero_run".split(),
    )
    empty = tuple(x.index[~mask.any(axis=1)])
    if empty:
        notes.append(f"{len(empty)} entirely missing rows")
    absent = []
    short = []
    shared = overlap.to_numpy()
    labels = x.columns.tolist()
    for i, j in np.argwhere(np.triu(shared < min_overlap, k=1)):
        a, b = labels[i], labels[j]
        count = int(shared[i, j])
        if count == 0:
            absent.append((a, b))
            errors.append(f"{a}, {b}: no overlap")
        elif count < min_overlap:
            short.append((a, b))
            notes.append(f"{a}, {b}: only {count} shared observations")
    patterns, counts = np.unique(mask.to_numpy(), axis=0, return_counts=True)
    freq = {
        tuple(map(bool, row)): int(k) for row, k in zip(patterns, counts, strict=True)
    }
    total = int(m.to_numpy().sum())
    return Audit(
        n,
        p,
        total,
        n * p - total,
        100 * (n * p - total) / (n * p),
        assets,
        overlap,
        freq,
        empty,
        tuple(absent),
        tuple(short),
        tuple(notes),
        tuple(errors),
    )
