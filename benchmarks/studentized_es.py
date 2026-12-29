"""Paired complete-data ES study for independent daily losses only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, t


@lru_cache
def truth(case):
    z = norm.ppf(0.975)
    if case == "normal":
        return norm.pdf(z) / 0.025
    if case == "lognormal":
        return np.exp(0.5) * (norm.sf(z - 1) / 0.025 - 1)
    df = {"t3": 3, "t5": 5}[case]
    q = t.ppf(0.975, df)
    return np.sqrt((df - 2) / df) * t.pdf(q, df) * (df + q * q) / ((df - 1) * 0.025)


def estimate(x):
    """ES and iid standard error from positive excesses over empirical VaR."""
    n = x.shape[-1]
    if n < 2 or not np.isfinite(x).all():
        raise ValueError("Need finite losses")
    k = n // 40
    tail = np.partition(x, n - 1 - k, axis=-1)[..., -k - 1 :]
    q = tail[..., 0]
    excess = tail[..., 1:] - q[..., None]
    total = excess.sum(axis=-1)
    centered = (excess**2).sum(axis=-1) - total**2 / n
    return q + total / (n * 0.025), np.sqrt(centered / (n * (n - 1))) / 0.025


def intervals(x, idx):
    point, se = estimate(x)
    values, errors = estimate(x[idx])
    valid = errors > 0
    missing = int((~valid).sum())
    low, high = np.quantile(values, [0.05, 0.95])
    out = {"percentile": (low, high)}
    if se > 0 and valid.mean() >= 0.9:
        z = (values[valid] - point) / errors[valid]
        a, b = np.quantile(z, [0.05, 0.95])
        out["studentized"] = (point - b * se, point - a * se)
    return out, missing


def trial(job):
    seed, n, reps = job
    rng = np.random.default_rng([seed, n])
    idx = rng.integers(n, size=(reps, n))
    cases = {
        "normal": rng.normal(size=n),
        "t3": rng.standard_t(3, n) / np.sqrt(3),
        "t5": rng.standard_t(5, n) * np.sqrt(0.6),
        "lognormal": rng.lognormal(size=n) - np.exp(0.5),
    }
    rows = []
    for case, x in cases.items():
        bounds, missing = intervals(x, idx)
        for method in ("percentile", "studentized"):
            lo, hi = bounds.get(method, (np.nan, np.nan))
            rows.append(
                (
                    case,
                    n,
                    seed,
                    method,
                    lo,
                    hi,
                    truth(case),
                    missing if method == "studentized" else 0,
                )
            )
    return rows


def study(runs, reps, workers):
    jobs = [(seed, n, reps) for seed in range(91000, 91000 + runs) for n in (500, 2000)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for group in pool.map(trial, jobs, chunksize=4) for row in group]
    data = pd.DataFrame(
        rows, columns=["case", "n", "seed", "method", "lo", "hi", "target", "invalid"]
    )
    report = []
    for (case, n), group in data.groupby(["case", "n"]):
        valid = group.dropna().copy()
        valid["hit"] = valid.target.between(valid.lo, valid.hi).astype(int)
        pairs = valid.pivot(index="seed", columns="method", values="hit")
        for method in ("percentile", "studentized"):
            g = valid[valid.method == method]
            row = dict(
                case=case,
                n=n,
                method=method,
                runs=runs,
                reps=reps,
                effective=len(g),
                invalid_draws=group.loc[group.method == method, "invalid"].sum(),
            )
            if len(g):
                ci = binomtest(int(g.hit.sum()), len(g)).proportion_ci()
                change = (pairs[method] - pairs.percentile).dropna()
                row.update(
                    coverage=g.hit.mean(),
                    lower95=ci.low,
                    upper95=ci.high,
                    too_low=(g.hi < g.target).mean(),
                    too_high=(g.lo > g.target).mean(),
                    mean_width=(g.hi - g.lo).mean(),
                    paired_gain=change.mean(),
                    paired_se=change.sem(),
                )
            report.append(row)
    return pd.DataFrame(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=1000)
    p.add_argument("--reps", type=int, default=199)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    study(args.runs, args.reps, args.workers).to_csv(
        args.out, index=False, float_format="%.7f"
    )
