"""Paired two-holding stress tests using the public fit and completion APIs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t

import coeval
from benchmarks.tail_controls import es, target

MASKS = ("shared", "staggered", "irregular")
WEIGHTS = {"long": np.array([0.5, 0.5]), "spread": np.array([0.5, -0.5])}


def panel(seed, law, rho, mask):
    """Return full truth, masked data and young-asset population covariance."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(600, 3))
    beta = np.array([0.6, 0.8])
    residual = np.array([[1, 0], [rho, np.sqrt(1 - rho**2)]])
    young = z[:, [0]] * beta + z[:, 1:] @ residual.T
    values = 0.01 * np.column_stack((z[:, 0], young))
    if law == "t5":
        values *= np.sqrt(3 / rng.chisquare(5, (600, 1)))
    elif law != "normal":
        raise ValueError(law)
    full = pd.DataFrame(values, columns=["Market", "A", "B"])
    gaps = np.zeros((600, 3), dtype=bool)
    if mask == "shared":
        gaps[:300, 1:] = True
    elif mask == "staggered":
        gaps[:200, 1] = True
        gaps[:400, 2] = True
    elif mask == "irregular":
        # Each holding misses 300 days. Both missing on 200, both seen on 200.
        gaps[:300, 1] = True
        gaps[:200, 2] = True
        gaps[300:400, 2] = True
        gaps = np.random.default_rng([seed, 17]).permutation(gaps)
    else:
        raise ValueError(mask)
    return (
        full,
        full.mask(gaps),
        0.0001 * (np.outer(beta, beta) + residual @ residual.T),
    )


def unpair(paths, both):
    """Rotate B across independent draws only on doubly missing dates."""
    if len(paths) < 2:
        raise ValueError("Need at least two draws")
    control = paths.copy()
    control[:, both, 1] = np.roll(paths[:, both, 1], 1, axis=0)
    return control


def diagnostics(residual, cut):
    a, b = residual.reshape(-1, 2).T
    return np.corrcoef(a, b)[0, 1], np.mean((a < cut) & (b < cut))


def trial(job):
    seed, law, rho, mask, draws = job
    full, x, cov = panel(seed, law, rho, mask)
    method = "em" if mask == "irregular" else "monotone"
    fit = coeval.fit(x, method)
    complete = fit.complete(draws=draws, seed=seed + 500000)
    paths = np.stack([p.to_numpy()[:, 1:] for p in complete.panels])
    both = x[["A", "B"]].isna().all(axis=1).to_numpy()
    donors = x.notna().all(axis=1).to_numpy()
    s = fit.covariance.to_numpy()
    mu = fit.mean.to_numpy()
    center = mu[1:] + (x.Market.to_numpy()[:, None] - mu[0]) * s[0, 1:] / s[0, 0]
    y = full.to_numpy()[:, 1:]
    cut = 0.01 * (norm.ppf(0.05) if law == "normal" else t.ppf(0.05, 5) * np.sqrt(0.6))
    dc, dt = diagnostics((y - center)[donors], cut)
    hc, ht = diagnostics((y - center)[both], cut)
    row = dict(
        seed=seed,
        law=law,
        rho=rho,
        mask=mask,
        draws=draws,
        donors=complete.donors,
        both=both.sum(),
        donor_corr=dc,
        donor_tail=dt,
        hidden_corr=hc,
        hidden_tail=ht,
    )
    for name, w in WEIGHTS.items():
        row[name + "_truth"] = np.sqrt(w @ cov @ w) * target(law)
        row[name + "_full"] = es(-(y @ w))
    for key, sample in (("joint", paths), ("split", unpair(paths, both))):
        row[key + "_corr"], row[key + "_tail"] = diagnostics(
            sample[:, both, :] - center[both], cut
        )
        for name, w in WEIGHTS.items():
            estimates = es(-(sample @ w))
            row[key + "_" + name] = estimates.mean()
            row[key + "_" + name + "_miss"] = int(
                estimates.std(ddof=1) / np.sqrt(draws)
                > max(1e-8, 0.01 * abs(estimates.mean()))
            )
    return row


def summarize(df):
    rows = []
    for (law, rho, mask), g in df.groupby(["law", "rho", "mask"]):
        for portfolio in WEIGHTS:
            row = dict(law=law, rho=rho, mask=mask, portfolio=portfolio, runs=len(g))
            errors = {}
            for method in ("joint", "split"):
                point = g[method + "_" + portfolio]
                errors[method] = (point / g[portfolio + "_full"] - 1).abs()
                row[method + "_mae"] = errors[method].mean()
                row[method + "_bias"] = (point / g[portfolio + "_truth"] - 1).mean()
            diff = errors["split"] - errors["joint"]
            row.update(gain=diff.mean(), paired_se=diff.sem())
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--draws", type=int, default=40)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.runs, args.draws) < 2:
        parser.error("Need at least two runs and draws")
    jobs = [
        (seed, law, rho, mask, args.draws)
        for seed in range(125000, 125000 + args.runs)
        for law in ("normal", "t5")
        for rho in (-0.7, 0, 0.7)
        for mask in MASKS
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        data = pd.DataFrame(pool.map(trial, jobs, chunksize=5))
    data.to_csv(args.out, index=False, mode="x")
    print(summarize(data).to_string(index=False))
