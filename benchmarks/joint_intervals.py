"""Paired three-asset stationary refit experiment. Research kernel only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, t

from benchmarks.joint_gaps import MASKS, WEIGHTS, panel
from benchmarks.tail_controls import target
from coeval._core.monotone import monotone
from coeval._core.resample import indices

METRICS = ("volatility", "var", "es")
W = np.stack(list(WEIGHTS.values()))


def batched_em(x):
    """EM on replicate-specific pattern sufficient statistics for this design."""
    batches, n, p = x.shape
    if p != 3 or not np.isfinite(x[:, :, 0]).all():
        raise ValueError("Require complete market")
    observed = np.isfinite(x)
    if (observed.all(axis=2).sum(axis=1) < 20).any():
        raise ValueError("Too few donors")
    mu = np.nanmean(x, axis=1)
    cov = np.eye(p) * np.nanvar(x, axis=1)[:, None, :]
    patterns = []
    for mask in np.unique(observed.reshape(-1, p), axis=0):
        o = np.flatnonzero(mask)
        rows = (observed == mask).all(axis=2)
        # Accumulate observed moments only on matching rows.
        values = np.where(rows[:, :, None], x[:, :, o], 0.0)
        patterns.append(
            (
                o,
                rows.sum(axis=1)[:, None],
                values.sum(axis=1),
                values.swapaxes(1, 2) @ values,
            )
        )
    done = np.zeros(batches, dtype=bool)
    for _ in range(1000):
        total = np.zeros_like(mu)
        second = np.zeros_like(cov)
        for o, count, sums, cross in patterns:
            if len(o) == p:
                total += sums
                second += cross
                continue
            # E[X|Xo] = intercept + Xo @ slope, with observed coordinates retained.
            sub = cov[:, o, :]
            slope = np.linalg.solve(sub[:, :, o], sub)
            intercept = mu - np.einsum("bi,bij->bj", mu[:, o], slope)
            part = np.einsum("bi,bij->bj", sums, slope)
            total += count * intercept + part
            st = slope.swapaxes(1, 2)
            conditional = cov - st @ sub
            mix = part[:, :, None] * intercept[:, None, :]
            second += (
                st @ cross @ slope
                + mix
                + mix.swapaxes(1, 2)
                + count[:, :, None]
                * (conditional + intercept[:, :, None] * intercept[:, None, :])
            )
        mean = total / n
        new = second / n - mean[:, :, None] * mean[:, None, :]
        new = (new + new.swapaxes(1, 2)) / 2
        change = np.linalg.norm(new - cov, axis=(1, 2)) / np.linalg.norm(
            cov, axis=(1, 2)
        )
        shift = np.linalg.norm(mean - mu, axis=1) / np.maximum(
            np.linalg.norm(mu, axis=1), np.sqrt(np.trace(cov, axis1=1, axis2=2))
        )
        mu[~done] = mean[~done]
        cov[~done] = new[~done]
        done |= np.maximum(change, shift) < 1e-8
        if done.all():
            np.linalg.cholesky(cov)
            return mu, cov
    raise RuntimeError("Batched EM did not converge")


def score(x, mu, cov, seed, draws):
    """Evaluate both portfolios on identical completions using the public RNG order."""
    rng = np.random.default_rng(seed)
    valid = np.isfinite(x)
    donors = x[valid.all(axis=1)]
    if len(donors) < 20:
        raise ValueError("Insufficient donors")
    plans = []
    for mask in np.unique(valid, axis=0):
        o, h = np.flatnonzero(mask), np.flatnonzero(~mask)
        if not len(h):
            continue
        rows = np.flatnonzero((valid == mask).all(axis=1))
        beta = np.linalg.solve(cov[np.ix_(o, o)], cov[np.ix_(o, h)])
        center = mu[h] + (x[np.ix_(rows, o)] - mu[o]) @ beta
        errors = donors[:, h] - mu[h] - (donors[:, o] - mu[o]) @ beta
        if np.linalg.matrix_rank(errors - errors.mean(axis=0)) < len(h):
            raise ValueError("Deficient donors")
        plans.append((rows, h, center, errors))
    paths = np.broadcast_to(x, (draws, *x.shape)).copy()
    picks = rng.integers(len(donors), size=(draws, sum(len(r) for r, *_ in plans)))
    start = 0
    for rows, h, center, errors in plans:
        paths[:, rows[:, None], h] = (
            center + errors[picks[:, start : start + len(rows)]]
        )
        start += len(rows)
    losses = np.stack(
        [
            -0.5 * (paths[:, :, 1] + paths[:, :, 2]),
            -0.5 * (paths[:, :, 1] - paths[:, :, 2]),
        ]
    )
    if len(x) != 600:
        raise ValueError("Expected 600 days")
    tail = np.partition(losses, -16, axis=2)[:, :, -16:]
    risk = np.stack([tail[:, :, 0], tail[:, :, 1:].mean(axis=2)], axis=2)
    point = risk.mean(axis=1)
    missed = risk.std(axis=1, ddof=1) / np.sqrt(draws) > np.maximum(
        1e-8, 0.01 * np.abs(point)
    )
    vol = np.sqrt(np.diag(W @ cov[1:, 1:] @ W.T))
    return np.column_stack((vol, point)), missed


def trial(job):
    seed, law, mask, reps, draws = job
    _, frame, cov = panel(seed, law, 0.7, mask)
    x = frame.to_numpy()
    sigma = np.sqrt(np.diag(W @ cov @ W.T))
    q = norm.ppf(0.975) if law == "normal" else t.ppf(0.975, 5) * np.sqrt(0.6)
    truth = sigma[:, None] * np.array([1, q, target(law)])
    child = seed + 500000
    rng = np.random.default_rng(np.random.SeedSequence(child).spawn(1)[0])
    samples = [x]
    seeds = [child]
    for _ in range(reps):
        y = x[indices(len(x), 8, rng)]
        if mask != "irregular":
            y = y[np.argsort(np.isfinite(y).sum(axis=1), kind="stable")]
        samples.append(y)
        seeds.append(int(rng.integers(2**62)))
    if mask == "irregular":
        mus, covs = batched_em(np.stack(samples))
        fits = zip(mus, covs, strict=True)
    else:
        fits = map(monotone, samples)
    # Abort the experiment on any failed replicate. No silent exclusions.
    results = [
        score(y, mu, s, child, draws)
        for y, (mu, s), child in zip(samples, fits, seeds, strict=True)
    ]
    points = np.stack([r[0] for r in results])
    misses = np.stack([r[1] for r in results[1:]]).sum(axis=0)
    lo, hi = np.quantile(points[1:], [0.05, 0.95], axis=0)
    rows = []
    for i, name in enumerate(WEIGHTS):
        row = dict(
            seed=seed,
            law=law,
            mask=mask,
            portfolio=name,
            reps=reps,
            draws=draws,
            var_misses=misses[i, 0],
            es_misses=misses[i, 1],
        )
        for j, metric in enumerate(METRICS):
            for suffix, v in [
                ("_truth", truth),
                ("_lo", lo),
                ("_hi", hi),
                ("", points[0]),
            ]:
                row[metric + suffix] = v[i, j]
        rows.append(row)
    return rows


def summarize(df):
    if df.empty or df.draws.nunique() != 1 or df.reps.nunique() != 1:
        raise ValueError("Use one configuration per study")
    if df.duplicated(["law", "mask", "seed", "portfolio"]).any():
        raise ValueError("Duplicate trial")
    if not np.isfinite(df.select_dtypes(include="number")).all().all():
        raise ValueError("Nonfinite records")
    rows = []
    for key, g in df.groupby(["law", "mask", "portfolio"]):
        for m in METRICS:
            truth = g[m + "_truth"]
            lo, hi = g[m + "_lo"], g[m + "_hi"]
            if (lo > hi).any() or (truth <= 0).any():
                raise ValueError("Invalid interval or reference")
            hit = truth.between(lo, hi)
            ci = binomtest(int(hit.sum()), len(g)).proportion_ci()
            rows.append(
                (
                    *key,
                    m,
                    len(g),
                    hit.mean(),
                    ci.low,
                    ci.high,
                    (hi < truth).sum(),
                    (lo > truth).sum(),
                    (g[m] / truth - 1).mean(),
                    ((hi - lo) / truth).mean(),
                )
            )
    return pd.DataFrame(
        rows,
        columns="law mask portfolio metric runs coverage lower95 upper95 below above bias relative_width".split(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--reps", type=int, default=199)
    p.add_argument("--draws", type=int, default=40)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--laws", nargs="+", choices=("normal", "t5"), default=["normal", "t5"]
    )
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    if min(args.runs, args.reps, args.draws) < 2:
        p.error("Need two or more runs, refits and draws")
    jobs = [
        (seed, law, mask, args.reps, args.draws)
        for seed in range(150000, 150000 + args.runs)
        for law in args.laws
        for mask in MASKS
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, rows in enumerate(pool.map(trial, jobs)):
            pd.DataFrame(rows).to_csv(
                args.out, mode="a" if i else "x", header=i == 0, index=False
            )
    results = summarize(pd.read_csv(args.out))
    if args.summary:
        results.to_csv(args.summary, index=False, float_format="%.8f", mode="x")
    print(results.to_string(index=False))
