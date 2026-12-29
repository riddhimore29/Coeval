"""Complete-data diagnostic for interval construction, not production coverage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binomtest, norm, t


@lru_cache
def target(case):
    if case == "normal":
        return norm.pdf(norm.ppf(0.975)) / 0.025
    if case == "t5":
        q = t.ppf(0.975, 5)
        return np.sqrt(0.6) * (5 + q * q) / 4 * t.pdf(q, 5) / 0.025
    scales = np.array([0.5, 1.5])
    q = brentq(lambda x: norm.sf(x / scales).mean() - 0.025, 0, 10)
    return np.mean(scales * norm.pdf(q / scales)) / 0.025


def losses(case, n, rng):
    z = rng.normal(size=n)
    if case == "normal":
        return z
    if case == "t5":
        return rng.standard_t(5, n) * np.sqrt(0.6)
    if case == "break":
        return z * np.repeat([0.5, 1.5], n // 2)
    if case != "cluster":
        raise ValueError(case)
    flips = rng.random(n) < 0.05
    flips[0] = rng.random() < 0.5
    return z * (0.5 + np.cumsum(flips) % 2)


def es(x):
    n = x.shape[-1]
    k = n // 40
    boundary = n - 1 - k
    y = np.partition(x, boundary, axis=-1)
    return (y[..., boundary + 1 :].sum(axis=-1) + (n % 40) / 40 * y[..., boundary]) / (
        n / 40
    )


def paths(starts, anchors):
    n = starts.shape[1]
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(starts, pos, 0), axis=1)
    return (np.take_along_axis(anchors, last, axis=1) + pos - last) % n


def trial(job):
    seed, reps = job
    n = 250
    rng = np.random.default_rng(seed)
    cases = ["normal", "t5", "cluster", "break"]
    data = {case: losses(case, n, rng) for case in cases}
    starts = rng.random((reps, n))
    anchors = rng.integers(n, size=starts.shape)
    noise = rng.standard_normal(starts.shape)
    h = n ** (-0.2)
    out = []
    for block in (1, 6, 15):
        idx = paths(starts < 1 / block, anchors)
        for case, x in data.items():
            raw = x[idx]
            smooth = x.mean() + (raw - x.mean() + h * x.std() * noise) / np.sqrt(
                1 + h * h
            )
            for method, values in (("raw", raw), ("smooth", smooth)):
                lo, hi = np.quantile(es(values), [0.05, 0.95])
                truth = target(case)
                out.append(
                    (
                        case,
                        block,
                        method,
                        int(lo <= truth <= hi),
                        int(hi < truth),
                        hi - lo,
                    )
                )
    return out


def study(runs, reps, workers):
    jobs = [(seed, reps) for seed in range(23000, 23000 + runs)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [
            r for trial_rows in pool.map(trial, jobs, chunksize=5) for r in trial_rows
        ]
    df = pd.DataFrame(rows, columns=["case", "block", "method", "hit", "low", "width"])
    summary = []
    for keys, g in df.groupby(["case", "block", "method"]):
        ci = binomtest(int(g.hit.sum()), runs).proportion_ci()
        summary.append(
            (
                *keys,
                runs,
                reps,
                g.hit.mean(),
                ci.low,
                ci.high,
                g.low.mean(),
                g.width.mean(),
            )
        )
    return pd.DataFrame(
        summary,
        columns=[
            "case",
            "block",
            "method",
            "runs",
            "reps",
            "coverage",
            "lower95",
            "upper95",
            "too_low",
            "width",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--reps", type=int, default=199)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    study(args.runs, args.reps, args.workers).to_csv(
        args.out, index=False, float_format="%.6f"
    )
