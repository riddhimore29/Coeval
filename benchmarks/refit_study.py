"""Production refit coverage on independent staggered Gaussian panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

import coeval


def trial(config):
    seed, reps, block, *options = config
    days = options[0] if options else 500
    data = coeval.synthetic(days, seed, gaps=False)
    sigma = np.sqrt(data.covariance.at["New", "New"])
    q = norm.ppf(0.975)
    truth = sigma * np.array([1, q, norm.pdf(q) / 0.025])
    f = coeval.fit(data.returns, "monotone")
    r = f.risk(
        {"Old": 0, "New": 1, "Fund": 0},
        interval=0.9,
        replicates=reps,
        block=block,
        seed=100000 + seed,
        max_draws=80,
    )
    b = r.intervals
    row = dict(
        seed=seed,
        days=days,
        block=block,
        reps=reps,
        failed=reps - b.effective,
        misses=b.precision_misses,
    )
    for name, target in zip(("volatility", "var", "es"), truth, strict=True):
        bounds = getattr(b, name)
        row[name] = getattr(r, name)
        row[name + "_truth"] = target
        row[name + "_lo"], row[name + "_hi"] = bounds or (np.nan, np.nan)
    return row


def summarize(df):
    for block, g in df.groupby("block"):
        print(
            "Block",
            block,
            "failures",
            g.failed.sum(),
            "precision misses",
            g.misses.sum(),
        )
        for name in ("volatility", "var", "es"):
            valid = g.dropna(subset=[name + "_lo"])
            truth = valid[name + "_truth"]
            below = int((valid[name + "_hi"] < truth).sum())
            above = int((valid[name + "_lo"] > truth).sum())
            n = len(valid)
            if n:
                hits = n - below - above
                ci = binomtest(hits, n).proportion_ci()
                print(
                    name,
                    n,
                    hits,
                    below,
                    above,
                    round(hits / n, 4),
                    round(ci.low, 4),
                    round(ci.high, 4),
                    "relative bias",
                    round((valid[name] / truth - 1).mean(), 5),
                )
            else:
                print(name, "all intervals withheld")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=400)
    parser.add_argument("--reps", type=int, default=199)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--blocks", type=int, nargs="+", default=[8])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--days", type=int, default=500)
    parser.add_argument("--first-seed", type=int, default=7000)
    args = parser.parse_args()
    jobs = [
        (seed, args.reps, b, args.days)
        for seed in range(args.first_seed, args.first_seed + args.runs)
        for b in args.blocks
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(trial, jobs)):
            pd.DataFrame([row]).to_csv(
                args.out, mode="a" if i else "x", header=i == 0, index=False
            )
    summarize(pd.read_csv(args.out))
