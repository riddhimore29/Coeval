"""Staggered Student-t stress test through the public API."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

import coeval
from benchmarks.refit_study import summarize


def panel(seed, n=500, df=5):
    if df <= 2:
        raise ValueError("Need finite population covariance")
    data = coeval.synthetic(n, seed, gaps=False)
    scale = np.sqrt((df - 2) / np.random.default_rng([seed, 91]).chisquare(df, n))
    full = data.complete.mul(scale, axis=0)
    return full, full.mask(data.returns.isna()), data.covariance


def trial(job):
    seed, reps, *options = job
    cap = options[0] if options else 80
    full, masked, cov = panel(seed)
    sigma = np.sqrt(cov.at["New", "New"])
    q = t.ppf(0.975, 5)
    factor = sigma * np.sqrt(3 / 5)
    truth = [sigma, factor * q, factor * (5 + q * q) / 4 * t.pdf(q, 5) / 0.025]
    model = coeval.fit(masked, "monotone")
    risk = model.risk(
        {"New": 1, "Old": 0, "Fund": 0},
        alpha=0.975,
        interval=0.90,
        block=8,
        replicates=reps,
        seed=seed + 100000,
        max_draws=cap,
    )
    b = risk.intervals
    row = dict(
        seed=seed,
        block=8,
        reps=reps,
        failed=reps - b.effective,
        misses=b.precision_misses,
        imputed_tail_share=risk.imputed_tail_share,
        full_es=coeval.fit(full).risk({"New": 1, "Old": 0, "Fund": 0}).es,
    )
    for name, target in zip(("volatility", "var", "es"), truth, strict=True):
        row[name] = getattr(risk, name)
        row[name + "_truth"] = target
        row[name + "_lo"], row[name + "_hi"] = getattr(b, name) or (np.nan, np.nan)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--reps", type=int, default=199)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=80)
    args = parser.parse_args()
    jobs = [(seed, args.reps, args.cap) for seed in range(82000, 82000 + args.runs)]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(trial, jobs)):
            pd.DataFrame([row]).to_csv(
                args.out, mode="a" if i else "x", header=i == 0, index=False
            )
    summarize(pd.read_csv(args.out))
