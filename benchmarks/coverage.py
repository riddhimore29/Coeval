"""Staggered Gaussian coverage study. Use --runs 2000 --reps 500 for research."""

import argparse

import numpy as np
from scipy.stats import binomtest, norm

import coeval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--reps", type=int, default=100)
    args = parser.parse_args()
    hits = np.zeros(3, dtype=int)
    valid = failures = misses = 0
    for seed in range(args.runs):
        sample = coeval.synthetic(500, seed, gaps=False)
        sigma = np.sqrt(sample.covariance.at["New", "New"])
        q = norm.ppf(0.975)
        truth = sigma * np.array([1, q, norm.pdf(q) / 0.025])
        f = coeval.fit(sample.returns, "monotone")
        r = f.risk(
            {"Old": 0, "New": 1, "Fund": 0},
            interval=0.9,
            replicates=args.reps,
            seed=100000 + seed,
            max_draws=80,
        )
        b = r.intervals
        failures += b.requested - b.effective
        misses += b.precision_misses
        if b.es is None:
            continue
        valid += 1
        for i, (lo, hi) in enumerate([b.volatility, b.var, b.es]):
            hits[i] += lo <= truth[i] <= hi
    print(args, "usable", valid, "failed refits", failures, "MC misses", misses)
    if valid:
        for name, k in zip(["vol", "VaR", "ES"], hits, strict=True):
            print(name, k / valid, binomtest(int(k), valid).proportion_ci())


if __name__ == "__main__":
    main()
