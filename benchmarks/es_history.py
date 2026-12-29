"""Paired ES interval diagnostics. Run as python -m benchmarks.es_history."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from benchmarks.tail_controls import es, losses, paths, target


def bounds(point, lo, hi):
    """Reflect percentile endpoints in level or log units for comparison."""
    if not np.isfinite([point, lo, hi]).all() or lo > hi:
        raise ValueError("Invalid estimates")
    pairs = {"percentile": (lo, hi), "basic": (2 * point - hi, 2 * point - lo)}
    if min(point, lo) > 0:
        pairs["log_basic"] = (point**2 / hi, point**2 / lo)
    return pairs


def trial(job):
    seed, n, reps = job
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    length = round(n ** (1 / 3))
    idx = paths(rng.random((reps, n)) < 1 / length, rng.integers(n, size=(reps, n)))
    rows = []
    for case in ("normal", "t5", "cluster", "break"):
        x = losses(case, n, rng)
        lo, hi = np.quantile(es(x[idx]), [0.05, 0.95])
        rows.append((case, n, length, seed, es(x), target(case), lo, hi))
    return rows


def summarize(data):
    output = []
    for (case, n, block), group in data.groupby(["case", "n", "block"]):
        records = []
        for r in group.itertuples():
            for method, (lo, hi) in bounds(r.point, r.lo, r.hi).items():
                records.append(
                    (
                        r.seed,
                        method,
                        int(lo <= r.truth <= hi),
                        int(hi < r.truth),
                        int(lo > r.truth),
                        hi - lo,
                    )
                )
        table = pd.DataFrame(
            records, columns=["seed", "method", "hit", "low", "high", "width"]
        )
        paired = table.pivot(index="seed", columns="method", values="hit")
        for method, g in table.groupby("method"):
            delta = (paired[method] - paired.percentile).dropna()
            ci = binomtest(int(g.hit.sum()), len(g)).proportion_ci()
            output.append(
                dict(
                    case=case,
                    n=n,
                    block=block,
                    method=method,
                    runs=len(group),
                    valid=len(g),
                    coverage=g.hit.mean(),
                    lower95=ci.low,
                    upper95=ci.high,
                    too_low=g.low.mean(),
                    too_high=g.high.mean(),
                    mean_width=g.width.mean(),
                    paired_change=delta.mean(),
                    paired_se=delta.sem(),
                    point_bias=(group.point / group.truth - 1).mean(),
                )
            )
    return pd.DataFrame(output)


def refit_data(path):
    df = pd.read_csv(path)
    return pd.DataFrame(
        dict(
            case="staggered",
            n=df.get("days", 500),
            block=df.block,
            seed=df.seed,
            point=df.es,
            truth=df.es_truth,
            lo=df.es_lo,
            hi=df.es_hi,
        )
    )


def refit_results():
    results = Path(__file__).parent / "results"
    panels = pd.concat(
        [refit_data(results / name) for name in ("refit.csv", "refit_long.csv")]
    )
    return summarize(panels).assign(reps=199)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--reps", type=int, default=199)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jobs = [
        (i, n, args.reps)
        for i in range(41000, 41000 + args.runs)
        for n in (250, 1000, 2500)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for batch in pool.map(trial, jobs, chunksize=3) for row in batch]
    data = pd.DataFrame(
        rows, columns=["case", "n", "block", "seed", "point", "truth", "lo", "hi"]
    )
    controls = summarize(data).assign(reps=args.reps)
    prior = refit_results()
    pd.concat([controls, prior]).to_csv(args.out, index=False, float_format="%.7f")
