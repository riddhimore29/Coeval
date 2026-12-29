"""Paired research experiment for New-only risk with two complete proxies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import coeval
from benchmarks.heavy_refit import panel
from benchmarks.tail_controls import es, target
from coeval._core.resample import indices

METHODS = ("raw", "fixed", "estimated")


def completions(x, seed, draws):
    """Fit New on Old and Fund and return simulated New paths for each method."""
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not np.isfinite(x[:, [0, 2]]).all()
        or np.isinf(x[:, 1]).any()
    ):
        raise ValueError("Expected Old, New, Fund with gaps only in New")
    obs = np.isfinite(x[:, 1])
    if obs.sum() < 20:
        raise ValueError("Too few donors")
    proxies = x[:, [0, 2]]
    z = proxies - proxies.mean(axis=0)
    cov = z.T @ z / len(x)

    design = np.column_stack([np.ones(len(x)), z])
    coef, _, rank, _ = np.linalg.lstsq(design[obs], x[obs, 1], rcond=None)
    if rank != 3:
        raise ValueError("Deficient donor design")
    d = np.sum(z * np.linalg.solve(cov, z.T).T, axis=1)
    mean = design @ coef
    error = x[obs, 1] - mean[obs]
    power = error**2
    centered = d[obs] - d[obs].mean()
    denom = (centered @ centered) * power.mean()
    if denom <= 0:
        raise ValueError("No scale variation")
    weight = np.clip(5 * (centered @ power) / denom, 0, 1)
    donors = np.random.default_rng(seed).integers(
        len(error), size=(draws, int((~obs).sum()))
    )
    paths = np.broadcast_to(x[:, 1], (3, draws, len(x))).copy()
    for j, w in enumerate((0, 1, weight)):
        scale = np.sqrt(1 + w * (d - 2) / 5)
        paths[j][:, ~obs] = mean[~obs] + scale[~obs] * (error / scale[obs])[donors]
    return paths, float(weight)


def evaluate(x, seed, draws):
    paths, weight = completions(x, seed, draws)
    scores = es(-paths)
    point = scores.mean(axis=1)
    misses = scores.std(axis=1, ddof=1) / np.sqrt(draws) > np.maximum(
        1e-8, 0.01 * abs(point)
    )
    return point, misses, weight


def trial(job):
    seed, case, reps, draws = job
    if case == "normal":
        sample = coeval.synthetic(500, seed, gaps=False)
        full, masked, cov = sample.complete, sample.returns, sample.covariance
    else:
        full, masked, cov = panel(seed, df={"t5": 5, "t3": 3}[case])
    x = masked.to_numpy()
    truth = np.sqrt(cov.at["New", "New"]) * target(case)
    reference = es(-full.New.to_numpy())
    simulation_seed = seed + 100000
    point, point_miss, weight = evaluate(x, simulation_seed, draws)
    rng = np.random.default_rng(np.random.SeedSequence(simulation_seed).spawn(1)[0])
    values = []
    misses = np.zeros(3, dtype=int)
    for _ in range(reps):
        sample = x[indices(len(x), 8, rng)]
        child = int(rng.integers(2**62))
        try:
            risks, miss, _ = evaluate(sample, child, draws)
        except (ValueError, np.linalg.LinAlgError):
            continue
        values.append(risks)
        misses += miss
    if len(values) < 0.9 * reps:
        raise RuntimeError(f"Insufficient refits: {seed} {case}")
    lo, hi = np.quantile(values, [0.05, 0.95], axis=0)
    return [
        dict(
            seed=seed,
            case=case,
            method=name,
            truth=truth,
            full_es=reference,
            point=point[j],
            lo=lo[j],
            hi=hi[j],
            weight=[0, 1, weight][j],
            draws=draws,
            point_miss=int(point_miss[j]),
            reps=reps,
            failed=reps - len(values),
            es_misses=misses[j],
        )
        for j, name in enumerate(METHODS)
    ]


def summary(df):
    if df.empty or df.draws.nunique() != 1 or df.reps.nunique() != 1:
        raise ValueError("Summarize one study configuration at a time")
    if (
        df.duplicated(["case", "seed", "method"]).any()
        or not df.groupby(["case", "seed"])
        .method.apply(lambda x: set(x) == set(METHODS))
        .all()
    ):
        raise ValueError("Need one row per paired method")
    if (
        not np.isfinite(df[["point", "truth", "lo", "hi", "full_es"]]).all().all()
        or (df.lo > df.hi).any()
    ):
        raise ValueError("Invalid interval records")
    rows = []
    for case, g in df.groupby("case"):
        valid = g.assign(hit=g.truth.between(g.lo, g.hi).astype(int))
        hits = valid.pivot(index="seed", columns="method", values="hit")
        for method, h in valid.groupby("method"):
            delta = hits[method] - hits.raw
            ci = binomtest(int(h.hit.sum()), len(h)).proportion_ci()
            rows.append(
                dict(
                    case=case,
                    method=method,
                    trials=len(h),
                    coverage=h.hit.mean(),
                    lower95=ci.low,
                    upper95=ci.high,
                    change=delta.mean(),
                    paired_se=delta.sem(),
                    too_low=(h.hi < h.truth).mean(),
                    too_high=(h.lo > h.truth).mean(),
                    relative_bias=(h.point / h.truth - 1).mean(),
                    mask_mae=(h.point / h.full_es - 1).abs().mean(),
                    width=(h.hi - h.lo).mean(),
                    weight=h.weight.mean(),
                    failures=h.failed.sum(),
                    es_misses=h.es_misses.sum(),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--reps", type=int, default=199)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.runs, args.reps, args.draws) < 2:
        parser.error("Need at least two runs, replicates and draws")
    jobs = [
        (seed, case, args.reps, args.draws)
        for seed in range(110000, 110000 + args.runs)
        for case in ("normal", "t5", "t3")
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, rows in enumerate(pool.map(trial, jobs, chunksize=2)):
            pd.DataFrame(rows).to_csv(
                args.out, mode="a" if i else "x", header=i == 0, index=False
            )
    print(summary(pd.read_csv(args.out)).to_string(index=False))
