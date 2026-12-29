"""Synthetic staggered-history benchmark. Set OPENBLAS_NUM_THREADS=1."""

import argparse
import os
import platform
import tracemalloc
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

import coeval


def panel(n, p, seed):
    rng = np.random.default_rng(seed)
    loading = rng.uniform(0.003, 0.012, p)
    truth = np.outer(loading, loading) + np.eye(p) * 0.0001
    full = rng.normal(size=(n, 1)) * loading + rng.normal(scale=0.01, size=(n, p))
    data = pd.DataFrame(full.copy(), columns=[f"A{i}" for i in range(p)])
    data.iloc[: n // 2, p // 2 :] = np.nan
    return full, data, truth


def run(n, p, seed, method):
    _, data, truth = panel(n, p, seed)
    tracemalloc.start()
    start = perf_counter()
    if method == "drop":
        cov = np.cov(data.dropna().to_numpy().T, ddof=0)
    elif method == "zero":
        cov = np.cov(data.fillna(0).to_numpy().T, ddof=0)
    else:
        cov = coeval.fit(data, method=method).covariance.to_numpy()
    elapsed = perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    w = np.ones(p) / p
    return dict(
        n=n,
        p=p,
        seed=seed,
        method=method,
        seconds=elapsed,
        peak_traced_mib=peak / 2**20,
        relative_cov_error=np.linalg.norm(cov - truth) / np.linalg.norm(truth),
        relative_vol_bias=np.sqrt((w @ cov @ w) / (w @ truth @ w)) - 1,
        system=platform.platform(),
        cpu=platform.processor(),
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        coeval=coeval.__version__,
        threads=os.getenv("OPENBLAS_NUM_THREADS"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[10, 20, 50, 100, 200])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [
        run(2500, p, 171, m)
        for p in args.sizes
        for m in ["drop", "zero", "monotone", "em"]
    ]
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.7g")
