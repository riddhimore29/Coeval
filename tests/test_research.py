"""Independent checks of simulation targets and vectorized controls."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from coeval.risk import tails

root = Path(__file__).resolve().parents[1] / "benchmarks"
control = runpy.run_path(str(root / "tail_controls.py"))


@pytest.mark.parametrize("n", [40, 250, 500])
def test_fractional_es(n):
    x = np.random.default_rng(73).normal(size=(7, n))
    np.testing.assert_allclose(control["es"](x), [tails(row, n / 40)[1] for row in x])


def test_wrap():
    start = np.array([[True, False, True, False], [True, False, False, False]])
    anchors = np.array([[3, 1, 1, 3], [2, 0, 0, 0]])
    np.testing.assert_array_equal(
        control["paths"](start, anchors), [[3, 0, 1, 2], [2, 3, 0, 1]]
    )


@pytest.mark.parametrize("case", ["normal", "t5", "break", "cluster"])
def test_control_truth(case):
    x = control["losses"](case, 200000, np.random.default_rng(18))
    assert control["es"](x) == pytest.approx(control["target"](case), rel=0.04)
    assert control["target"](case) >= norm.pdf(norm.ppf(0.975)) / 0.025 - 1e-10


def test_scaling():
    full, x, s = runpy.run_path(str(root / "scaling.py"))["panel"](500, 10, 1)
    assert np.linalg.eigvalsh(s).min() > 0
    np.testing.assert_array_equal(full[250:], x.iloc[250:].to_numpy())
    assert x.isna().sum().sum() == 1250


def test_refit():
    trial = runpy.run_path(str(root / "refit_study.py"))["trial"]
    r = trial((7000, 5, 8))
    assert r["failed"] == 0 and r["es_truth"] > r["var_truth"]
    assert r["es_lo"] <= r["es_hi"]


def test_refit_records():
    import pandas as pd

    df = pd.read_csv(root / "results" / "refit.csv")
    assert df.seed.tolist() == list(range(7000, 7400))
    assert df.reps.sum() == 79600 and df.failed.sum() == 0
    assert df.misses.sum() == 207
    for metric, hits in [("volatility", 339), ("var", 353), ("es", 333)]:
        assert (
            df[metric + "_truth"].between(df[metric + "_lo"], df[metric + "_hi"]).sum()
            == hits
        )
