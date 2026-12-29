"""Independent checks of research-only ES experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t

from coeval.risk import tails


@pytest.fixture
def research(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import heavy_refit, studentized_es

    return heavy_refit, studentized_es


@pytest.mark.parametrize("n", [40, 250, 500, 2000])
def test_excess_formula(research, n):
    _, study = research
    x = np.random.default_rng(n).integers(-20, 21, size=(8, n)).astype(float)
    estimates, errors = study.estimate(x)
    for row, point, se in zip(x, estimates, errors, strict=True):
        q, expected = tails(row, n / 40)
        assert point == pytest.approx(expected)
        assert se == pytest.approx(
            np.maximum(row - q, 0).std(ddof=1) / (0.025 * np.sqrt(n))
        )


@pytest.mark.parametrize("case", ["normal", "t3", "t5", "lognormal"])
def test_es_truth(research, case):
    _, study = research
    if case == "lognormal":
        expected = (
            norm.expect(lambda z: np.exp(z) - np.exp(0.5), lb=norm.ppf(0.975), ub=12)
            / 0.025
        )
    else:
        law = {
            "t3": t(3, scale=1 / np.sqrt(3)),
            "t5": t(5, scale=np.sqrt(0.6)),
            "normal": norm,
        }[case]
        expected = law.expect(lb=law.ppf(0.975), conditional=True)
    assert study.truth(case) == pytest.approx(expected, rel=1e-7)


def test_pivots(research):
    _, study = research
    x = np.random.default_rng(1).standard_t(5, size=500)
    idx = np.random.default_rng(2).integers(500, size=(99, 500))
    base, bad = study.intervals(x, idx)
    scaled, _ = study.intervals(2 * x - 4, idx)
    assert bad == 0
    for key in ("percentile", "studentized"):
        np.testing.assert_allclose(scaled[key], 2 * np.array(base[key]) - 4)
    degenerate, invalid = study.intervals(x, np.zeros_like(idx))
    assert invalid == 99 and "studentized" not in degenerate


def test_staggered_data(research):
    heavy, _ = research
    full, x, cov = heavy.panel(82000)
    assert x.New.isna().sum() == 250
    pd.testing.assert_frame_equal(full.iloc[250:], x.iloc[250:])
    assert np.isfinite(full.to_numpy()).all()
    assert np.linalg.eigvalsh(cov).min() > 0
    with pytest.raises(ValueError):
        heavy.panel(7, df=2)
    row = heavy.trial((82000, 5))
    assert row["es_truth"] > row["var_truth"] > row["volatility_truth"] > 0
    assert row["failed"] == 0


def test_paired_stress_records():
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
    small, default = [
        pd.read_csv(root / f"heavy_refit{suffix}.csv") for suffix in ("", "_default")
    ]
    assert default.seed.tolist() == list(range(82000, 82200))
    pd.testing.assert_frame_equal(
        small[["seed", "es_truth", "full_es"]], default[["seed", "es_truth", "full_es"]]
    )
    assert small.misses.sum() == 3544 and default.misses.sum() == 0
    for data in (small, default):
        assert data.failed.sum() == 0 and data.reps.sum() == 39800
        assert (data.es_hi < data.es_truth).sum() == 51
        assert (data.es_lo > data.es_truth).sum() == 1
    np.testing.assert_array_equal(
        small.es_truth.between(small.es_lo, small.es_hi),
        default.es_truth.between(default.es_lo, default.es_hi),
    )
    report = pd.read_csv(root / "studentized_es.csv")
    assert len(report) == 16 and report.effective.eq(1000).all()
    np.testing.assert_allclose(report.coverage + report.too_low + report.too_high, 1)
