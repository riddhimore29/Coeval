"""Parity checks for the specialized conditional-scale research kernel."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import coeval


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import conditional_scale

    return conditional_scale


@pytest.mark.parametrize("case", ["normal", "t5", "t3"])
def test_replay_public_bootstrap(study, case):
    seed = 110007
    if case == "normal":
        x = coeval.synthetic(500, seed, gaps=False).returns
    else:
        _, x, _ = study.panel(seed, df=int(case[-1]))
    baseline = study.trial((seed, case, 12, 20))[0]
    model = coeval.fit(x, "monotone")
    result = model.risk(
        {"Old": 0, "New": 1, "Fund": 0},
        seed=seed + 100000,
        interval=0.9,
        block=8,
        replicates=12,
        max_draws=20,
    )
    assert baseline["point"] == pytest.approx(result.es, abs=1e-12)
    np.testing.assert_allclose(
        [baseline["lo"], baseline["hi"]], result.intervals.es, atol=1e-12, rtol=0
    )
    assert baseline["es_misses"] == result.intervals.es_precision_misses


def test_held_out_and_equivariance(study):
    _, x, _ = study.panel(123)
    x = x.to_numpy()
    paths, w = study.completions(x, 7, 5)
    assert 0 <= w <= 1
    assert np.isfinite(paths).all()
    np.testing.assert_array_equal(
        paths[:, :, 250:], np.broadcast_to(x[250:, 1], (3, 5, 250))
    )
    changed, weight = study.completions(x[:, [2, 1, 0]] * 100 + 1, 7, 5)
    assert weight == pytest.approx(w)
    np.testing.assert_allclose(changed, paths * 100 + 1, atol=1e-11)


def test_scale_ratio(study):
    _, masked, _ = study.panel(201)
    x = masked.to_numpy()
    paths, _ = study.completions(x, 31, 1)
    z = x[:, [0, 2]]
    mu = z.mean(axis=0)
    cov = np.cov(z.T, ddof=0)
    beta = np.linalg.lstsq(
        np.column_stack([np.ones(250), z[250:]]), x[250:, 1], rcond=None
    )[0]
    j = 250 + np.random.default_rng(31).integers(250)

    def mean(i):
        return beta[0] + z[i] @ beta[1:]

    def radius(i):
        return (z[i] - mu) @ np.linalg.solve(cov, z[i] - mu)

    expected = (x[j, 1] - mean(j)) * np.sqrt((3 + radius(0)) / (3 + radius(j)))
    assert paths[1, 0, 0] == pytest.approx(mean(0) + expected)


def test_support(study):
    x = np.ones((40, 3))
    with pytest.raises(ValueError, match="Deficient"):
        study.completions(x, 1, 1)
    x[:21, 1] = np.nan
    with pytest.raises(ValueError, match="few"):
        study.completions(x, 1, 1)


def test_paired_records(study):
    root = Path(study.__file__).parent / "results"
    df = pd.read_csv(root / "conditional_scale.csv")
    assert len(df) == 2700
    assert df.groupby(["case", "seed"]).size().eq(3).all()
    assert df.groupby(["case", "seed"]).full_es.nunique().eq(1).all()
    assert df.failed.sum() == 0
    summary = study.summary(df)
    assert len(summary) == 9
    np.testing.assert_allclose(summary.coverage + summary.too_low + summary.too_high, 1)
    assert summary[summary.method == "raw"].change.eq(0).all()


def test_refuse_unpaired_results(study):
    df = pd.DataFrame(study.trial((110009, "normal", 4, 3)))
    with pytest.raises(ValueError, match="paired"):
        study.summary(df.iloc[:2])
    with pytest.raises(ValueError, match="paired"):
        study.summary(pd.concat([df, df]))
    mixed = df.copy()
    mixed.loc[0, "draws"] = 4
    with pytest.raises(ValueError, match="configuration"):
        study.summary(mixed)
    invalid = df.copy()
    invalid.loc[1, "lo"] = np.nan
    with pytest.raises(ValueError, match="interval"):
        study.summary(invalid)


def test_missing_proxy(study):
    x = coeval.synthetic().returns.to_numpy()
    with pytest.raises(ValueError, match="gaps only"):
        study.completions(x, 1, 20)


def test_same_panels_at_higher_budget(study):
    root = Path(study.__file__).parent / "results"
    low = pd.read_csv(root / "conditional_scale.csv")
    high = pd.read_csv(root / "conditional_scale_160.csv")
    keys = ["seed", "case", "method", "truth", "full_es", "weight"]
    assert len(high) == 900 and high.draws.eq(160).all()
    pd.testing.assert_frame_equal(low[low.seed < 110100][keys], high[keys])
    fixed = high[(high.case == "t5") & (high.method == "fixed")]
    assert fixed.es_misses.sum() == 131
    assert fixed.truth.between(fixed.lo, fixed.hi).sum() == 80
