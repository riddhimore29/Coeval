"""Verify the paired dependence control, recorded study and public estimates."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import coeval


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import joint_gaps

    return joint_gaps


@pytest.mark.parametrize("mask", ["shared", "staggered", "irregular"])
def test_control_and_public_risk(study, mask):
    seed = 125001
    full, x, cov = study.panel(seed, "t5", 0.7, mask)
    assert x.isna().sum().sum() == 600
    pd.testing.assert_frame_equal(full.where(x.notna()), x)
    assert np.linalg.eigvalsh(cov).min() > 0
    fit = coeval.fit(x, "em" if mask == "irregular" else "monotone")
    both = x[["A", "B"]].isna().all(axis=1).to_numpy()
    draw_seed = seed + 500000
    paths = np.stack([y.to_numpy()[:, 1:] for y in fit.complete(seed=draw_seed).panels])
    split = study.unpair(paths, both)
    np.testing.assert_array_equal(np.sort(split, axis=0), np.sort(paths, axis=0))
    np.testing.assert_array_equal(split[:, ~both], paths[:, ~both])
    np.testing.assert_array_equal(split[:, :, 0], paths[:, :, 0])
    assert not np.array_equal(split[:, both, 1], paths[:, both, 1])
    record = study.trial((seed, "t5", 0.7, mask, 20))
    for name, (a, b) in study.WEIGHTS.items():
        risk = fit.risk({"Market": 0, "A": a, "B": b}, seed=draw_seed, max_draws=20)
        assert risk.es == pytest.approx(record["joint_" + name], abs=1e-12)
        assert risk.joint_gap_days == record["both"] == both.sum()
        assert risk.donors == record["donors"]
        assert risk.es_precision_met == (not record["joint_" + name + "_miss"])


def test_rotation_breaks_only_pairing(study):
    with pytest.raises(ValueError):
        study.unpair(np.ones((1, 4, 2)), np.ones(4, dtype=bool))
    paths = np.array([[[0.0, 1.0]], [[1.0, 2.0]], [[2.0, 3.0]], [[3.0, 4.0]]])
    split = study.unpair(paths, np.array([True]))
    assert study.diagnostics(paths, 1.5)[0] == pytest.approx(1)
    assert study.diagnostics(split, 1.5)[0] == pytest.approx(-0.2)


def test_recorded_panels(study):
    data = pd.read_csv(Path(study.__file__).parent / "results" / "joint_gaps.csv")
    assert len(data) == 3600 and not data.isna().any().any()
    assert data.groupby(["law", "rho", "mask"]).seed.nunique().eq(200).all()
    assert data.groupby(["law", "rho", "seed"]).long_full.nunique().eq(1).all()
    assert data.draws.eq(40).all()
    s = study.summarize(data)
    assert len(s) == 36
    np.testing.assert_allclose(s.gain, s.split_mae - s.joint_mae, atol=1e-12)
    assert (s.paired_se > 0).all()


def test_three_incomplete_holdings():
    rng = np.random.default_rng(647)
    x = pd.DataFrame(rng.normal(size=(500, 4)), columns=["Market", "A", "B", "C"])
    x.iloc[:100, 1:] = np.nan
    x.iloc[100:200, 2:] = np.nan
    x.iloc[210::7, 1] = np.nan
    f = coeval.fit(x)
    s = f.covariance.to_numpy()
    beta = s[0, 1:] / s[0, 0]
    donors = x.dropna().to_numpy()
    residuals = donors[:, 1:] - donors[:, [0]] * beta
    for y in f.complete(draws=2, seed=23).panels:
        np.testing.assert_array_equal(y.where(x.notna()), x)
        block = y.iloc[:100].to_numpy()
        for error in block[:, 1:] - block[:, [0]] * beta:
            assert np.min(np.linalg.norm(residuals - error, axis=1)) < 1e-11
    r = f.risk({"Market": 0, "A": 0.4, "B": 0.4, "C": 0.2}, seed=23)
    assert r.joint_gap_days == 200
    assert 0 <= r.joint_gap_tail_share <= r.imputed_tail_share <= 1
