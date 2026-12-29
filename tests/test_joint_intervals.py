"""Verify experimental refits and interval endpoints against the public library."""

from pathlib import Path

import numpy as np
import pytest

import coeval


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import joint_intervals

    return joint_intervals


@pytest.mark.parametrize("mask", ["shared", "staggered", "irregular"])
@pytest.mark.parametrize("law", ["normal", "t5"])
def test_public_intervals(study, mask, law):
    seed = 150002
    _, x, _ = study.panel(seed, law, 0.7, mask)
    fit = coeval.fit(x, "em" if mask == "irregular" else "monotone")
    rows = study.trial((seed, law, mask, 10, 40))
    for row in rows:
        a, b = study.WEIGHTS[row["portfolio"]]
        r = fit.risk(
            {"Market": 0, "A": a, "B": b},
            interval=0.9,
            seed=seed + 500000,
            block=8,
            replicates=10,
            draws=40,
            max_draws=40,
        )
        assert r.intervals.effective == 10
        assert row["var_misses"] == r.intervals.var_precision_misses
        assert row["es_misses"] == r.intervals.es_precision_misses
        for metric in study.METRICS:
            assert row[metric] == pytest.approx(getattr(r, metric), abs=1e-11)
            np.testing.assert_allclose(
                [row[metric + "_lo"], row[metric + "_hi"]],
                getattr(r.intervals, metric),
                rtol=0,
                atol=1e-11,
            )


def test_batched_moments(study):
    panels = [study.panel(150010, "t5", 0.7, mask)[1] for mask in study.MASKS]
    mu, cov = study.batched_em(np.stack([x.to_numpy() for x in panels]))
    for j, x in enumerate(panels):
        fit = coeval.fit(x)
        np.testing.assert_allclose(mu[j], fit.mean, atol=1e-12, rtol=0)
        np.testing.assert_allclose(cov[j], fit.covariance, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="donors"):
        study.batched_em(np.stack([x.to_numpy()[:10] for x in panels]))
    with pytest.raises(ValueError, match="market"):
        study.batched_em(np.zeros((1, 10, 2)))


def test_recorded_results(study):
    import pandas as pd

    root = Path(study.__file__).parent / "results"
    df = pd.read_csv(root / "joint_intervals.csv")
    assert len(df) == 2400
    assert df.groupby(["mask", "law", "portfolio"]).seed.nunique().eq(200).all()
    assert df.groupby(["mask", "law", "seed"]).size().eq(2).all()
    assert df.es_misses.sum() == 48857 and df.var_misses.sum() == 80629
    assert df.reps.eq(199).all() and df.draws.eq(40).all()
    rows = study.summarize(df)
    pd.testing.assert_frame_equal(
        rows, pd.read_csv(root / "joint_interval_summary.csv"), atol=1e-8
    )
    for metric in study.METRICS:
        assert (df[metric + "_hi"] >= df[metric + "_lo"]).all()
    assert rows[rows.metric == "es"].coverage.max() == pytest.approx(0.855)
    np.testing.assert_allclose((rows.below + rows.above) / rows.runs + rows.coverage, 1)


def test_reject_broken_records(study):
    import pandas as pd

    frame = pd.DataFrame(study.trial((150000, "normal", "shared", 3, 4)))
    with pytest.raises(ValueError, match="Duplicate"):
        study.summarize(pd.concat([frame, frame]))
    with pytest.raises(ValueError, match="Nonfinite"):
        study.summarize(frame.assign(es_lo=np.nan))
    with pytest.raises(ValueError, match="Invalid"):
        study.summarize(frame.assign(es_hi=-1))
    with pytest.raises(ValueError, match="configuration"):
        study.summarize(frame.assign(draws=[20, 40]))


def test_matched_precision_study():
    import pandas as pd

    root = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
    data = pd.read_csv(root / "joint_intervals.csv")
    low = data[(data.law == "t5") & (data.seed < 150050)].reset_index(drop=True)
    high = pd.read_csv(root / "joint_intervals_160.csv")
    keys = [
        "seed",
        "law",
        "mask",
        "portfolio",
        "reps",
        "es_truth",
        "volatility_lo",
        "volatility_hi",
    ]
    pd.testing.assert_frame_equal(low[keys], high[keys])
    assert high.draws.eq(160).all() and len(high) == 300
    assert (low.es_misses.sum(), high.es_misses.sum()) == (9268, 1014)
    a = low.es_truth.between(low.es_lo, low.es_hi)
    b = high.es_truth.between(high.es_lo, high.es_hi)
    assert a.sum() == b.sum() == 190 and (a != b).sum() == 2
