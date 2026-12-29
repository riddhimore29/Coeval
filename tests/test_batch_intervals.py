"""Batch refits must match seeded individual estimates and isolate failures."""

import pandas as pd
import pytest

import coeval
from coeval import estimate


def portfolios():
    return pd.DataFrame(
        {"Fund": [0.5, -0.5], "Old": [0.0, 0.0], "New": [0.5, 0.5]},
        index=["long", "spread"],
    )


@pytest.mark.parametrize("method", ["monotone", "em"])
def test_shared_refits(monkeypatch, method):
    f = coeval.fit(coeval.synthetic(160, gaps=method == "em").returns, method)
    weights = portfolios()
    before = weights.copy()
    options = dict(
        seed=77, alpha=0.95, interval=0.9, replicates=12, block=3, draws=4, max_draws=16
    )
    expected = pd.concat(
        [f.risk(w, **options).to_frame() for _, w in weights.iterrows()],
        ignore_index=True,
    ).set_axis(weights.index)
    original = estimate.fit
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(estimate, "fit", counted)
    actual = f.risk_batch(weights, **options)
    assert len(calls) == 12
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(before, weights)
    pd.testing.assert_frame_equal(
        f.risk_batch(weights.iloc[::-1], **options).iloc[::-1], expected
    )


def test_failed_refits(monkeypatch):
    f = coeval.fit(coeval.synthetic(100, gaps=False).returns, "monotone")
    original = estimate.fit
    counter = iter(range(10))

    def one_failure(*args, **kwargs):
        if next(counter) == 0:
            raise coeval.ConvergenceError("test refit failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(estimate, "fit", one_failure)
    risk = estimate.Fit.risk

    def isolated(self, w, *args, **kwargs):
        if w["Fund"] < 0:
            raise coeval.NumericalStabilityError("test portfolio failure")
        return risk(self, w, *args, **kwargs)

    monkeypatch.setattr(estimate.Fit, "risk", isolated)
    results = f.risk_batch(
        portfolios(), interval=0.9, replicates=10, seed=9, max_draws=20
    )
    good, bad = results.intervals
    assert good["effective"] == 9 and good["es"] is not None
    assert good["failures"] == (("ConvergenceError", 1),)
    assert bad["effective"] == 0 and bad["es"] is None
    assert dict(bad["failures"]) == {
        "ConvergenceError": 1,
        "NumericalStabilityError": 9,
    }
    assert not any("withheld" in s for s in results.at["long", "warnings"])


def test_invalid_batch():
    f = coeval.fit(coeval.synthetic().complete)
    with pytest.raises(ValueError, match="unique"):
        f.risk_batch(pd.concat([portfolios()] * 2), interval=0.9)
    with pytest.raises(ValueError, match="block"):
        f.risk_batch(portfolios(), interval=0.9, block=0)
    with pytest.raises(coeval.InvalidWeightsError):
        f.risk_batch(portfolios().drop(columns="Fund"), interval=0.9)
