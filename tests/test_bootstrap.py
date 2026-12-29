import numpy as np
import pytest

import coeval as c
from coeval._core.resample import indices


def test_blocks():
    i = indices(10000, 5, np.random.default_rng(7))
    assert 0.77 < np.mean(np.diff(i) == 1) < 0.83


@pytest.mark.parametrize("method", ["em", "monotone"])
def test_refit(method):
    f = c.fit(c.synthetic(150, gaps=False).returns, method)
    w = {"Old": 0.2, "New": 0.8, "Fund": 0}
    args = dict(seed=7, interval=0.9, replicates=12, max_draws=20)
    r = f.risk(w, **args)
    assert r == f.risk(w, **args)
    assert r.volatility == f.risk(w, seed=7).volatility
    assert r.intervals.effective == 12
    assert r.intervals.es[0] < r.intervals.es[1]
    assert "Experimental" in r.summary()


def test_failed_replicates():
    f = c.fit(c.synthetic(40, gaps=False).returns)
    r = f.risk(
        {"Old": 0, "New": 1, "Fund": 0},
        interval=0.9,
        block=1,
        replicates=20,
        seed=5,
        max_draws=20,
    )
    assert r.intervals.failures and r.intervals.es is None
    assert "Independent" in r.summary()
    with pytest.raises(ValueError):
        f.risk({"Old": 0, "New": 1, "Fund": 0}, interval=1)


def test_long_blocks_and_exact_complete_data():
    f = c.fit(c.synthetic(50).complete)
    r = f.risk(
        {"Old": 1, "New": 0, "Fund": 0}, interval=0.5, block=50, replicates=50, seed=55
    )
    assert "Long blocks" in r.summary()
    assert r.intervals.precision_misses == 0
    rng = np.random.default_rng(np.random.SeedSequence(55).spawn(1)[0])
    x = c.synthetic(50).complete.Old.to_numpy()
    vols = []
    for _ in range(50):
        restart = rng.random(50) < 1 / 50
        anchors = rng.integers(50, size=50, dtype=np.int64)
        path = [anchors[0]]
        for j in range(1, 50):
            path.append(anchors[j] if restart[j] else (path[-1] + 1) % 50)
        rng.integers(2**62)
        vols.append(x[path].std())
    np.testing.assert_allclose(r.intervals.volatility, np.quantile(vols, [0.25, 0.75]))


def test_precision_by_measure(monkeypatch):
    from coeval import estimate

    original = estimate.evaluate
    results = []

    def recorded(*args, **kwargs):
        risk = original(*args, **kwargs)
        results.append(risk)
        return risk

    monkeypatch.setattr(estimate, "evaluate", recorded)
    risk = c.fit(c.synthetic(200).returns).risk(
        {"Old": 0, "New": 1, "Fund": 0},
        interval=0.9,
        replicates=20,
        max_draws=20,
        seed=7,
    )
    b = risk.intervals
    draws = results[1:]
    assert len(draws) == b.effective
    assert b.var_precision_misses == sum(
        r.var_mcse > max(1e-8, 0.01 * abs(r.var)) for r in draws
    )
    assert b.es_precision_misses == sum(
        r.es_mcse > max(1e-8, 0.01 * abs(r.es)) for r in draws
    )
    assert b.precision_misses == sum(
        not (r.var_precision_met and r.es_precision_met) for r in draws
    )
    assert b.precision_misses <= b.var_precision_misses + b.es_precision_misses
    assert "ES interval" in risk.summary()
    assert risk.to_frame().at[0, "es_precision_met"] == risk.es_precision_met


def test_donor_ranges_include_failed_replicates(monkeypatch):
    from coeval._core import resample

    f = c.fit(c.synthetic(100, gaps=False).returns, "monotone")
    paths = iter(
        [np.tile(np.arange(50), 2), np.arange(100), np.tile(np.arange(75, 100), 4)]
    )
    monkeypatch.setattr(resample, "indices", lambda *_: next(paths))
    result = f.risk(
        {"Old": 0, "New": 1, "Fund": 0},
        seed=7,
        interval=0.9,
        replicates=3,
        max_draws=20,
    )
    assert result.intervals.complete_row_range == (0, 100)
    assert result.intervals.distinct_donor_range == (0, 50)
    assert result.intervals.effective == 2
    assert result.intervals.es is None
    assert "distinct donor dates" in result.summary()
    assert result.to_frame().at[0, "intervals"]["complete_row_range"] == (0, 100)


def test_exactly_ten_replicates_per_tail():
    from coeval._core.resample import _finish, _Replicates

    result = c.fit(c.synthetic(50).complete).risk(
        {"Old": 1, "New": 0, "Fund": 0}, seed=7
    )
    record = _Replicates()
    for _ in range(200):
        record.add(result)
    for n in [200, 199]:
        b = _finish(result, record, [], 0.9, 4, n, (50, 50), (20, 40))
        assert any("ten replicates" in w for w in b.warnings) == (n < 200)
        record.values.pop()
