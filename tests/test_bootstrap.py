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
