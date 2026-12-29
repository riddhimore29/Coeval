import numpy as np
import pandas as pd
import pytest

import coeval as c


def test_joint():
    x = c.synthetic().complete
    x.iloc[:100, 1:] = np.nan
    x.iloc[12, :] = np.nan
    f = c.fit(x)
    original = x.copy()
    x.iloc[:, :] = 0
    a = f.complete(draws=2, seed=7)
    b = f.complete(draws=2, seed=7)
    assert a.donors == 400
    s = f.covariance.to_numpy()
    beta = s[0, 1:] / s[0, 0]

    def residual(z):
        return z[:, 1:] - z[:, [0]] * beta

    for y, z in zip(a.panels, b.panels, strict=True):
        pd.testing.assert_frame_equal(y, z)
        np.testing.assert_array_equal(y[original.notna()], original)
        assert y.index.equals(original.index) and y.notna().all().all()
        e = residual(y.to_numpy())
        for v in np.delete(e[:100], 12, axis=0):
            assert np.min(np.linalg.norm(e[100:] - v, axis=1)) < 1e-12
        assert (y.iloc[100:] == y.iloc[12]).all(axis=1).any()
    assert not a.panels[0].equals(a.panels[1])


def test_donors():
    f = c.fit(c.synthetic(40, gaps=False).returns)
    with pytest.raises(c.InsufficientOverlapError) as exc:
        f.complete(min_donors=21)
    assert exc.value.available == 20
    with pytest.raises(ValueError):
        f.complete(draws=0)


def test_skew_tail():
    rng = np.random.default_rng(9)
    x = rng.normal(size=5000)
    noise = 1 - rng.lognormal(size=len(x))
    y = pd.DataFrame({"A": x, "B": x + noise})
    y.iloc[:2000, 1] = np.nan
    draws = c.fit(y).complete(seed=42)
    e = np.concatenate([(p.B - p.A).to_numpy()[:2000] for p in draws.panels])
    gaussian = rng.normal(noise.mean(), noise.std(), len(e))
    target = np.quantile(noise[:2000], 0.01)
    assert abs(np.quantile(e, 0.01) - target) < abs(
        np.quantile(gaussian, 0.01) - target
    )
    assert pd.Series(e).skew() < -2 and pd.Series(e).kurt() > 10


def test_deficient_residuals():
    from coeval._core.complete import samples

    x = np.column_stack((np.arange(25.0), np.ones(25)))
    x[0, 1] = np.nan
    with pytest.raises(c.NumericalStabilityError, match="rank"):
        next(samples(x, np.zeros(2), np.eye(2), 7, 20))
