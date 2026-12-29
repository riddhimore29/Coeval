import numpy as np
import pandas as pd
import pytest

import coeval as c
from coeval._core.em import expectation, groups


def test_conditional():
    x = np.array([[3.0, np.nan]])
    y, v, ll = expectation(
        x, groups(x), np.array([1.0, 2.0]), np.array([[4.0, 2.0], [2.0, 9.0]])
    )
    np.testing.assert_allclose(y, [[3, 3]])
    np.testing.assert_allclose(v, [[0, 0], [0, 8]])
    assert ll == pytest.approx(-0.5 * (np.log(8 * np.pi) + 1))


@pytest.mark.parametrize("method", ["em", "monotone"])
def test_complete(method):
    x = c.synthetic().complete
    f = c.fit(x, method)
    np.testing.assert_allclose(f.covariance, np.cov(x.T, ddof=0), atol=1e-15)
    np.testing.assert_allclose(f.mean, x.mean())
    copy = f.covariance
    copy.iloc[0, 0] = 0
    assert f.covariance.iloc[0, 0] > 0
    assert c.fit(x[["Old"]], method).covariance.shape == (1, 1)


@pytest.mark.parametrize("tol", [1e-6, 1e-10])
@pytest.mark.parametrize("seed", range(10))
def test_regression(seed, tol):
    x = c.synthetic(seed=seed, gaps=False).returns[["New", "Old", "Fund"]] * 100
    x.iloc[:110, 2] = np.nan
    f = c.fit(x, tol=tol)
    g = c.fit(x, "monotone")
    assert list(f.mean.index) == list(g.mean.index) == list(x)
    np.testing.assert_allclose(f.mean, g.mean, rtol=0, atol=1e-6)
    np.testing.assert_allclose(f.covariance, g.covariance, rtol=0, atol=1e-6)
    assert min(np.diff(f.log_likelihood)) >= -1e-9
    assert f.relative_changes[-1] < tol


def test_arbitrary():
    x = c.synthetic().returns
    x.iloc[17] = np.nan
    f = c.fit(x)
    assert f.n_obs == 499
    assert np.linalg.eigvalsh(f.covariance).min() > 0
    g = c.fit(x.iloc[:, ::-1] * 100)
    np.testing.assert_allclose(g.covariance.iloc[::-1, ::-1], f.covariance * 10000)
    with pytest.raises(c.NonMonotonePatternError):
        c.fit(x, "monotone")
    with pytest.raises(c.ConvergenceError):
        c.fit(x, max_iter=1)


def test_support():
    x = pd.DataFrame({"a": [1, 2, 3, 4, np.nan, np.nan], "b": [np.nan] * 4 + [1, 2]})
    with pytest.raises(c.NoOverlapError) as exc:
        c.fit(x)
    assert exc.value.pairs == (("a", "b"),)
    x.iloc[3, 1] = 4
    with pytest.raises(c.InsufficientOverlapError) as e:
        c.fit(x)
    assert e.value.available == 1
    with pytest.raises(c.InvalidPanelError):
        c.fit(x.fillna(1).assign(a=1))
    with pytest.raises(c.NumericalStabilityError):
        c.fit(pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]}))


def test_condition():
    rng = np.random.default_rng(4)
    v = rng.normal(size=100)
    f = c.fit(np.column_stack((v, v + rng.normal(size=100) * 1e-5)), names=["A", "B"])
    assert f.condition_number > 1e10 and f.warnings


def test_regression_support():
    from coeval._core.monotone import monotone

    with pytest.raises(c.InsufficientOverlapError):
        monotone(np.ones((2, 2)))
    with pytest.raises(c.NumericalStabilityError, match="Rank"):
        monotone(np.ones((4, 2)))


def test_joint_support_despite_pairwise_overlap():
    x = np.random.default_rng(7).normal(size=(15, 4))
    for j in range(4):
        x[3 * j : 3 * j + 3, j] = np.nan
    panel = pd.DataFrame(x, columns=list("ABCD"))
    assert c.audit(panel).overlap.to_numpy().min() == 9
    with pytest.raises(c.InsufficientOverlapError) as exc:
        c.fit(panel)
    assert (exc.value.required, exc.value.available) == (5, 3)
