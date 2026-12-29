import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t

import coeval as c
from coeval.risk import tails


def test_ties():
    x = np.array([1.0, 1.0, 2.0, 2.0, 5.0])
    assert tails(x, 1) == (2, 5)
    assert tails(x, 2.5) == (2, 3.2)
    assert tails(x, 0.5) == (5, 5)


@pytest.mark.parametrize("df", [None, 5])
def test_reference(df):
    law = norm if df is None else t(df)
    n = 50000
    x = law.ppf((np.arange(n) + 0.5) / n)
    r = c.fit(x[:, None], names=["a"]).risk({"a": 1.0})
    q = law.ppf(0.975)
    es = law.pdf(q) / 0.025
    if df:
        es *= (df + q * q) / (df - 1)
    assert r.volatility == pytest.approx(law.std(), rel=0.002)
    assert r.var == pytest.approx(q, rel=0.001)
    assert r.es == pytest.approx(es, rel=0.002)
    assert r.draws == 1 and r.precision_met
    assert r.annualized_volatility(4) == 2 * r.volatility


def test_average():
    x = c.synthetic().returns
    f = c.fit(x)
    w = {"Fund": -0.2, "New": 0.8, "Old": 1}
    r = f.risk(w, seed=7, alpha=0.98, max_draws=20)
    assert r == f.risk(pd.Series(w), seed=7, alpha=0.98, max_draws=20)
    v = np.array([1, 0.8, -0.2])
    assert r.volatility == pytest.approx(np.sqrt(v @ f.covariance.to_numpy() @ v))
    losses = np.array([np.sort(-y.to_numpy() @ v) for y in f.complete(seed=7).panels])
    assert r.var == pytest.approx(losses[:, -11].mean())
    assert r.es == pytest.approx(losses[:, -10:].mean())
    assert r.to_frame().at[0, "es"] == r.es and "VaR" in r.summary()


def test_adaptive():
    f = c.fit(c.synthetic(200).returns)
    w = {"Old": 0, "New": 1, "Fund": 0}
    r = f.risk(w, seed=7, draws=2, max_draws=7, alpha=0.995)
    assert r.draws == 7 and not r.precision_met and "cap" in r.warnings[-1]
    assert any("effective" in msg for msg in r.warnings)
    for alpha in [0, 1, 1.1, np.nan]:
        with pytest.raises(ValueError):
            f.risk(w, alpha)
    for bad in [
        {},
        dict(w, Old=np.inf),
        dict(w, Old=True),
        dict(w, Other=1),
        pd.Series([1, 2, 3], index=["New", "New", "Old"]),
    ]:
        with pytest.raises(c.InvalidWeightsError):
            f.risk(bad)


def test_batch():
    f = c.fit(c.synthetic().returns)
    weights = pd.DataFrame(
        {"Fund": [0.4, 0], "New": [0.6, 0], "Old": [0, 1]}, index=["mix", "old"]
    )
    result = f.risk_batch(weights, seed=8)
    assert result.loc["mix", "es"] == f.risk(weights.loc["mix"], seed=8).es
    assert result.loc["old", "volatility"] == pytest.approx(
        np.sqrt(f.covariance.at["Old", "Old"])
    )


def test_boundary_ties_share():
    from coeval.risk import _tail_share

    losses = np.array([1.0, 2.0, 2.0, 2.0, 5.0])
    mask = np.array([False, True, False, False, True])
    # The worst day contributes 1 and each tie contributes 0.5 days.
    for order in [np.arange(5), np.arange(4, -1, -1)]:
        assert _tail_share(losses[order], 2.5, 2.0, mask[order]) == pytest.approx(0.6)
    assert _tail_share(losses, 1.0, 2.0, mask) == 1
    assert _tail_share(losses, 0.2, 5.0, mask) == 1


def test_inferred_tail_weight():
    x = c.synthetic().returns
    f = c.fit(x)
    r = f.risk({"Old": 0, "New": -1, "Fund": 0}, seed=7, max_draws=20)
    assert r.observed_portfolio_days == 250
    expected = []
    for y in f.complete(seed=7).panels:
        order = np.argsort(-y.New.to_numpy())
        inferred = x.New.isna().to_numpy()[order]
        expected.append((inferred[:12].sum() + 0.5 * inferred[12]) / 12.5)
    assert r.imputed_tail_share == pytest.approx(np.mean(expected))
    assert r.to_frame().at[0, "imputed_tail_share"] == r.imputed_tail_share
    old = f.risk({"Old": 1, "New": 0, "Fund": 0}, seed=7)
    assert old.observed_portfolio_days == 500 and old.imputed_tail_share == 0


def test_alpha_below_machine_precision():
    f = c.fit(pd.DataFrame({"A": [0.1, -0.2, 0.3]}))
    r = f.risk({"A": 1}, alpha=1e-25)
    assert r.var == pytest.approx(-0.3)
    assert r.es == pytest.approx(-0.2 / 3)


def test_exactly_ten_expected_donor_days():
    f = c.fit(c.synthetic(400, gaps=False).returns)
    risk = f.risk({"Old": 0, "New": 1, "Fund": 0}, alpha=0.95, seed=7)
    assert risk.donors == 200
    assert not any("among complete donors" in warning for warning in risk.warnings)
    assert risk.precision_met == (risk.var_precision_met and risk.es_precision_met)
