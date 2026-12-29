import numpy as np
import pandas as pd
import pytest

import coeval as c
from coeval.compare import pairwise


def test_baselines():
    x = c.synthetic().returns
    w = {"Old": 0.4, "New": 0.5, "Fund": 0.1}
    table = c.compare(x, w, ["drop", "zero", "pairwise", "em"], seed=7)
    for name, y in [("drop", x.dropna()), ("zero", x.fillna(0))]:
        losses = -y.to_numpy() @ np.array(list(w.values()))
        assert table.at[name, "volatility"] == pytest.approx(losses.std())
        assert table.at[name, "var"] == pytest.approx(
            np.quantile(losses, 0.975, method="inverted_cdf")
        )
    n = c.audit(x).overlap
    np.testing.assert_allclose(pairwise(x.to_numpy()), x.cov() * (n - 1) / n)
    assert np.isnan(table.at["pairwise", "es"])
    assert table.at["em", "es"] == c.fit(x).risk(w, seed=7).es
    assert "zero" not in c.compare(x, w).index


def test_invalid():
    x = pd.DataFrame(
        [
            [1, 1, None],
            [-1, -1, None],
            [1, None, 1],
            [-1, None, -1],
            [None, 1, -1],
            [None, -1, 1],
        ],
        columns=list("ABC"),
    )
    table = c.compare(x, dict.fromkeys("ABC", 1))
    assert not table.covariance_valid.any()
    assert "Indefinite" in str(table.loc["pairwise", "warnings"])
    assert table.volatility.isna().all()
    with pytest.raises(ValueError):
        c.compare(x, dict.fromkeys("ABC", 1), ["bad"])
