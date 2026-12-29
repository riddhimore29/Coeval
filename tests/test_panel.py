from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import coeval as c


def test_support():
    x = pd.DataFrame(
        dict(
            A=[0, 0, None, 0, 1, None],
            B=[None, None, None, 1, 2, 3],
            C=[1, 2, None, None, None, None],
            D=[np.nan] * 6,
        )
    )
    original = x.copy()
    a = c.audit(x, zero_run=2)
    assert a.empty_rows == (2,)
    assert a.assets.loc["A", "longest_zero_run"] == 2
    assert a.assets.loc["A", "interior"] == a.assets.loc["A", "trailing"] == 1
    assert a.assets.loc["B", "leading"] == 3
    assert a.assets.loc["C", "last"] == 1
    assert ("B", "C") in a.no_overlap and ("A", "B") in a.short_pairs
    assert a.errors and any("stale" in w for w in a.warnings)
    assert a.patterns[(False,) * 4] == 1
    pd.testing.assert_frame_equal(x, original)


@pytest.mark.parametrize(
    "x",
    [
        pd.DataFrame({"A": [1, "oops"]}),
        pd.DataFrame({"A": [np.inf]}),
        pd.DataFrame([[1, 2]], columns=["X", "X"]),
        np.ones((2, 2)),
        pd.DataFrame(),
        pd.DataFrame({"A": [True]}),
    ],
)
def test_bad(x):
    with pytest.raises(c.InvalidPanelError):
        c.audit(x)


def test_dates():
    x = pd.DataFrame(
        {"A": [1, 1, 1]},
        index=pd.to_datetime(["2020-01-10", "2020-01-01", "2020-01-02"]),
    )
    a = c.audit(x, min_overlap=2)
    assert len(a.warnings) == 2 and a.errors
    assert a.assets.loc["A", "first"] == x.index.min()
    with pytest.raises(c.DuplicateDateError):
        c.audit(pd.concat([x, x]))


@given(
    st.lists(
        st.tuples(*[st.sampled_from([0.0, 1.0, np.nan])] * 3), min_size=1, max_size=60
    )
)
def test_pairs(rows):
    x = np.array(rows)
    a = c.audit(x, names=list("ABC"))
    for i in range(3):
        for j in range(3):
            assert a.overlap.iloc[i, j] == np.isfinite(x[:, [i, j]]).all(axis=1).sum()
    assert a.missing == np.isnan(x).sum()
    assert sum(a.patterns.values()) == len(rows)


def test_seed():
    s = c.synthetic()
    pd.testing.assert_frame_equal(s.returns, c.synthetic().returns)
    assert not s.complete.isna().any().any()
    assert c.audit(s.returns).overlap.loc["New", "Old"] == 250


def test_readme():
    exec(
        Path("README.md")
        .read_text(encoding="utf8")
        .split("```python")[1]
        .split("```")[0],
        {},
    )


def test_many_pairs_sorted_by_input_order():
    x = pd.DataFrame(
        [[0, np.nan, 1, 0], [np.nan, 1, 0, 0], [np.nan, 1, 1, 0]], columns=list("ZAXB")
    )
    a = c.audit(x, min_overlap=3)
    assert a.no_overlap == (("Z", "A"),)
    assert a.short_pairs == (("Z", "X"), ("Z", "B"), ("A", "X"), ("A", "B"))
