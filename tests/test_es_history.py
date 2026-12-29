"""Check the research-only transformations and recorded results."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import es_history

    return es_history


def test_reflection(study):
    assert study.bounds(4.0, 2.0, 5.0) == {
        "percentile": (2.0, 5.0),
        "basic": (3.0, 6.0),
        "log_basic": (3.2, 8.0),
    }
    assert "log_basic" not in study.bounds(2.0, -1.0, 3.0)
    with pytest.raises(ValueError):
        study.bounds(2.0, 3.0, 1.0)


def test_long_records(study):
    root = Path(study.__file__).parent / "results"
    data = pd.read_csv(root / "refit_long.csv")
    assert list(data.seed) == list(range(55000, 55200))
    assert data.reps.sum() == 39800 and data.failed.sum() == data.misses.sum() == 0
    for name, hits in [("volatility", 182), ("var", 179), ("es", 175)]:
        assert (
            data[name + "_truth"].between(data[name + "_lo"], data[name + "_hi"]).sum()
            == hits
        )
    table = pd.read_csv(root / "es_history.csv")
    saved = table[table.case == "staggered"].reset_index(drop=True)
    pd.testing.assert_frame_equal(saved, study.refit_results(), atol=1e-7)
    assert len(table) == 42
    np.testing.assert_allclose(table.coverage + table.too_high + table.too_low, 1)


def test_paired_se(study):
    data = pd.DataFrame(
        {
            "case": "paired",
            "n": 500,
            "block": 8,
            "seed": [1, 2],
            "point": [4.0, 4.0],
            "truth": [2.5, 4.0],
            "lo": [2.0, 2.0],
            "hi": [5.0, 5.0],
        }
    )
    summary = study.summarize(data).set_index("method")
    assert summary.at["basic", "paired_change"] == -0.5
    assert summary.at["basic", "paired_se"] == pytest.approx(0.5)


def test_control_replay(study):
    rows = study.trial((41000, 250, 199))
    assert rows == study.trial((41000, 250, 199))
    assert len(rows) == 4 and all(r[-2] <= r[-1] for r in rows)
