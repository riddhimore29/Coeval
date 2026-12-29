# Coeval
Coeval audits periodic asset returns with unequal histories. A new fund can cut years from a complete-case sample. Check the shared history before choosing an estimator.

    Old   ●●●●●●
    New   ···●●●
    Fund  ●●·●●●

Dots mark missing observations. A measured zero counts as observed. Install from this checkout with `python -m pip install .` on Python 3.11+.

```python
import coeval

sample = coeval.synthetic(seed=7)
report = coeval.audit(sample.returns)
print(report.assets)
print(report.overlap)
print(report.warnings, report.errors)
```

The example has 500 rows and 250 shared Old/New observations. Use a DataFrame with unique string assets and dated rows, or a two-dimensional array with names supplied explicitly. Use NaN for gaps. The overlap diagonal counts each asset's history. Warnings flag fewer than 60 shared rows or five consecutive zeros by default. Check calendars and delistings before interpreting gaps. Positive overlap alone cannot establish stable relationships.

See the [numerical contract](docs/methodology/mathematical-specification.md) and [roadmap](docs/project/roadmap.md). Risk estimates and calibrated intervals remain pending. No performance benchmark has been validated.

For development install `python -m pip install -e ".[dev]"` and run the checks in AGENTS.md and CI. Cite the repository and exact commit. BSD 3-Clause.
