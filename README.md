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
fit = coeval.fit(sample.returns)
print(fit.covariance)
risk = fit.risk({"Old": 0.6, "New": 0.4, "Fund": 0.0}, seed=7)
print(risk.summary())
```

The example has 500 rows and 250 shared Old/New observations. Use a DataFrame with unique string assets and dated rows, or a two-dimensional array with names supplied explicitly. Use NaN for gaps. The overlap diagonal counts each asset's history. Warnings flag fewer than 60 shared rows or five consecutive zeros by default. Check calendars and delistings before interpreting gaps. Positive overlap alone cannot establish stable relationships.

See the [numerical contract](docs/methodology/mathematical-specification.md) and [roadmap](docs/project/roadmap.md). One-day volatility, VaR and ES are available. Optional stationary bootstrap intervals are experimental. In a 40-panel pilot the nominal 90% ES interval covered only 31 times. See [study details](docs/project/development-status.md).
Use the default Gaussian EM fit for gaps or pass method="monotone" for leading gaps only. Both estimate daily covariance using the maximum likelihood denominator n. Check fit warnings and condition number. Fully missing days are excluded. Fits assume stable relationships and ignorable gaps. They cannot correct survivorship bias, look-ahead bias or reconstruct unseen crises.

Run python benchmarks/agreement.py after installation. On ten Gaussian panels with 500 rows and three assets, maximum absolute differences between default EM and sequential regression were 2.80e-8 percentage points for means and 2.83e-8 squared percentage points for covariance (rounded up). This checks implementation agreement, not predictive accuracy.

For development install `python -m pip install -e ".[dev]"` and run the checks in AGENTS.md and CI. Cite the repository and exact commit. BSD 3-Clause.

## Compare daily risk
Call coeval.compare with the same returns and weights. The default rows show complete cases, pairwise covariance and EM. Add "zero" explicitly to methods only to measure the effect of treating every gap as zero. Pairwise n_obs means minimum shared count. Undefined measures are NaN with explanations in warnings. Use fit.complete(seed=7).panels for hypothetical histories and fit.risk_batch for multiple portfolios. Intervals require explicit opt-in with interval=0.90. See the numerical contract for assumptions.

## Local documentation
Install with `python -m pip install ".[docs]"`, then run `python -m mkdocs build --strict`. Read the [user guide](docs/guide.md) and [validation studies](docs/validation.md). In 400 additional staggered Gaussian panels, nominal 90% ES intervals covered 83.25%. Intervals remain experimental.

**Heavy-tail limitation.** With 250 observed days in 500-day Student-t histories, the nominal 90% ES interval covered the true ES in 148 of 200 simulations (74%). Increasing the draw cap did not improve coverage. See the [stress tests](docs/validation.md#heavy-tail-stress-test-with-unequal-histories).

For portfolios with several incomplete holdings, inspect `risk.joint_gap_days` and `risk.joint_gap_tail_share`. See the [paired dependence experiment](docs/validation.md#what-happens-when-multiple-holdings-have-gaps) for the effect of preserving joint residuals.

Use `fit.risk_batch(weights_frame, interval=0.90, seed=7)` for shared bootstrap refits. Each row has separate marginal bounds. Across 12 two-holding settings, ES coverage ranged from 66.5% to 85.5% at nominal 90%. See [interval validation](docs/validation.md#interval-coverage-for-two-incomplete-holdings).
