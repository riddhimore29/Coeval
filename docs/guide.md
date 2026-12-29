# Working with gaps

## Prepare returns

Supply daily decimal returns in a DataFrame with unique string asset names, one row per date. A 1% gain is 0.01. Keep observed zeros. Use NaN for gaps. When starting with prices, use `prices.pct_change(fill_method=None)`. Check calendars and corporate actions separately.

Inspect `audit.errors` for missing assets, constants and unsupported pairs. Duplicate dates raise errors. A short overlap warning starts below 60 rows by default. Entirely blank days contribute no evidence for risk. Never treat a delisting as an ordinary holiday without investigating it.

## Choose a fit

Use EM for irregular gaps. Choose monotone for leading gaps only. Inspect condition number, warnings and likelihood history. Neither model corrects selection bias. In backtests, fit only on data available at each decision date.

```python
import coeval

data = coeval.synthetic(gaps=False)
fit = coeval.fit(data.returns, method="monotone")
draws = fit.complete(seed=7)
print(draws.donors, fit.condition_number)
print(coeval.compare(data.returns, {"Old": 0.6, "New": 0.4, "Fund": 0}, seed=7))
```

## Interpret output

Volatility uses the fitted covariance. VaR estimates a loss threshold. ES averages losses across the worst tail including fractional mass at the boundary. Weight labels must match all columns, including unheld assets. Leverage and shorts are retained. Batch input uses portfolios in rows.

The comparison defaults to complete cases, pairwise covariance and EM. Zero-filling requires an explicit request. Pairwise windows do not produce joint daily losses. Undefined values appear as NaN with warnings.

## Troubleshooting

- **No overlap** — Review paired dates and alignment. Unsupported covariances cannot be learned from the panel.
- **Too few donors** — A covariance fit may work while joint residual recycling fails. Inspect the number of complete days and consider a smaller economically meaningful universe.
- **Precision missed** — Increase max_draws to reduce simulation noise. More draws cannot supply new historical events.
- **Experimental intervals** — Request `interval=0.90` only for research. Check effective replicates, failures, precision misses and assumptions. Independent residual draws do not preserve volatility clustering.

## How much of the tail was inferred?

Read `risk.observed_portfolio_days` for the number of days when every asset with a nonzero weight was observed. This can exceed the joint donor count if an unheld asset has gaps.

`risk.imputed_tail_share` measures how much of the ES probability weight falls on days where any held or shorted asset needed completion. A value of 0.40 means 40% of the weight in the average tail came from such days. It does not measure the fraction of dollars lost, confidence in an estimate or the fraction of missing information.

For each draw, days above VaR receive a full day of weight. Days tied at VaR split the remaining fractional weight equally. Divide the inferred weight by the total tail mass and average over draws. Fully blank rows are excluded from daily risk.

## Read simulation precision separately for VaR and ES

For a point estimate, check `risk.var_precision_met` and `risk.es_precision_met`. Each compares the standard error across completion draws with the larger of 1% of the absolute estimate and 0.00000001. The combined flag requires both to pass.

With intervals, `risk.intervals.var_precision_misses` and `risk.intervals.es_precision_misses` count successful refits that missed the respective targets. A refit can miss both, so `precision_misses` counts their union. Failed refits have separate reasons in `failures`. Additional completion draws reduce Monte Carlo noise. They cannot supply new observed extreme losses or guarantee interval coverage.

## Check simultaneous gaps

A portfolio can have many fully observed days while its largest losses depend on several completed returns. Use these diagnostics together.

- `joint_gap_days` counts days when at least two assets with nonzero weights needed completion. A short position counts. An unheld asset does not. A day with three missing active returns counts once.
- `joint_gap_tail_share` is the fraction of ES probability weight on those days, averaged over completed panels. It is a subset of `imputed_tail_share`. Both allocate ties fractionally and exclude entirely blank rows. Neither measures the fraction of monetary losses caused by missing data.

```python
import coeval

returns = coeval.synthetic(seed=7).returns
weights = {"Old": 0, "New": 0.5, "Fund": -0.5}
risk = coeval.fit(returns).risk(weights, seed=9)
print(risk.joint_gap_days, risk.joint_gap_tail_share)
```

The same fields appear in batch results and in `risk.to_frame()`. When the tail depends on joint gaps, inspect whether complete donor days cover stress episodes relevant to the portfolio.

## Compare portfolios with shared refits

`fit.risk_batch` accepts the same interval, block and replicate settings as `fit.risk`. Pass one labelled portfolio per row. The model resamples the incomplete panel and refits once per replicate. All portfolios in a replicate use the same donor seed. Each can stop at a different draw count. Use a fixed seed to reproduce point estimates as well.

```python
import pandas as pd
import coeval

sample = coeval.synthetic(n=200, gaps=False)
fit = coeval.fit(sample.returns, method="monotone")
weights = pd.DataFrame(
    {"Old": [0.0, 0.0], "New": [0.5, 0.5], "Fund": [0.5, -0.5]},
    index=["long", "spread"],
)
table = fit.risk_batch(weights, interval=0.90, replicates=20, seed=7)
for label, row in table.iterrows():
    bounds = row["intervals"]
    print(label, row["es"], bounds["es"], bounds["effective"])
    print(row["warnings"])
```

Twenty replicates demonstrate the API only. The default is 500. Each interval applies to one measure and portfolio. Shared refits do not give simultaneous coverage across rows or an interval for their difference. A failed fit counts against every portfolio. A portfolio-specific failure affects only its own row. Inspect failures and precision misses before using the experimental bounds.

## How much donor history did the bootstrap use?

When requesting intervals, read `risk.intervals.complete_row_range` and `risk.intervals.distinct_donor_range`. The first pair gives the smallest and largest counts of complete rows among all requested resamples. The second counts distinct original row positions represented by those complete rows. Repeated copies of one date count once in the second range. Ranges include failed attempts, before fitting and before drawing residuals.

These are potential donors, not a count of donors selected by completion. Their count can vary because stationary resampling moves observations and masks together. A resample might contain many rows but very few distinct dates. The ranges do not measure statistical independence or replace the failure counts.
