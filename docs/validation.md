# Validation results

## Are the intervals reliable?

**The 90% ES interval missed the acceptance target.** Keep all interval outputs experimental. The largest imbalance was in ES. In 61 trials the entire interval fell below the true value. In six trials it fell above. The estimate itself averaged 0.91% below true ES. Frequent misses on one side warrant investigating the bootstrap distribution as well as point bias.

| Measure | Covered / 400 | Coverage | Exact 95% binomial interval | Too low | Too high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Daily volatility | 339 | 84.75% | 80.85–88.13% | 38 | 23 |
| VaR | 353 | 88.25% | 84.68–91.24% | 36 | 11 |
| ES | 333 | 83.25% | 79.22–86.78% | 61 | 6 |

Each trial generated 500 independent Gaussian days for three assets and hid the first 250 days of New. The portfolio holds only New. At 97.5%, the exact Gaussian targets are approximately 1.5620% volatility, 3.0616% VaR and 3.6518% ES. Seeds 7000–7399 are separate from the initial pilot.

Each of 199 replicates per trial resampled the original panel with its masks, refitted monotone regression, completed gaps again and computed one-day risk. Expected block length was eight. All 79,600 refits succeeded. We retained 207 replicates that missed the precision threshold at 80 draws. The cap differs from the library default of 1,000. Only VaR's point coverage landed within 87–93%. Its uncertainty range extends outside the gate. Fixed inception dates also violate joint stationarity of values and masks.

## What happens without missing data?

These separate controls bypass fitting and completion. Each case uses 1,000 simulated histories of 250 complete losses, 199 resamples, 97.5% ES and the same nominal 90% interval. With only 6.25 effective tail observations, repeating observed days cannot supply much information about rare losses. The results show that gaps alone cannot explain the coverage problem.

| Loss distribution | Raw, block 1 | Raw, block 6 | Raw, block 15 | Smoothed, block 6 |
| --- | ---: | ---: | ---: | ---: |
| Normal | 77.6% | 77.6% | 75.8% | 86.0% |
| Student-t, 5 df | 71.9% | 70.2% | 69.2% | 69.5% |
| Clustered volatility | 73.5% | 73.0% | 72.2% | 73.0% |
| One structural break | 79.9% | 78.9% | 79.7% | 79.8% |

The same histories, restart uniforms and donor anchors were used for each block setting within a trial. Smoothing adds independent Gaussian noise with standard deviation h times sample volatility and divides the centered result by sqrt(1+h²), with h = 250^(-1/5). Its ES intervals improved for normal data and deteriorated for Student-t at every tested length. The experimental code stays outside the library.

Student-t losses have unit variance. Clustered Gaussian scale switches between 0.5 and 1.5 with probability 0.05 per day, starting in either state with equal probability. The break case changes scale halfway through. Both targets are the equally weighted marginal mixture ES, not a forecast of next-day conditional risk. Tail controls use seeds 23000–23999.

## Reproduce

From an installed checkout, run the commands below with new output filenames. Trial-level estimates, bounds, failures and aggregate controls with exact binomial intervals are in the repository under `benchmarks/results`. All data are synthetic. Recreate the original complete panels from the recorded seeds.

```sh
python benchmarks/refit_study.py --out refit-local.csv
python benchmarks/tail_controls.py --out controls-local.csv
python benchmarks/scaling.py --sizes 10 20 50 100 200 500 --out scaling-local.csv
```

For comparability set OPENBLAS_NUM_THREADS to 1. The controls use a vectorized reference implementation, checked against scalar tail integration. The refit study uses the public library. Do not pool these experiments or infer performance on live markets.

## Scaling measurements

A profile of the 100-asset fit showed repeated DataFrame lookups in the overlap audit. The revised implementation finds short pairs in the upper triangle and reuses the common observation mask across responses. These changes leave covariance estimation unchanged.

| 500 assets | Before, seconds | After, seconds | After, peak traced MiB | Relative covariance error | Equal-weight volatility error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Drop | 0.051 | 0.034 | 11.46 | 7.58% | −1.76% |
| Zero | 0.097 | 0.056 | 20.99 | 44.83% | −22.22% |
| Monotone | 58.07 | 26.08 | 34.59 | 6.89% | −1.35% |
| EM | 34.87 | 17.52 | 72.88 | 6.89% | −1.35% |

Each synthetic panel has 2,500 Gaussian days and hides the first half for half the assets. The known covariance is a one-factor outer product plus diagonal noise. Compare relative Frobenius error and signed equal-weight volatility error against that truth. Seed 171, one timed run per method and size on Windows 11 with Python 3.13.3. Memory tracing includes Python-tracked allocations and adds overhead. It does not measure total process memory. Drop and zero use direct NumPy estimates. Library fits include auditing. Even baseline timings changed, so these observations do not isolate causal speedup.

The two CSVs scaling.csv (commit a2b579e) and optimized.csv agree on both accuracy metrics to stored precision for all 24 rows. At 200 assets deletion had smaller absolute volatility error than EM (0.53% versus 1.00%). This single realization cannot establish estimator superiority.
