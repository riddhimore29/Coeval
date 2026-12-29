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
## How history length affects ES coverage

In the longer Gaussian study, 175 of 200 nominal 90% ES intervals covered the true value. The exact 95% binomial range was 82.10–91.74%. The estimate reached the 87–93% gate in this setting, but 20 intervals still fell entirely below the target and five above it. The shorter history failed the gate. All intervals remain experimental.

| Staggered history | 500 days | 2,000 days |
| --- | ---: | ---: |
| Observed days for New | 250 | 1,000 |
| Expected observed tail days at 97.5% | 6.25 | 25 |
| Independent trials | 400 | 200 |
| Volatility coverage | 84.75% | 91.0% |
| VaR coverage | 88.25% | 89.5% |
| ES percentile coverage | 83.25% | 87.5% |
| ES basic coverage | 83.25% | 89.0% |
| ES log-basic coverage | 84.25% | 89.5% |

The longer trial used seeds 55000–55199, with 199 stationary resamples per panel and mean block length 13. All 39,800 refits succeeded and met the simulation precision target at or below 80 draws. The shorter study used independent seeds and block length eight. Length and block size changed together, so the comparison cannot isolate the effect of length alone.

For each panel, let L and U be the percentile endpoints and e the original ES estimate. The basic interval reflects the endpoints around e to give [2e − U, 2e − L]. For positive estimates and endpoints, the log-basic interval gives [e²/U, e²/L]. Both alternatives reuse exactly the same refits. The paired change is the average difference in coverage indicators. Its standard error uses the sample standard deviation of those differences divided by the square root of the trial count.

Log reflection reduced the share of intervals entirely below true ES from 15.25% to 10% in short histories, while the share above rose from 1.5% to 5.75%. Its net gain was 1 percentage point with a paired standard error of 1.66 points. In long histories the gain was 2 points with a standard error of 2 points. Neither result justifies changing the default.

### Complete-data controls by length

Each cell reports 90% percentile ES coverage for 1,000 trials, each with 199 resamples. Seeds 41000–41999 are combined with the sample length. Expected block lengths were 6, 10 and 14 days respectively. Cases share bootstrap indices within a trial. These simulations are separate from the earlier smoothing experiment.

| Loss process | 250 days | 1,000 days | 2,500 days |
| --- | ---: | ---: | ---: |
| Normal | 79.4% | 86.1% | 86.4% |
| Student-t, 5 df | 72.8% | 84.1% | 85.2% |
| Clustered volatility | 73.7% | 83.9% | 86.7% |
| Structural break | 79.2% | 89.3% | 92.3% |

Even with 2,500 complete days, Student-t coverage stayed below the gate for all three methods. The final column includes 62.5 effective tail observations. More history alone did not resolve the heavy-tail problem in these trials.

Run from the repository root with an installed checkout. The second command uses the two recorded staggered studies in benchmarks/results and generates the complete controls. The checked-in es_history.csv includes widths, miss direction, valid counts and exact binomial limits.

```sh
python benchmarks/refit_study.py --runs 200 --days 2000 --first-seed 55000 --reps 199 --blocks 13 --out long-local.csv
python -m benchmarks.es_history --out history-local.csv
```

## Heavy-tail stress test with unequal histories

Increasing the maximum completion draws from 80 to 1,000 eliminated all 3,544 simulation precision misses in 39,800 refits, yet exactly the same 52 ES intervals missed the population target. **ES coverage was 74% under both caps.** Precision conditional on a panel cannot establish calibration across panels.

| Default draw cap | Coverage | Exact 95% binomial range | Entirely below target | Entirely above target |
| --- | ---: | ---: | ---: | ---: |
| Volatility | 81.0% | 74.87–86.19% | 34 | 4 |
| VaR | 87.5% | 82.10–91.74% | 20 | 5 |
| ES | 74.0% | 67.34–79.93% | 51 | 1 |

Each of 200 panels uses 500 independent days with three assets. Multiply every asset on the same Gaussian day by a shared factor sqrt(3/U), where U is an independent chi-square draw with five degrees of freedom for each day. This gives a multivariate Student-t with five degrees of freedom and preserves the population covariance. Hide the first half of New and hold only that asset. Seeds 82000–82199 are fresh. Both runs use the same panels, 199 stationary resamples per panel, mean block eight, nominal 90% bounds, 97.5% tails and monotone regression. Zero refits failed under either cap. These are paired runs on 200 panels, not 400 independent observations.

At the default cap the average signed ES error relative to truth was −4.28%. Empirical ES on the corresponding complete panels averaged −1.64%. Inferred days accounted for 49.41% of estimated ES tail weight. A shared daily scale makes large residuals more likely during large observed moves. Unconditional residual recycling can break that link. This experiment does not isolate that mechanism from short tail histories or nonstationary masks.

## Studentized intervals on complete independent losses

The separate experiment below compares two methods on identical bootstrap samples. Each setting uses 1,000 complete histories with 199 independent-row resamples, seeds 91000–91999 combined with length, and a nominal 90% interval for 97.5% ES. Normal and Student-t losses have unit variance. Centered lognormal losses are exp(Z) minus exp(0.5) for a standard normal Z.

| Loss model | Days | Percentile | Studentized | Change in mean width |
| --- | ---: | ---: | ---: | ---: |
| Normal | 500 | 84.4% | 89.0% | +22% |
| Normal | 2,000 | 88.1% | 89.3% | +4% |
| Student-t, 5 df | 500 | 79.0% | 88.4% | +42% |
| Student-t, 5 df | 2,000 | 84.7% | 87.7% | +10% |
| Student-t, 3 df | 500 | 78.1% | 85.9% | +126% |
| Student-t, 3 df | 2,000 | 85.8% | 86.5% | +25% |
| Centered lognormal | 500 | 77.3% | 85.0% | +49% |
| Centered lognormal | 2,000 | 86.1% | 86.4% | +14% |

For independent losses the research code estimates the ES standard error from the sample standard deviation of positive excesses over empirical VaR, divided by 0.025 times the square root of n. Standardize each resampled ES deviation by its own standard error. Subtract the upper and lower pivot quantiles times the original standard error from the original ES to form the endpoints. Zero-error pivots are counted and excluded. Withhold studentized bounds when fewer than 90% remain or the original standard error is zero. No pivots were excluded in these trials.

For 500-day Student-t losses with five degrees of freedom the paired gain was 9.4 percentage points with standard error 1.11 points. The three-degree and lognormal settings missed the gate at both lengths. This reference standard error does not account for serial dependence, estimated missing returns or parameter refitting. Studentization remains research-only.

Reproduce from the repository root with the checkout installed. See benchmarks/results for heavy_refit.csv, heavy_refit_default.csv and studentized_es.csv. Use fresh paths for the refit outputs.

```sh
python -m benchmarks.heavy_refit --cap 80 --out heavy-local.csv
python -m benchmarks.heavy_refit --cap 1000 --out heavy-default-local.csv
python -m benchmarks.studentized_es --out studentized-local.csv
```
## Does conditioning residuals on market moves help?

**Keep the public estimator unchanged.** Adjusting residual size helped in one heavy-tail setting and hurt the Gaussian control. No method reached the 87–93% coverage gate in the main study. These are simulations of contemporaneous market moves. They do not test a time-series volatility forecast.

Each row below uses 300 synthetic panels and 199 stationary refits per panel. All three completion methods share donor indices, masks and refits. The portfolio holds only New. Half of its 500 returns are hidden. Each estimate averages 20 draws at a fixed budget. Compare methods within this study only. The seeds and draw rules differ from the earlier adaptive study.

| Loss process | Raw coverage | Fixed scale | Fitted scale | Fixed minus raw, paired SE |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 84.33% | 81.33% | 84.67% | −3.00 ± 2.77 pp |
| Student-t, 5 df | 66.67% | 78.00% | 71.67% | +11.33 ± 2.06 pp |
| Student-t, 3 df | 57.00% | 59.67% | 58.00% | +2.67 ± 1.63 pp |

The final column gives differences in percentage points plus or minus one standard error from paired coverage indicators. In the five-degree case, fixed scaling reduced mean relative ES bias from −4.15% to −1.42%. In the Gaussian control it moved bias from −0.76% to +5.34%. In the three-degree case it worsened bias from −8.89% to −9.64% even though coverage improved slightly. The fitted variant averaged weights of 0.08, 0.66 and 0.75 respectively. It did not reliably choose a correction that generalizes.

### Experiment design

Regress New on Old and Fund with an intercept over the observed suffix. Let D be the squared Mahalanobis distance of the two proxy returns using their full sample mean and ML covariance. For each missing day t, add the donor residual from day s multiplied by a(t)/a(s), where a(t) = sqrt(1 + w × (D(t) − 2)/5).

- Raw uses w = 0, equivalent to unscaled recycling.
- Fixed uses w = 1, giving a squared scale ratio of (3 + D(t))/(3 + D(s)). This is a deliberately favorable specification for the five-degree shared-scale model.
- Fitted regresses squared donor residuals on D with an intercept, then clips five times the slope divided by mean squared residual to [0, 1]. This bounded heuristic is exploratory. The regression can be sensitive to extremes.

The research kernel handles just this two-proxy design and re-estimates every coefficient and scale weight inside each refit. The raw branch is checked against the public monotone estimator with identical seeds, block length eight and a 20-draw cap. A held-out complete panel is used only for scoring. Mean absolute mask error compares ES with that full-panel empirical estimate. Coverage and signed relative bias use population ES instead.

Seeds 110000–110299 are fresh. Student-t trials use the same shared daily scale design as the earlier stress test. A 90% percentile interval is calculated for 97.5% ES. All 179,100 shared refits succeeded. Fixed-budget ES precision misses were retained and recorded. For example, 49,652 of 59,700 five-degree fixed-scale refits missed the 1% Monte Carlo target. This makes the draw-budget sensitivity check important.

### Draw-budget sensitivity

Reusing the first 100 seeds gives a paired sensitivity check, not additional independent trials. Each cell shows coverage at 20 draws followed by coverage at 160 draws on those same panels.

| Process | Raw | Fixed | Fitted |
| --- | ---: | ---: | ---: |
| Gaussian | 80% → 81% | 80% → 78% | 80% → 81% |
| Student-t, 5 df | 72% → 71% | 81% → 80% | 78% → 76% |
| Student-t, 3 df | 48% → 47% | 50% → 48% | 47% → 47% |

In the five-degree fixed case, ES precision misses fell from 16,385 to 131 of 19,900 refits while coverage stayed below target. More draws did not resolve the coverage problem. The three-degree subset is particularly noisy and has lower coverage than the full 300 trials. Do not extrapolate these figures to portfolios with multiple incomplete holdings.

The recorded files are benchmarks/results/conditional_scale.csv and conditional_scale_160.csv. Reproduce from the checkout root using new output paths. Each command prints coverage with exact binomial limits, paired differences, interval widths, errors and failure counts.

```sh
python -m benchmarks.conditional_scale --out scale-local.csv
python -m benchmarks.conditional_scale --runs 100 --draws 160 --out scale-160-local.csv
```

## What happens when multiple holdings have gaps?

Joint recycling reduced mean absolute ES error in all 24 tested settings with positive or negative residual correlation. The separate-draw control had slightly lower mean absolute error in all 12 zero-correlation settings. These results measure one-day point estimates. They do not validate interval coverage.

### Paired design

Each 600-day panel contains a fully observed market proxy and two holdings. Their market slopes are 0.6 and 0.8. The market and residuals have daily standard deviations of 1%. Residual correlations are −0.7, 0 or +0.7. We used Gaussian data and a five-degree Student-t model with a common daily scale. The complete histories and population covariance are retained or reproducible from seeds 125000–125199.

Each of the 200 seeds is reused across distributions, correlations and masks for paired comparisons. This gives 3,600 fits, not 3,600 independent seeds. All masks hide 600 cells. They differ in how those omissions overlap.

| Mask | A missing | B missing | Both missing | Complete donors | Fit |
| --- | ---: | ---: | ---: | ---: | --- |
| Shared launch | First 300 | First 300 | 300 | 300 | Monotone |
| Staggered launches | First 200 | First 400 | 200 | 200 | Monotone |
| Irregular | 300 | 300 | 200 | 200 | EM |

For irregular gaps we shuffled a fixed set of masks independently of returns. All fits use the public completion method with 40 draws and seed equal to the panel seed plus 500000. On doubly missing dates only, the control pairs A from one draw with B from the next draw in cyclic order. Each date retains exactly the same collection of values for each asset. This isolates the effect of pairing, while inducing dependence across control draws. Draw-level standard errors for that control are only descriptive. The reported paired standard errors use the 200 seeds within each setting.

### Portfolio errors

The long portfolio holds 50% of each asset. The spread holds +50% of A and −50% of B. Both assign zero to the market. For each seed, take the absolute relative difference between average completed 97.5% ES and empirical ES from the unmasked panel. Average those errors over seeds. The final column is the reduction in percentage points, with one paired standard error.

| Selected case | Portfolio | Joint | Separate | Reduction |
| --- | --- | ---: | ---: | ---: |
| Gaussian, shared, +0.7 | Spread | 4.26% | 57.92% | 53.66 ± 0.82 |
| Student-t, shared, +0.7 | Spread | 8.39% | 48.25% | 39.87 ± 1.23 |
| Student-t, staggered, +0.7 | Spread | 10.36% | 35.41% | 25.05 ± 1.25 |
| Student-t, irregular, +0.7 | Spread | 9.84% | 34.45% | 24.61 ± 1.28 |
| Gaussian, shared, −0.7 | Long | 2.72% | 15.16% | 12.44 ± 0.35 |
| Student-t, staggered, 0 | Spread | 9.32% | 8.42% | −0.90 ± 0.25 |

The largest differences occur when positions offset each other. Breaking the pairing removes some of that offset and can overstate spread risk. The signed bias against population ES is a separate calculation in the benchmark. For example, for the Gaussian shared-launch spread at +0.7, the joint estimate had −1.48% signed bias and the control had +56.14%.

### Check the dependence directly

Subtract the fitted conditional means given the market from both returns. For each panel we measure correlation across completed draws on doubly missing dates. We also count how often both residuals fall below the marginal population fifth-percentile thresholds. The held-out comparison uses actual hidden values with the same fitted means.

For Student-t panels at +0.7, averaging equally over the three masks gave residual correlations of 0.699 in held-out data, 0.698 in joint completions and −0.001 in the control. Simultaneous lower-tail frequencies were 2.40%, 2.37% and 0.26% respectively. Even at zero correlation, Student-t residuals can share extremes because of the common daily scale. Joint completion reproduced a 0.57% frequency versus 0.62% held out and 0.25% after re-pairing.

The fixed 40-draw budget missed the 1% ES simulation precision target for 158 long and 687 spread estimates out of 3,600 joint estimates each. All results remain included. Real-world delistings, changing relationships and multiple irregular calendars may behave differently.

Reproduce all 36 comparisons from an installed checkout. The command prints the table and writes per-panel results to a new file. The recorded data are in benchmarks/results/joint_gaps.csv.

```sh
python -m benchmarks.joint_gaps --out joint-local.csv
```

## Interval coverage for two incomplete holdings

**No ES setting reached the 87–93% acceptance range.** These marginal intervals remain experimental. In the weakest case, the Student-t long portfolio with irregular gaps, only 133 of 200 intervals covered population ES. Sixty-six were entirely below the truth and one was above. The exact 95% binomial interval for coverage was 59.5–73.0%.

| Distribution | Mask | Portfolio | Volatility | VaR | ES |
| --- | --- | --- | ---: | ---: | ---: |
| Normal | Shared | Long | 87.0% | 86.0% | 83.0% |
| Normal | Shared | Spread | 86.5% | 86.5% | 80.5% |
| Normal | Staggered | Long | 91.0% | 88.5% | 85.5% |
| Normal | Staggered | Spread | 86.5% | 88.0% | 77.0% |
| Normal | Irregular | Long | 83.5% | 87.5% | 82.5% |
| Normal | Irregular | Spread | 87.0% | 88.0% | 82.0% |
| Student-t | Shared | Long | 82.0% | 85.0% | 70.5% |
| Student-t | Shared | Spread | 80.0% | 87.5% | 70.0% |
| Student-t | Staggered | Long | 84.5% | 83.5% | 70.5% |
| Student-t | Staggered | Spread | 79.0% | 86.0% | 68.5% |
| Student-t | Irregular | Long | 76.0% | 87.0% | 66.5% |
| Student-t | Irregular | Spread | 87.0% | 85.0% | 70.5% |

Four volatility and six VaR settings met the point-coverage criterion. Neither measure passed across all settings. Comparing the long and spread columns reveals no universal ranking. For staggered Gaussian histories ES coverage was 8.5 points lower for the spread. For irregular Student-t histories it was 4 points higher.

### Design and numerical checks

Use the two-holding design above, with residual correlation +0.7 and five degrees of freedom for Student-t losses. Each 600-day mask hides exactly 600 cells. The long portfolio holds 50% in each young asset. The spread is long 50% A and short 50% B. Population volatility is computed from the known covariance. Multiplying it by standardized distribution quantiles and conditional tail means gives the exact one-day 97.5% VaR and ES targets.

Seeds 150000–150199 are reused across paired settings. Each of 1,200 masked panels supplies 199 stationary refits with mean block length eight, yielding 238,800 refits shared by both portfolios. Every refit resamples observed returns and masks together and recycles fresh joint residuals. We used 40 completion draws, with no adaptive extension. The nominal 90% bounds are the fifth and 95th percentiles. No refits were discarded. The study aborts on numerical failure.

The simulation uses the production monotone regression kernel for shared and staggered starts. Irregular panels use a specialized batched EM calculation from sufficient statistics for each missingness pattern. It includes conditional covariance and the same relative convergence threshold. It does not run the production likelihood guard on each iteration. Tests compare the fitted moments, both portfolios’ point estimates, interval endpoints and precision counts with the public API on short replays. This specialized simulation code is confined to benchmarks.

The two portfolios yield 477,600 replicate-level risk estimates. Of these, 80,629 missed the VaR simulation precision target and 48,857 missed the ES target. These counts can overlap. For ES, the missed-target rates across masks were 0.44% for normal long, 3.53% for normal spread, 9.66% for Student-t long and 27.29% for Student-t spread. All estimates were retained.

### Does a larger simulation budget fix coverage?

Repeat the first 50 Student-t seeds at 160 draws, holding masks and bootstrap seeds fixed. These 29,850 shared refits produced 59,700 portfolio-level evaluations. The number missing the ES precision target fell from 9,268 to 1,014. Of 300 paired intervals, 189 covered at both budgets, 109 missed at both, one gained coverage and one lost it. The aggregate count stayed at 190. The 300 outcomes are dependent across masks and portfolios and should not be treated as independent trials.

The study leaves ES intervals unsupported for calibrated use. More precise completion averages do not replace additional extreme observations. Shared and staggered inception dates also break the stationarity assumption behind resampling the missingness masks.

Run from the installed checkout with new output paths. See benchmarks/results/joint_interval_summary.csv for exact 95% binomial limits, miss directions, relative biases and widths. The companion files joint_intervals.csv and joint_intervals_160.csv retain per-trial results.

```sh
python -m benchmarks.joint_intervals --out paired-local.csv --summary paired-summary.csv
python -m benchmarks.joint_intervals --runs 50 --laws t5 --draws 160 --out sensitivity-local.csv
```
