# Numerical contract for 0.1
Audit counts shared observations via M transpose times M for integer presence mask M. Check against hand counts.
For Gaussian EM initialize with observed marginal means and diagonal ML variances. Group by observed indices O. Solve S_OO B = S_OH. Missing conditional mean is mu_H + B.T (x_O - mu_O), covariance C = S_HH - S_HO B. Average completed means, then average centered outer products plus padded C. Divide by informative row count n, never n-1. Check observed marginal log likelihood for decreases and stop at relative change below 1e-6. Reject singularity. Compare complete data with NumPy ddof=0.
Independently regress each shorter series on longer ones with intercept over its suffix. Propagate means and covariance using slopes and add residual SSE divided by suffix length to variance. Require full rank and agreement within 1e-6.
For completion add whole overlap residual vectors. Test skew, tails and unchanged observed cells. Stable relationships and ignorable gaps may fail after delistings or regime shifts.
Use unnormalized aligned weights w. Daily volatility is sqrt(w.T S w). For loss -Rw use inverse empirical CDF and average worst n(1-alpha) losses with fractional boundary weight, including ties. Average across 20 panels then adapt to 1% Monte Carlo error. Check normal and t references.
Resample incomplete rows with masks in stationary blocks, refit and redraw each replicate. Record failures. Require 87–93% coverage per setting at nominal 90% with Monte Carlo uncertainty. Blueprint ES coverage was 82.5%, so treat as experimental. Fixed parameters cannot support Rubin missing-information claims.
Compare deletion and explicit zero baseline to NumPy. Pairwise overlaps may yield indefinite covariance and no joint tails.

## Implemented safeguards
EM computes the Euclidean mean step relative to the larger of mean norm and root total variance. Covariance steps use relative Frobenius norm. Require both below 0.01 times tol (default tol 1e-6) as a conservative margin because steps may be much smaller than remaining error. This is not a bound on distance to the optimum. Complete data need one direct update. Likelihood decreases above 1e-10 times max(1, absolute prior likelihood) fail. Condition numbers above 1e10 trigger warnings. Numerical singularity raises an error.
Require more informative rows than assets and at least three rows for each pair. For each nonempty pattern require more joint rows than variables in the observed set augmented by each individual missing asset. This conservative screen can reject estimable sparse panels. Passing it does not guarantee a unique optimum.

## Residual donors
fit.complete(seed=7).panels contains 20 hypothetical paths by default. For each day sample one complete donor with replacement and add its whole residual vector to the conditional mean. A fully blank day becomes a whole donor row. Require max(p+1, min_donors) complete days (default min_donors 20) and full centered residual rank. This is a safeguard, not evidence of adequate tail support. Parameters are fixed. Independent draws lose clustering and cannot establish multi-day risk.

## Daily risk
Use fit.risk with a dictionary or Series, or fit.risk_batch with portfolios in rows. Include every asset. Short positions and leverage are allowed without normalization. Drop entirely blank dates for risk. Daily volatility uses fitted covariance. Annualized volatility alone supports square-root scaling under uncorrelated constant variance.
Sort losses ascending. For m=n(1-alpha), k=floor(m), VaR is observation n-k (one-based). ES sums the largest k plus (m-k) times VaR and divides by m. Ties carry fractional mass. Average VaR and ES separately over completed panels. Complete data require one evaluation. Otherwise double draws from 20 to at most 1000 until each standard error across draws falls below max(1e-8, 1% of absolute estimate). This measures simulation noise conditional on the data, not sampling uncertainty.

## Experimental intervals
Set interval=0.90, replicates=500, block="auto" in fit.risk. Every replicate samples circular runs from the original rows, including masks. Restart probability is 1/L with L the expected block length. Auto uses rounded cube root of row count, a heuristic, not a fitted optimum. For monotone regression only, reorder sampled rows by observed count after sampling to restore nested suffixes. Refit with original tolerances. Recycle residuals afresh with independent seeds and recompute risk.
Use equal-tailed linear empirical percentiles across valid replicates. Report failures and precision misses. Withhold bounds if fewer than 90% succeed or fewer than two remain. This operational threshold does not correct selection bias. Staggered starts violate stationarity of the joint process. All intervals are experimental, especially ES.

## Comparisons
All baselines use ML divisors. Pairwise means and cross-products use the same pair intersection. Missing covariance or a minimum eigenvalue below minus 1e-12 times the largest eigenvalue invalidates the matrix. No eigenvalue repair is performed. Pairwise tails are undefined even if covariance is valid.
