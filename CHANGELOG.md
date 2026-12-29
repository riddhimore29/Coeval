# Unreleased

Defined the numerical contract and release gates.
Added panel audit, seeded Gaussian data, typed exceptions, build metadata and CI.

Added Gaussian EM with likelihood history and independent monotone regression. Added a reproducible agreement experiment.
Added joint residual draws with donor and rank checks.
Added daily volatility, empirical VaR and ES, simulation precision diagnostics and batch portfolios.
Added experimental stationary refit intervals with explicit failure counts. Pilot coverage missed the acceptance gate.
Added complete-case, pairwise and explicit zero comparisons with validity checks and undefined tail diagnostics.
Added 400-panel refit coverage and complete-data tail controls. ES remains experimental. Distribution stays owner-managed.
Reduced repeated overlap lookups and conditional support checks. Retained pre- and post-change benchmark results.
Added local MkDocs guide, validation tables, API reference and executable examples. CI builds documentation without deployment.
Added observed portfolio day counts and tie-aware imputed ES tail weight. Corrected the quantile boundary for positive confidence levels rounding to full tail mass.
Compared three ES interval constructions across history lengths, including 39,800 additional staggered refits. No change to production intervals.
CI supersedes older runs on the same ref and avoids duplicate Dependabot push jobs. The full matrix remains enabled.
Report VaR and ES precision separately for point estimates and refits. Format interval bounds in daily percentage units and use decimal arithmetic at the ten-donor-tail-day warning boundary.
Recorded paired heavy-tail refit studies and independent studentized ES experiments. Public interval defaults unchanged.
Added a research-only paired residual-scale study with Gaussian and heavy-tailed controls, public API parity checks and a 160-draw sensitivity check. Production estimates unchanged.
Added joint_gap_days and joint_gap_tail_share to daily and batch risk results for portfolios with multiple incomplete holdings.
Added paired Gaussian and Student-t validation of joint residual dependence for shared, staggered and irregular gaps. Included the zero-correlation cases where the control had lower mean error.
Added experimental batch portfolio intervals. Portfolio rows reuse fitted bootstrap samples and retain independent precision and failure diagnostics.
Measured marginal interval coverage for two incomplete holdings across three masks. Documented failed ES calibration and paired draw-budget sensitivity.
Report complete row and distinct donor date ranges across every bootstrap attempt. Corrected rounding at exactly ten expected replicates per interval tail.
