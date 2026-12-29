# Decisions
Audit returns named unsupported pairs for inspection. Estimation must raise NoOverlapError. An overlap warning below 60 observations is configurable and separate from identification. Entirely empty rows count in audits and contribute no likelihood. Use periodic decimal returns and preserve observed zeros.
PyPI JSON lookup returned HTTP 404. Registration and trademark availability remain unresolved. BSD 3-Clause holder confirmed by owner.
Open questions include block length for staggered starts, residual donor sufficiency and ES undercoverage.

The initial default EM stopping rule gave maximum absolute differences of 3.09e-6 for means and 3.26e-6 for covariance in percentage units on ten staggered panels. We retained the 1e-6 acceptance criterion and tightened internal stopping. Reproduce with benchmarks/agreement.py. Further testing is needed for low overlap and extreme scales.

Distribution is owner-managed. GitHub CI checks local builds only. PyPI and TestPyPI registration and uploads are reserved for the owner. No publishing workflows.

Retain unadjusted joint residual recycling. Fixed and estimated scale adjustments missed the coverage gate. The fixed approach increased Gaussian ES bias. Keep both in benchmarks only.
