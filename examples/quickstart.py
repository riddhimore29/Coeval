import coeval

sample = coeval.synthetic(seed=7)
report = coeval.audit(sample.returns)
print(report.assets)
print(report.overlap)
print(report.warnings, report.errors)
print(coeval.fit(sample.returns).covariance)
fit = coeval.fit(sample.returns)
risk = fit.risk({"Old": 0.6, "New": 0.4, "Fund": 0.0}, seed=7)
print(risk.summary())
