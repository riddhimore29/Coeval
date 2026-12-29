import coeval

sample = coeval.synthetic(seed=7)
report = coeval.audit(sample.returns)
print(report.assets)
print(report.overlap)
print(report.warnings, report.errors)
print(coeval.fit(sample.returns).covariance)
