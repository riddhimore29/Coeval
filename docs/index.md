# One-day risk with unequal return histories

An ETF launches midway through a 500-day sample. Dropping incomplete days loses the older fund's first 250 returns. Coeval uses the shared history to estimate how the funds move together and retains the older observations when estimating covariance.

!!! warning "Development version"
    The model assumes relationships remain stable. A young fund may have behaved differently during an earlier crisis. Experimental intervals missed their coverage targets in simulation. Read the [validation results](validation.md) before interpreting any bounds.

## Run the example

From the repository checkout, install with `python -m pip install .` on Python 3.11 or later.

```python
import coeval

data = coeval.synthetic(seed=7)
returns = data.returns
weights = {"Old": 0.6, "New": 0.4, "Fund": 0.0}
audit = coeval.audit(returns)
print(audit.overlap)
fit = coeval.fit(returns)
risk = fit.risk(weights, seed=7)
print(risk.summary())
```

The overlap diagonal counts valid days. Old and New share 250 days. Only 231 days include all three assets. Those complete days supply the residuals used for joint completion. At 97.5% confidence this amounts to fewer than six expected donor observations in the tail.

Read the [user guide](guide.md) for choosing an estimator and checking unsupported results.
