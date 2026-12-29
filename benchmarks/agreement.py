"""Run after installing this checkout. Errors use percentage points and their squares."""

import platform

import numpy as np
import pandas as pd

import coeval

print(
    platform.platform(),
    platform.machine(),
    platform.python_version(),
    np.__version__,
    pd.__version__,
    coeval.__version__,
)
errors = []
for seed in range(10):
    x = coeval.synthetic(seed=seed, gaps=False).returns[["New", "Old", "Fund"]] * 100
    x.iloc[:110, 2] = np.nan
    f = coeval.fit(x)
    g = coeval.fit(x, "monotone")
    errors.append(
        [
            np.max(abs(f.mean - g.mean)),
            np.max(abs(f.covariance - g.covariance).to_numpy()),
        ]
    )
print("Maximum absolute mean and covariance errors", np.max(errors, axis=0))
if np.max(errors) > 1e-6:
    raise SystemExit("Independent agreement gate failed")
