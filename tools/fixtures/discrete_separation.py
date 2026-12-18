"""Logit / Probit on perfectly separated data: PerfectSeparationWarning reference.

statsmodels 0.14 does not raise on separation. It emits `PerfectSeparationWarning`
from a callback run after each Newton iteration and returns the last iterate.
"""
import warnings

import numpy as np
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning


def separation_case(name, model_cls, y, X):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = model_cls(y, X).fit(disp=0)
    warned = any(issubclass(w.category, PerfectSeparationWarning) for w in caught)
    return name, {
        "model": model_cls.__name__.lower(),
        "y": y.tolist(),
        "x": X.tolist(),
        "perfect_separation": bool(warned),
        "converged": bool(res.mle_retvals["converged"]),
        "iterations": int(res.mle_retvals["iterations"]),
        "params": np.asarray(res.params).tolist(),
    }


def cases():
    x = np.arange(1, 11, dtype=float)
    X = sm.add_constant(x)
    separated = (x > 5).astype(float)
    yield separation_case("logit_separated", sm.Logit, separated, X)
    yield separation_case("probit_separated", sm.Probit, separated, X)

    # Overlapping classes: no separation, normal convergence.
    rng = np.random.default_rng(11)
    z = rng.normal(size=60)
    p = 1 / (1 + np.exp(-(0.3 + 1.1 * z)))
    y = rng.binomial(1, p).astype(float)
    Xz = sm.add_constant(z)
    yield separation_case("logit_overlap", sm.Logit, y, Xz)
    yield separation_case("probit_overlap", sm.Probit, y, Xz)
