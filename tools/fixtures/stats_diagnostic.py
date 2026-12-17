"""Heteroskedasticity test reference values (het_breuschpagan, het_white)."""
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, het_white


def het_case(name, y, X):
    res = sm.OLS(y, X).fit()
    out = {
        "resid": np.asarray(res.resid, float).tolist(),
        "exog": np.asarray(X, float).tolist(),
    }
    for label, fn in [
        ("bp_robust", lambda: het_breuschpagan(res.resid, X, robust=True)),
        ("bp_classic", lambda: het_breuschpagan(res.resid, X, robust=False)),
        ("white", lambda: het_white(res.resid, X)),
    ]:
        lm, lm_p, f, f_p = fn()
        out[label] = {"lm": lm, "lm_pvalue": lm_p, "fvalue": f, "f_pvalue": f_p}
    return name, out


def cases():
    d = sm.datasets.longley.load_pandas()
    yield het_case("stats_het_longley", d.endog, sm.add_constant(d.exog.iloc[:, :2]))
    rng = np.random.default_rng(11)
    n = 300
    X = rng.normal(size=(n, 2))
    sd = np.exp(0.6 * X[:, 0])
    y = 1.0 + X @ np.array([0.7, -1.2]) + sd * rng.normal(size=n)
    yield het_case("stats_het_synthetic", y, sm.add_constant(X))
