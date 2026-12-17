# /// script
# requires-python = ">=3.10"
# dependencies = ["statsmodels==0.14.*", "numpy", "pandas"]
# ///
"""Generate reference values from Python statsmodels for the Rust tests.

Run: uv run tools/gen_fixtures.py
"""
import json
from pathlib import Path

import numpy as np
import statsmodels
import statsmodels.api as sm

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def ols_case(name, y, X):
    res = sm.OLS(y, X).fit()
    lo, hi = np.asarray(res.conf_int(0.05)).T
    return name, {
        "statsmodels_version": statsmodels.__version__,
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        "params": np.asarray(res.params).tolist(),
        "bse": np.asarray(res.bse).tolist(),
        "tvalues": np.asarray(res.tvalues).tolist(),
        "pvalues": np.asarray(res.pvalues).tolist(),
        "conf_int_lower": lo.tolist(),
        "conf_int_upper": hi.tolist(),
        "rsquared": res.rsquared,
        "rsquared_adj": res.rsquared_adj,
        "fvalue": res.fvalue,
        "f_pvalue": res.f_pvalue,
        "llf": res.llf,
        "aic": res.aic,
        "bic": res.bic,
        "ssr": res.ssr,
        "scale": res.scale,
        "df_model": res.df_model,
        "df_resid": res.df_resid,
        "nobs": res.nobs,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    d = sm.datasets.longley.load_pandas()
    cases.append(ols_case("longley_ols", d.endog, sm.add_constant(d.exog)))
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = 1.5 + X @ np.array([0.5, -2.0, 0.0]) + rng.normal(size=200)
    cases.append(ols_case("synthetic_ols", y, sm.add_constant(X)))
    cases.append(ols_case("synthetic_ols_noconst", y, X))
    for name, data in cases:
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")
        print("wrote", name)


if __name__ == "__main__":
    main()
