"""ttest_ind and ztest reference values."""
import numpy as np
from statsmodels.stats.weightstats import ttest_ind, ztest


def cases():
    rng = np.random.default_rng(21)
    x1 = rng.normal(0.3, 1.0, size=40)
    x2 = rng.normal(0.0, 2.0, size=65)
    out = {"x1": x1.tolist(), "x2": x2.tolist(), "ttest": [], "ztest": []}
    for usevar in ["pooled", "unequal"]:
        for alt in ["two-sided", "larger", "smaller"]:
            for value in [0.0, 0.25]:
                t, p, df = ttest_ind(x1, x2, alternative=alt, usevar=usevar, value=value)
                out["ttest"].append(
                    {"usevar": usevar, "alternative": alt, "value": value,
                     "statistic": float(t), "pvalue": float(p), "df": float(df)}
                )
                z, pz = ztest(x1, x2, value=value, alternative=alt, usevar=usevar)
                out["ztest"].append(
                    {"x2": True, "usevar": usevar, "alternative": alt, "value": value,
                     "ddof": 1.0, "statistic": float(z), "pvalue": float(pz)}
                )
    for alt in ["two-sided", "larger", "smaller"]:
        for ddof in [1.0, 0.0]:
            z, pz = ztest(x1, value=0.1, alternative=alt, ddof=ddof)
            out["ztest"].append(
                {"x2": False, "usevar": "pooled", "alternative": alt, "value": 0.1,
                 "ddof": ddof, "statistic": float(z), "pvalue": float(pz)}
            )
    yield "stats_weightstats", out
