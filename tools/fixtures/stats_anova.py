"""anova_lm (type I and II) reference values for formula-built OLS fits."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm


def table_to_rows(table, names):
    return [
        {
            "name": n,
            "df": float(table.loc[n, "df"]),
            "sum_sq": float(table.loc[n, "sum_sq"]),
            "f": None if n == "Residual" else float(table.loc[n, "F"]),
            "pvalue": None if n == "Residual" else float(table.loc[n, "PR(>F)"]),
        }
        for n in names
    ]


def anova_case(name, formula, data):
    res = smf.ols(formula, data).fit()
    di = res.model.data.design_info
    terms = []
    for t in di.terms:
        if t.name() == "Intercept":
            continue
        sl = di.slice(t)
        terms.append(
            {
                "name": t.name(),
                "columns": list(range(sl.start, sl.stop)),
                "factors": [f.name() for f in t.factors],
            }
        )
    names = [t["name"] for t in terms] + ["Residual"]
    out = {
        "formula": formula,
        "y": np.asarray(res.model.endog, float).tolist(),
        "x": np.asarray(res.model.exog, float).tolist(),
        "terms": terms,
        "typ1": table_to_rows(anova_lm(res, typ=1), names),
        "typ2": table_to_rows(anova_lm(res, typ=2), names),
    }
    return name, out


def cases():
    rng = np.random.default_rng(8)
    n = 120
    df = pd.DataFrame(
        {
            "A": rng.choice(["a1", "a2", "a3"], size=n),
            "B": rng.choice(["b1", "b2"], size=n),
            "x": rng.normal(size=n),
        }
    )
    eff = df["A"].map({"a1": 0.0, "a2": 1.0, "a3": -0.5}) + df["B"].map({"b1": 0.0, "b2": 0.8})
    df["y"] = eff + 0.5 * df["x"] + 0.7 * (df["A"] == "a2") * (df["B"] == "b2") + rng.normal(size=n)
    yield anova_case("stats_anova_additive", "y ~ C(A) + C(B) + x", df)
    yield anova_case("stats_anova_interaction", "y ~ C(A) * C(B) + x", df)
    # unbalanced two-way, no covariate
    yield anova_case("stats_anova_unbalanced", "y ~ C(A) + C(B) + C(A):C(B)", df.iloc[:97])
