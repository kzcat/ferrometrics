"""anova_lm type III and robust (hc0-hc3) type II/III reference values.

Type III depends on the contrast coding, so each design is built twice with patsy:
Treatment (the default) and Sum coding. The design matrix and term column groups
are stored so the Rust side does not need a formula parser.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

ROBUST = ("hc0", "hc1", "hc2", "hc3")


def nan_to_none(v):
    v = float(v)
    return None if np.isnan(v) else v


def table_to_rows(table, names):
    return [
        {
            "name": n,
            "df": float(table.loc[n, "df"]),
            "sum_sq": float(table.loc[n, "sum_sq"]),
            "f": nan_to_none(table.loc[n, "F"]),
            "pvalue": nan_to_none(table.loc[n, "PR(>F)"]),
        }
        for n in names
    ]


def anova_case(name, formula, data):
    res = smf.ols(formula, data).fit()
    di = res.model.data.design_info
    terms = []
    intercept = None
    for t in di.terms:
        sl = di.slice(t)
        entry = {
            "name": t.name(),
            "columns": list(range(sl.start, sl.stop)),
            "factors": [f.name() for f in t.factors],
        }
        if t.name() == "Intercept":
            intercept = entry
        else:
            terms.append(entry)
    names = [t["name"] for t in terms] + ["Residual"]
    names3 = (["Intercept"] if intercept else []) + names
    out = {
        "formula": formula,
        "y": np.asarray(res.model.endog, float).tolist(),
        "x": np.asarray(res.model.exog, float).tolist(),
        "terms": terms,
        "intercept": intercept,
        "typ3": table_to_rows(anova_lm(res, typ=3), names3),
    }
    for r in ROBUST:
        out[f"typ2_{r}"] = table_to_rows(anova_lm(res, typ=2, robust=r), names)
        out[f"typ3_{r}"] = table_to_rows(anova_lm(res, typ=3, robust=r), names3)
    return name, out


def cases():
    rng = np.random.default_rng(21)
    n = 150
    df = pd.DataFrame(
        {
            "A": rng.choice(["a1", "a2", "a3"], size=n, p=[0.5, 0.3, 0.2]),
            "B": rng.choice(["b1", "b2"], size=n, p=[0.7, 0.3]),
            "x": rng.normal(size=n),
        }
    )
    eff = df["A"].map({"a1": 0.0, "a2": 1.0, "a3": -0.5}) + df["B"].map({"b1": 0.0, "b2": 0.8})
    sd = 0.5 + 0.5 * np.abs(df["x"])  # heteroskedastic, so robust results differ
    df["y"] = eff + 0.5 * df["x"] + 0.7 * (df["A"] == "a2") * (df["B"] == "b2") + rng.normal(size=n) * sd

    for coding, c in (("treatment", "C({})"), ("sum", "C({}, Sum)")):
        a, b = c.format("A"), c.format("B")
        yield anova_case(f"stats_anova3_{coding}_additive", f"y ~ {a} + {b} + x", df)
        yield anova_case(f"stats_anova3_{coding}_interaction", f"y ~ {a} * {b} + x", df)
    # no covariate, unbalanced, three-way-ish interaction structure
    yield anova_case("stats_anova3_sum_unbalanced", "y ~ C(A, Sum) * C(B, Sum)", df.iloc[:83])
