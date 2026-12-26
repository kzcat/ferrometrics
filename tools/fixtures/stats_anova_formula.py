"""anova_lm of a formula model: the terms come from `res.model.data.design_info`.

`sm.stats.anova_lm(res, typ=...)` on `smf.ols` / `smf.wls` fits, types I, II and III,
with and without `robust="hc0".."hc3"`. Each case stores the data and the formula, so the
Rust side fits the same model with `ferrometrics::formula`, plus the term names and factor
names patsy reports (`design_info.terms`, `Term.factors`) and every table.

Cases cover categorical terms and interactions (two-way, three-way, numeric x categorical),
treatment and sum coding, a model without an intercept, an unbalanced design, WLS, and a
result fitted with `cov_type="HC1"` (statsmodels' type II and III use `res.cov_params()`
when `robust` is not given, so the fitted covariance decides).

Writes: stats_anova_formula_*.json. See tools/gen_fixtures.py.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from fixtures.formula_design import frame_json

ROBUST = ("hc0", "hc1", "hc2", "hc3")


def nan_to_none(v):
    v = float(v)
    return None if np.isnan(v) else v


def rows(table):
    """Rows of an anova_lm table, in order, with NaN as null."""
    return [
        {
            "name": str(n),
            "df": float(table.loc[n, "df"]),
            "sum_sq": float(table.loc[n, "sum_sq"]),
            "f": nan_to_none(table.loc[n, "F"]),
            "pvalue": nan_to_none(table.loc[n, "PR(>F)"]),
        }
        for n in table.index
    ]


def anova_case(formula, df, weights=None, cov_type=None):
    if weights is None:
        model = smf.ols(formula, df)
    else:
        model = smf.wls(formula, df, weights=weights)
    res = model.fit() if cov_type is None else model.fit(cov_type=cov_type)
    di = res.model.data.design_info
    out = {
        "formula": formula,
        "data": frame_json(df),
        "weights": None if weights is None else [float(w) for w in weights],
        "cov_type": cov_type,
        "term_names": list(di.term_names),
        "term_factors": [[f.name() for f in t.factors] for t in di.terms],
        "typ1": rows(anova_lm(res, typ=1)),
        "typ2": rows(anova_lm(res, typ=2)),
        "typ3": rows(anova_lm(res, typ=3)),
    }
    for r in ROBUST:
        out[f"typ2_{r}"] = rows(anova_lm(res, typ=2, robust=r))
        out[f"typ3_{r}"] = rows(anova_lm(res, typ=3, robust=r))
    return out


def data(n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "A": rng.choice(["a1", "a2", "a3"], size=n, p=[0.5, 0.3, 0.2]),
            "B": rng.choice(["b1", "b2"], size=n, p=[0.7, 0.3]),
            "D": rng.choice(["d1", "d2", "d3"], size=n),
            "x": rng.normal(size=n),
        }
    )
    eff = df["A"].map({"a1": 0.0, "a2": 1.0, "a3": -0.5}) + df["B"].map({"b1": 0.0, "b2": 0.8})
    eff = eff + df["D"].map({"d1": 0.0, "d2": 0.3, "d3": -0.4})
    sd = 0.5 + 0.5 * np.abs(df["x"])  # heteroskedastic, so robust results differ
    df["y"] = (
        eff
        + 0.5 * df["x"]
        + 0.7 * (df["A"] == "a2") * (df["B"] == "b2")
        + 0.4 * df["x"] * (df["A"] == "a3")
        + rng.normal(size=n) * sd
    )
    return df


def cases():
    df = data(240, 20261226)
    sub = df.iloc[:97]  # unbalanced cells
    w = np.random.default_rng(7).uniform(0.5, 3.0, size=len(df))

    yield "stats_anova_formula_additive", anova_case("y ~ C(A) + C(B) + x", df)
    yield "stats_anova_formula_interaction", anova_case("y ~ C(A) * C(B) + x", df)
    # Sum coding: the type III tests of main effects are meaningful.
    yield "stats_anova_formula_sum_unbalanced", anova_case("y ~ C(A, Sum) * C(B, Sum)", sub)
    # Numeric x categorical: patsy puts `x` and `x:C(A, Sum)` after the categorical terms.
    yield "stats_anova_formula_numeric_interaction", anova_case(
        "y ~ x * C(A, Sum) + C(B, Sum)", df
    )
    yield "stats_anova_formula_three_way", anova_case("y ~ C(A, Sum) * C(B, Sum) * C(D, Sum)", df)
    # Terms written in a different order, with a `:`-only interaction (no main effects).
    yield "stats_anova_formula_order", anova_case("y ~ x + C(B):C(A) + C(A) + C(B)", df)
    # No intercept: no Intercept row in type III, and the first factor is coded in full.
    yield "stats_anova_formula_no_intercept", anova_case("y ~ 0 + C(B) + x", df)
    yield "stats_anova_formula_wls", anova_case("y ~ C(A, Sum) * C(B, Sum) + x", df, weights=w)
    yield "stats_anova_formula_fit_hc1", anova_case("y ~ C(A) + C(B) + x", df, cov_type="HC1")
