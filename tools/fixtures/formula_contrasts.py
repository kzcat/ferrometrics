"""Phase 7c formula features: C() contrasts and levels, stateful transforms, Q().

Reference values come from `patsy.dmatrices` / `patsy.dmatrix` (column names,
order, values) and `statsmodels.formula.api` (fitted parameters).

Writes: formula_contrast_design*.json (design matrices only, same layout as
formula_design_*.json) and formula_contrast_fit_*.json (fitted models).
See tools/gen_fixtures.py.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from fixtures.formula_design import design_case, fit_case, frame_json, synthetic, with_missing

F = sm.families


def contrast_data(n=48, seed=21):
    """Seeded data with 2-, 3-, 5- and 6-level factors and awkward column names."""
    df = synthetic(n=n, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    df["m"] = pd.Series(rng.choice([f"m{i}" for i in range(1, 6)], size=n), dtype=object)
    df["p"] = pd.Series(rng.choice([f"p{i}" for i in range(1, 7)], size=n), dtype=object)
    df["weird name"] = rng.normal(size=n)
    df["a.b"] = rng.uniform(1.0, 3.0, size=n)
    df["1abc"] = rng.normal(size=n)
    df["lvl"] = rng.integers(10, 14, size=n).astype(np.int64)
    # Make sure every level is present whatever the seed.
    for col, k in (("m", 5), ("p", 6)):
        df.loc[: k - 1, col] = [f"{col}{i}" for i in range(1, k + 1)]
    df.loc[:2, "g"] = ["low", "mid", "high"]
    df.loc[:1, "h"] = ["A", "B"]
    return df


# ---------------------------------------------------------------- contrasts

CONTRAST_FORMULAS = [
    # Treatment, with and without a reference level
    "y ~ C(g, Treatment)",
    "y ~ C(g, Treatment())",
    "y ~ C(g, Treatment(reference='mid'))",
    "y ~ C(g, Treatment('mid'))",
    'y ~ C(g, Treatment(reference="high"))',
    "y ~ C(g, Treatment(reference=1))",
    "y ~ C(g, Treatment(reference=-1))",
    "y ~ C(g, Treatment(reference=None))",
    "y ~ C(k, Treatment(2))",
    "y ~ C(k, Treatment(reference=3)) + x1",
    "y ~ C(lvl, Treatment(12))",
    "y ~ C(lvl, Treatment(1))",
    "y ~ C(g, contrast=Treatment('mid'))",
    "y ~ C(g, Treatment('mid')) - 1",
    "y ~ 0 + C(g, Treatment('mid'))",
    # Sum
    "y ~ C(g, Sum)",
    "y ~ C(g, Sum())",
    "y ~ C(g, Sum(omit='low'))",
    "y ~ C(g, Sum(omit=0))",
    "y ~ C(g, Sum(1))",
    "y ~ C(g, Sum(omit=-3))",
    "y ~ C(h, Sum)",
    "y ~ C(m, Sum) + x1",
    "y ~ C(k, Sum)",
    "y ~ C(k, Sum(omit=2))",
    "y ~ C(g, Sum) - 1",
    "y ~ 0 + C(g, Sum(omit='mid'))",
    # Helmert
    "y ~ C(g, Helmert)",
    "y ~ C(m, Helmert) + x1",
    "y ~ C(g, Helmert) - 1",
    "y ~ C(h, Helmert)",
    # Poly
    "y ~ C(g, Poly)",
    "y ~ C(h, Poly)",
    "y ~ C(m, Poly)",
    "y ~ C(p, Poly)",
    "y ~ C(g, Poly) - 1",
    "y ~ 0 + C(m, Poly)",
    "y ~ C(g, Poly(scores=[1, 2, 4]))",
    "y ~ C(g, Poly([0, 10, 12]))",
    "y ~ C(g, Poly(scores=[0.5, 1.5, 4.0]))",
    "y ~ C(m, Poly(scores=[1, 2, 3, 5, 8]))",
    "y ~ C(g, Poly) + x1",
    # Diff
    "y ~ C(g, Diff)",
    "y ~ C(m, Diff)",
    "y ~ C(g, Diff) - 1",
    "y ~ C(h, Diff)",
    "y ~ C(h, Diff) - 1",
    # levels= (order, unused levels, numeric levels)
    "y ~ C(g, levels=['mid', 'high', 'low'])",
    "y ~ C(g, levels=['high', 'low', 'mid', 'unused'])",
    "y ~ C(g, levels=[\"low\", \"mid\", \"high\"])",
    "y ~ C(g, Sum, levels=['mid', 'high', 'low'])",
    "y ~ C(g, Treatment('low'), levels=['mid', 'high', 'low'])",
    "y ~ C(g, Treatment(reference=0), levels=['mid', 'high', 'low'])",
    "y ~ C(g, Helmert, levels=['high', 'mid', 'low'])",
    "y ~ C(g, Poly, levels=['high', 'mid', 'low'])",
    "y ~ C(g, Diff, levels=['mid', 'low', 'high'])",
    "y ~ C(g, levels=['mid', 'high', 'low'], contrast=Sum)",
    "y ~ C(k, levels=[3, 2, 1])",
    "y ~ C(k, Sum, levels=[3, 1, 2])",
    "y ~ C(k, levels=[3, 2, 1, 0])",
    "y ~ C(k, Treatment(3), levels=[3, 2, 1])",
    "y ~ C(f, levels=[1.5, 1.0, 0.5])",
    "y ~ C(f, Treatment(reference=1.0))",
    "y ~ C(flag, Sum)",
    "y ~ C(flag, levels=[True, False])",
    "y ~ C(flag, Treatment(True))",
    "y ~ C(flag, Treatment(reference=True))",
    "y ~ C(ordc, Sum)",
    "y ~ C(ordc, Helmert)",
    "y ~ C(ordc, Poly)",
    "y ~ C(ordc, Treatment('large'))",
    "y ~ C(ordc, levels=['large', 'medium', 'small'])",
    "y ~ ordc + x1",
    # C() of C()
    "y ~ C(C(g, Sum), levels=['mid', 'high', 'low'])",
    "y ~ C(C(g, levels=['mid', 'high', 'low']), Sum)",
    "y ~ C(C(g, Sum), Helmert)",
    # contrasts in interactions: full-rank / reduced-rank switching
    "y ~ C(g, Sum) + C(h, Sum) + C(g, Sum):C(h, Sum)",
    "y ~ C(g, Sum) * C(h, Sum)",
    "y ~ C(g, Sum) * C(h, Helmert)",
    "y ~ C(g, Helmert) * C(h, Poly)",
    "y ~ C(g, Poly) * C(m, Diff)",
    "y ~ C(g, Sum):C(h, Helmert)",
    "y ~ C(g, Sum):C(h, Helmert) - 1",
    "y ~ C(g, Sum) + C(g, Sum):C(h, Sum)",
    "y ~ C(h, Helmert) + C(g, Sum):C(h, Helmert)",
    "y ~ 0 + C(g, Sum):C(h, Sum)",
    "y ~ 0 + C(g, Diff) * C(h, Diff)",
    "y ~ 0 + C(g, Helmert) + C(h, Poly)",
    "y ~ C(g, Sum):x1",
    "y ~ x1:C(g, Sum)",
    "y ~ C(g, Poly):x1 + x2",
    "y ~ C(g, Helmert):x1 - 1",
    "y ~ x1 * C(g, Sum)",
    "y ~ x1 * C(g, Treatment('mid'))",
    "y ~ x1 * C(g, Poly) + C(h, Helmert)",
    "y ~ (x1 + x2) * C(g, Diff)",
    "y ~ C(g, Sum) / x1",
    "y ~ C(g, Sum) / C(h, Sum)",
    "y ~ C(g, Treatment('mid')) * h",
    "y ~ C(g, Treatment('mid')):h",
    "y ~ g:C(h, Sum)",
    "y ~ C(g, Sum):C(h, Helmert):x1",
    "y ~ C(g, Sum) * C(h, Sum) * C(k, Helmert)",
    "y ~ (C(g, Sum) + C(h, Poly) + C(m, Diff)) ** 2",
    # the same factor coded two ways
    "y ~ C(g, Sum) + C(g, Treatment)",
    "y ~ C(g, Sum) + g",
    "y ~ C(g, Sum) + C(g, Sum, levels=['mid', 'high', 'low'])",
    # spacing and keyword forms (the factor name is patsy's normalized code)
    "y ~ C( g , Sum )",
    "y ~ C(g,Sum(omit='mid'))",
    "y ~ C(g, Treatment(reference = 'mid'))",
    "y ~ C(g, levels=['mid','high','low'])",
    "y ~ np.log(xp) + C(g, Sum)",
    "np.log(xp) ~ C(g, Poly)",
    "y ~ C(g, Sum) + I(x1 ** 2)",
    "yb ~ C(g, Sum) + C(h, Helmert)",
]

CONTRAST_ONE_SIDED = [
    "~ C(g, Sum)",
    "C(g, Helmert) * C(h, Poly)",
    "~ 0 + C(g, Diff)",
    "~ C(g, Treatment('mid')) + x1",
]

CONTRAST_ERRORS = [
    "y ~ C(g, Treatment(reference='zzz'))",
    "y ~ C(g, Treatment(reference=7))",
    "y ~ C(g, Treatment(reference=-4))",
    "y ~ C(g, Sum(omit='zzz'))",
    "y ~ C(g, Sum(omit=9))",
    "y ~ C(g, Poly(scores=[1, 2]))",
    "y ~ C(g, Poly(scores=[1, 2, 3, 4]))",
    "y ~ C(g, levels=['low', 'mid'])",
    "y ~ C(g, levels=['low', 'mid', 'zzz'])",
    "y ~ C(k, levels=[1, 2])",
    "y ~ C(g, levels=[1, 2, 3])",
    "y ~ C(g, NoSuchContrast)",
    "y ~ C(g, Treatment(reference='a', extra=1))",
    "y ~ C(g, Helmert(1))",
    "y ~ C()",
    "y ~ C(g, Sum, ['low', 'mid', 'high'], 1)",
    "y ~ C(x1, Sum) + nonexistent",
    "y ~ C(nonexistent, Sum)",
]


def contrast_design_cases():
    df = contrast_data()
    yield "formula_contrast_design", {
        "data": frame_json(df),
        "cases": [design_case(df, f) for f in CONTRAST_FORMULAS + CONTRAST_ONE_SIDED],
    }
    dm = with_missing(contrast_data(n=48, seed=22), seed=4)
    na = [
        "y ~ C(g, Sum) + x1",
        "y ~ C(g, Treatment('mid')) * h",
        "y ~ 0 + C(g, Helmert)",
        "y ~ C(g, Poly) + C(h, Diff)",
        "y ~ C(g, Sum, levels=['mid', 'high', 'low', 'zeta']) + x1",
    ]
    yield "formula_contrast_design_missing", {
        "data": frame_json(dm),
        "cases": [design_case(dm, f) for f in na],
    }
    errs = contrast_data(n=12, seed=23)
    yield "formula_contrast_design_errors", {
        "data": frame_json(errs),
        "cases": [design_case(errs, f) for f in CONTRAST_ERRORS],
    }


# -------------------------------------------------------------- transforms / Q

TRANSFORM_FORMULAS = [
    "y ~ center(x1)",
    "y ~ center(x1) + center(x2)",
    "y ~ standardize(x1)",
    "y ~ scale(x1)",
    "y ~ scale(x1) + standardize(x1)",
    "y ~ standardize(x1, ddof=1)",
    "y ~ standardize(x1, center=False)",
    "y ~ standardize(x1, rescale=False)",
    "y ~ standardize(x1, center=False, rescale=False)",
    "y ~ standardize(x1, True, False)",
    "y ~ standardize(x1, True, True, 1)",
    "y ~ scale(x1, ddof=1)",
    "y ~ standardize(x1,ddof=1)",
    "y ~ center(x1) + x1",
    "y ~ center(k)",
    "y ~ standardize(k)",
    "y ~ center(x3 + x2)",
    "y ~ center(np.log(xp))",
    "y ~ standardize(np.log(xp)) + I(x1 ** 2)",
    "y ~ np.exp(center(x1))",
    "y ~ I(center(x1) ** 2)",
    "y ~ center(x1) * g",
    "y ~ center(x1):g",
    "y ~ g:center(x1) - 1",
    "y ~ standardize(x1) * C(g, Sum)",
    "y ~ center(x1):center(x2)",
    "y ~ center(x1) * center(x2)",
    "y ~ center(x1):standardize(x2) + g",
    "y ~ center(x1) + C(g, Helmert) + C(h, Poly):center(x2)",
    "y ~ 0 + center(x1)",
    "y ~ center(x1) - 1",
    "center(y) ~ x1",
    "standardize(y) ~ center(x1) + g",
    "np.log(xp) ~ standardize(x1)",
    "~ center(x1) + g",
    "center(x1) * g",
    "y ~ Q('weird name')",
    'y ~ Q("weird name")',
    "y ~ Q('a.b') + Q('1abc')",
    "y ~ Q( 'weird name' )",
    "y ~ np.log(Q('a.b'))",
    "y ~ Q('weird name') * g",
    "y ~ center(Q('weird name'))",
    "y ~ standardize(Q('1abc')):C(g, Sum)",
    "y ~ Q('x1') + Q('g')",
    "Q('weird name') ~ x1 + Q('1abc')",
    "y ~ Q('weird name') + weird",
]

TRANSFORM_ERRORS = [
    "y ~ center(g)",
    "y ~ standardize(g)",
    "y ~ center(x1, x2)",
    "y ~ center()",
    "y ~ center(x1, ddof=1)",
    "y ~ standardize(x1, nonsense=1)",
    "y ~ standardize(x1, ddof=1, ddof=2)",
    "y ~ Q('no such column')",
    "y ~ Q(x1)",
    "y ~ Q()",
    "y ~ Q('a', 'b')",
]


def transform_design_cases():
    df = contrast_data(n=40, seed=31)
    df["weird"] = 1.0  # a column that does not hide the Q() cases
    yield "formula_contrast_transforms", {
        "data": frame_json(df),
        "cases": [design_case(df, f) for f in TRANSFORM_FORMULAS],
    }
    # State is computed over all rows, including rows dropped for another
    # column; a NaN inside the transformed column makes the whole column NaN
    # and so drops every row.
    dm = with_missing(contrast_data(n=40, seed=32), seed=9, orphan_level=False)
    dm.loc[dm["x2"].index[:2], "x2"] = dm["x2"].iloc[2]
    na = [
        "y ~ center(x2) + g",
        "y ~ standardize(x2)",
        "y ~ standardize(x2, ddof=1) + C(g, Sum)",
        "y ~ center(x1)",
        "y ~ standardize(x1) + g",
        "y ~ center(w)",
        "y ~ center(x2) * g + Q('weird name')",
    ]
    yield "formula_contrast_transforms_missing", {
        "data": frame_json(dm),
        "cases": [design_case(dm, f) for f in na],
    }
    errs = contrast_data(n=12, seed=33)
    yield "formula_contrast_transforms_errors", {
        "data": frame_json(errs),
        "cases": [design_case(errs, f) for f in TRANSFORM_ERRORS],
    }


# ------------------------------------------------------------------- fits


def fit_cases():
    df = contrast_data(n=150, seed=20260301)
    dm = with_missing(contrast_data(n=150, seed=20260302), seed=5, orphan_level=False)
    yield "formula_contrast_fit_ols_sum", fit_case(
        "ols", df, "y ~ x1 + C(g, Sum) + C(h, Sum) + C(g, Sum):C(h, Sum)"
    )
    yield "formula_contrast_fit_ols_treatment_ref", fit_case(
        "ols", df, "y ~ x1 * C(g, Treatment(reference='high')) + C(m, Helmert)"
    )
    yield "formula_contrast_fit_ols_poly", fit_case(
        "ols", df, "y ~ C(m, Poly) + C(g, Diff) + x2"
    )
    yield "formula_contrast_fit_ols_levels", fit_case(
        "ols", df, "y ~ C(g, levels=['mid', 'high', 'low']) * x1 - 1"
    )
    yield "formula_contrast_fit_ols_center", fit_case(
        "ols", df, "y ~ center(x1) * standardize(x2) + C(g, Sum)"
    )
    yield "formula_contrast_fit_ols_q", fit_case(
        "ols", df, "y ~ Q('weird name') + np.log(Q('a.b')) + scale(Q('1abc'), ddof=1)"
    )
    yield "formula_contrast_fit_ols_center_missing", fit_case(
        "ols", dm.assign(x1=dm["x1"].fillna(0.0)), "y ~ center(x1) + standardize(x2) + C(g, Helmert)"
    )
    yield "formula_contrast_fit_wls_sum", fit_case(
        "wls", df, "y ~ x1 + C(g, Sum)", weights=df["w"].to_numpy()
    )
    yield "formula_contrast_fit_logit_sum", fit_case(
        "logit", df, "yb ~ standardize(x1) + C(g, Sum) + C(h, Treatment('B'))"
    )
    yield "formula_contrast_fit_glm_poisson", fit_case(
        "glm", df, "yc ~ center(x1) + C(g, Helmert)", family=F.Poisson()
    )


def cases():
    yield from contrast_design_cases()
    yield from transform_design_cases()
    yield from fit_cases()
