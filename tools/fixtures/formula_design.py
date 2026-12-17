"""Formula design matrices and fitted formula models. See tools/gen_fixtures.py.

Reference values come from `patsy.dmatrices` (column names, order, values) and
`statsmodels.formula.api` (names, params, bse, ...), on statsmodels datasets with
numeric factors and on seeded synthetic data with string, integer, boolean and
ordered-categorical factors.

Writes: formula_design_*.json (design matrices only) and formula_fit_*.json
(fitted models).
"""
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf

F = sm.families


# --------------------------------------------------------------------------- data


def frame_json(df):
    """Columns of `df` as {name, kind, values[, levels]}; missing values are null."""
    cols = []
    for name in df.columns:
        s = df[name]
        if isinstance(s.dtype, pd.CategoricalDtype):
            vals = [None if pd.isna(v) else str(v) for v in s]
            cols.append(
                {"name": name, "kind": "cat", "values": vals, "levels": [str(c) for c in s.cat.categories]}
            )
        elif s.dtype == bool:
            cols.append({"name": name, "kind": "bool", "values": [bool(v) for v in s]})
        elif pd.api.types.is_integer_dtype(s.dtype):
            cols.append({"name": name, "kind": "int", "values": [int(v) for v in s]})
        elif pd.api.types.is_float_dtype(s.dtype):
            cols.append(
                {"name": name, "kind": "float", "values": [None if np.isnan(v) else float(v) for v in s]}
            )
        else:
            vals = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in s]
            cols.append({"name": name, "kind": "str", "values": vals})
    return cols


def synthetic(n=120, seed=20260101):
    """Seeded data with every column kind a formula can meet."""
    rng = np.random.default_rng(seed)
    g = rng.choice(np.array(["low", "mid", "high"], dtype=object), size=n)
    h = rng.choice(np.array(["B", "A"], dtype=object), size=n)
    k = rng.integers(1, 4, size=n)
    flag = rng.random(n) < 0.4
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.uniform(1.0, 5.0, size=n)
    xp = rng.uniform(0.5, 4.0, size=n)
    f = rng.choice(np.array([0.5, 1.0, 1.5]), size=n)
    ordc = pd.Categorical(
        rng.choice(["small", "medium", "large"], size=n),
        categories=["small", "medium", "large"],
        ordered=True,
    )
    eff_g = pd.Series(g).map({"low": 0.0, "mid": 0.8, "high": -0.6}).to_numpy()
    eff_h = np.where(h == "A", 0.5, 0.0)
    eta = 0.3 + 0.7 * x1 - 0.4 * x2 + eff_g + eff_h
    y = eta + 0.2 * x1 * (g == "mid") + rng.normal(scale=0.5, size=n)
    yb = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    yc = rng.poisson(np.exp(0.2 + 0.3 * x1 + 0.4 * eff_g)).astype(float)
    w = rng.uniform(0.5, 2.0, size=n)
    return pd.DataFrame(
        {
            "y": y,
            "yb": yb,
            "yc": yc,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "xp": xp,
            "w": w,
            "g": pd.Series(g, dtype=object),
            "h": pd.Series(h, dtype=object),
            "k": k.astype(np.int64),
            "f": f,
            "flag": flag,
            "ordc": ordc,
        }
    )


def with_missing(df, seed=7, orphan_level=True):
    """Inject NaN / None into a few columns.

    With `orphan_level`, a level that only occurs in a row dropped for another
    column's NaN is added: patsy still counts it as a level (all-zero column).
    Fits leave it out, since such a column has no information to estimate.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    n = len(df)
    df.loc[rng.choice(n, 6, replace=False), "x1"] = np.nan
    df.loc[rng.choice(n, 5, replace=False), "g"] = None
    df.loc[rng.choice(n, 3, replace=False), "y"] = np.nan
    df.loc[rng.choice(n, 4, replace=False), "w"] = np.nan
    if orphan_level:
        df.loc[0, "g"] = "zeta"
        df.loc[0, "x1"] = np.nan
    return df


# --------------------------------------------------------------------- design cases

DESIGN_FORMULAS = [
    "y ~ x1 + x2",
    "y ~ x1 * x2",
    "y ~ x1 + g",
    "y ~ g + x1",
    "y ~ x1 + C(g)",
    "y ~ x1 * g",
    "y ~ x1:g",
    "y ~ g:x1 - 1",
    "y ~ x1 + g:x1",
    "y ~ C(g) - 1",
    "y ~ 0 + C(g)",
    "y ~ x1 + 0",
    "y ~ -1 + x1 + x2",
    "y ~ x1 - 1 + 1",
    "y ~ 1 + x1",
    "y ~ 1",
    "y ~ g * h",
    "y ~ g:h",
    "y ~ g + g:h",
    "y ~ g:h - 1",
    "y ~ g * h - 1",
    "y ~ h + g:h",
    "y ~ x1 + g:h + x2:g",
    "y ~ x1:x2 + x3",
    "y ~ x3 + x1:x2",
    "y ~ x1 + x2 + x1:x2 - x1",
    "y ~ (x1 + x2 + g) ** 2",
    "y ~ (x1 + x2):g",
    "y ~ g / x1",
    "y ~ g / (x1 + x2)",
    "y ~ x1 / x2",
    "y ~ x1 + x1",
    "y ~ x2:x1 + x1:x2",
    "y ~ g:h:x1",
    "y ~ g * h * x1",
    "y ~ C(g):C(h) + x1",
    "y ~ x1 + C(g) + x1:C(g)",
    "y ~ np.log(xp) + np.sqrt(xp) + np.exp(x1)",
    "y ~ np.log(xp + 1) + np.exp(-x1)",
    "y ~ np.log( xp ) * g",
    "np.log(y + 10) ~ x1",
    "y ~ I(x1 ** 2) + I(x1 + x2)",
    "y ~ I(x1*x2) + I(1 / xp)",
    "y ~ I(x1 ** 2) * g",
    "y ~ C(k) + x1",
    "y ~ C(k) - 1",
    "y ~ C(k):x1",
    "y ~ C(f) + x1",
    "y ~ C(f):g",
    "y ~ flag + x1",
    "y ~ flag:g",
    "y ~ ordc + x1",
    "y ~ ordc * x1",
    "y ~ x1 + C(ordc):h",
    "y ~ x1 + (g + h)",
    "y ~ x1 + g - g",
    "y ~ x1 + (x2 + g - g)",
    "y ~ x1 + x2 + x3 - x2",
    "y ~ +x1",
    "y ~ x1 +\n x2",
    "yb ~ C(g) + C(h) + x1",
]

# One-sided formulas (patsy.dmatrix) and formulas patsy rejects. (A categorical
# response such as "g ~ x1" is accepted by patsy but not supported here.)
ONE_SIDED = ["~ x1 + g", "x1 * C(g)", "~ 0 + g + h", "~ x1:g - 1"]
ERROR_FORMULAS = [
    "y ~ x1 +",
    "y ~ (x1 + x2",
    "y ~ x1 + x2)",
    "y ~ 2 + x1",
    "y ~ x1 ** x2",
    "y ~ 1:x1",
    "y ~ x1 ~ x2",
    "y ~ nonexistent",
    "y ~ np.log(nonexistent)",
    "y ~ x1 + -g",
]


def design_case(df, formula):
    entry = {"formula": formula}
    try:
        if "~" in formula and not formula.strip().startswith("~"):
            y, X = patsy.dmatrices(formula, df, return_type="dataframe")
            entry["y_name"] = str(y.columns[0])
            entry["y"] = y.iloc[:, 0].tolist()
        else:
            X = patsy.dmatrix(formula, df, return_type="dataframe")
    except Exception as exc:  # patsy.PatsyError, NameError, ...
        entry["error"] = type(exc).__name__
        return entry
    entry["names"] = [str(c) for c in X.columns]
    entry["x"] = X.to_numpy(dtype=float).tolist()
    entry["rows"] = [int(i) for i in df.index.get_indexer(X.index)]
    return entry


def design_cases():
    df = synthetic(n=36, seed=11)
    yield "formula_design_main", {
        "data": frame_json(df),
        "cases": [design_case(df, f) for f in DESIGN_FORMULAS + ONE_SIDED],
    }
    dm = with_missing(synthetic(n=36, seed=12), seed=3)
    na_formulas = [
        "y ~ x1 + g",
        "y ~ C(g) + x1 * h",
        "y ~ 0 + g",
        "y ~ np.log(xp) + g:h",
        "~ x1 + g",
    ]
    yield "formula_design_missing", {
        "data": frame_json(dm),
        "cases": [design_case(dm, f) for f in na_formulas],
    }
    errs = synthetic(n=12, seed=13)
    yield "formula_design_errors", {
        "data": frame_json(errs),
        "cases": [design_case(errs, f) for f in ERROR_FORMULAS],
    }


# ------------------------------------------------------------------------ fit cases


def fit_case(kind, df, formula, family=None, weights=None):
    """Fit with statsmodels.formula.api and collect what the Rust port compares."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "ols":
            res = smf.ols(formula, df).fit()
        elif kind == "wls":
            res = smf.wls(formula, df, weights=weights).fit()
        elif kind == "glm":
            res = smf.glm(formula, df, family=family).fit()
        elif kind == "logit":
            res = smf.logit(formula, df).fit(disp=0)
            assert res.mle_retvals["converged"], formula
        elif kind == "probit":
            res = smf.probit(formula, df).fit(disp=0)
            assert res.mle_retvals["converged"], formula
        else:
            raise ValueError(kind)
    out = {
        "kind": kind,
        "formula": formula,
        "data": frame_json(df),
        "exog_names": list(res.model.exog_names),
        "endog_name": str(res.model.endog_names),
        "params": np.asarray(res.params).tolist(),
        "bse": np.asarray(res.bse).tolist(),
        "tvalues": np.asarray(res.tvalues).tolist(),
        "pvalues": np.asarray(res.pvalues).tolist(),
        "nobs": float(res.nobs),
        "df_resid": float(res.df_resid),
        "llf": float(res.llf),
    }
    if kind in ("ols", "wls"):
        out["scale"] = float(res.scale)
        out["aic"] = float(res.aic)
        out["bic"] = float(res.bic)
        out["has_explicit_const"] = bool("Intercept" in out["exog_names"])
        if out["has_explicit_const"]:
            out["rsquared"] = float(res.rsquared)
            out["fvalue"] = float(res.fvalue)
    if kind == "wls":
        out["weights"] = [None if np.isnan(w) else float(w) for w in weights]
    if kind == "glm":
        out["family"] = type(family).__name__.lower()
        out["deviance"] = float(res.deviance)
        out["scale"] = float(res.scale)
    return out


def fit_cases():
    syn = synthetic(n=150, seed=20260101)
    synm = with_missing(synthetic(n=150, seed=20260102), seed=5, orphan_level=False)

    # statsmodels datasets (numeric factors; C() makes them categorical).
    fair = sm.datasets.fair.load_pandas().data.sample(600, random_state=1).reset_index(drop=True)
    fair["affair"] = (fair["affairs"] > 0).astype(float)
    fair["kids"] = np.where(fair["children"] > 0, "yes", "no").astype(object)
    cp = sm.datasets.cpunish.load_pandas().data
    sp = sm.datasets.spector.load_pandas().data

    yield "formula_fit_ols_fair", fit_case(
        "ols", fair, "affairs ~ rate_marriage + age + yrs_married + C(occupation) + C(religious)"
    )
    yield "formula_fit_ols_fair_interact", fit_case(
        "ols", fair, "affairs ~ age * kids + np.log(yrs_married) + rate_marriage:C(religious)"
    )
    yield "formula_fit_logit_fair", fit_case(
        "logit", fair, "affair ~ rate_marriage + age + yrs_married + C(occupation) + C(religious)"
    )
    yield "formula_fit_probit_spector", fit_case("probit", sp, "GRADE ~ GPA + TUCE + PSI")
    yield "formula_fit_glm_poisson_cpunish", fit_case(
        "glm", cp, "EXECUTIONS ~ INCOME + PERPOVERTY + PERBLACK + C(SOUTH)", family=F.Poisson()
    )

    yield "formula_fit_ols_synthetic", fit_case(
        "ols", syn, "y ~ x1 * C(g) + x2:h + np.log(xp)"
    )
    yield "formula_fit_ols_synthetic_nointercept", fit_case(
        "ols", syn, "y ~ g + h + x1 - 1"
    )
    yield "formula_fit_ols_synthetic_cats", fit_case(
        "ols", syn, "y ~ C(k) + flag + ordc + C(f) + x1"
    )
    yield "formula_fit_ols_missing", fit_case("ols", synm, "y ~ x1 + g + x2:h")
    yield "formula_fit_wls_synthetic", fit_case(
        "wls", syn, "y ~ x1 + g * h", weights=syn["w"].to_numpy()
    )
    yield "formula_fit_wls_missing", fit_case(
        "wls", synm, "y ~ x1 + g", weights=synm["w"].to_numpy()
    )
    yield "formula_fit_logit_synthetic", fit_case("logit", syn, "yb ~ x1 + x2 + C(g)")
    yield "formula_fit_probit_synthetic", fit_case("probit", syn, "yb ~ x1 + C(g) + h")
    yield "formula_fit_glm_poisson_synthetic", fit_case(
        "glm", syn, "yc ~ x1 + g", family=F.Poisson()
    )
    yield "formula_fit_glm_gaussian_synthetic", fit_case(
        "glm", syn, "y ~ x1 * g + h", family=F.Gaussian()
    )
    yield "formula_fit_glm_binomial_missing", fit_case(
        "glm", synm, "yb ~ x1 + g + x2", family=F.Binomial()
    )


def cases():
    yield from design_cases()
    yield from fit_cases()
