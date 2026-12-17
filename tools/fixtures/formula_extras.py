"""Phase 7c formula extras: GLM offset / exposure arrays and categorical responses.

Reference values come from `statsmodels.formula.api.glm(..., offset=..., exposure=...)`
(parameters, standard errors, fitted means, which rows are kept) and from the errors
statsmodels raises for string, boolean or `C()` responses.

GLM freq_weights / var_weights are not covered: the Rust `Glm` has no such options.

Writes: formula_extras_glm_*.json and formula_extras_response_errors.json.
See tools/gen_fixtures.py.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from fixtures.formula_contrasts import contrast_data
from fixtures.formula_design import frame_json, with_missing

F = sm.families


def nullable(a):
    return [None if np.isnan(v) else float(v) for v in np.asarray(a, dtype=float)]


def glm_case(df, formula, family, link=None, offset=None, exposure=None):
    kwargs = {}
    if offset is not None:
        kwargs["offset"] = np.asarray(offset, dtype=float)
    if exposure is not None:
        kwargs["exposure"] = np.asarray(exposure, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.glm(formula, df, family=family, **kwargs).fit()
    return {
        "formula": formula,
        "data": frame_json(df),
        "family": type(family).__name__.lower(),
        "link": link,
        "offset": None if offset is None else nullable(offset),
        "exposure": None if exposure is None else nullable(exposure),
        "exog_names": list(res.model.exog_names),
        "endog_name": str(res.model.endog_names),
        "params": np.asarray(res.params).tolist(),
        "bse": np.asarray(res.bse).tolist(),
        "fittedvalues": np.asarray(res.fittedvalues).tolist(),
        "nobs": float(res.nobs),
        "deviance": float(res.deviance),
        "llf": float(res.llf),
        "scale": float(res.scale),
    }


def glm_cases():
    n = 160
    df = contrast_data(n=n, seed=20260401)
    rng = np.random.default_rng(5)
    expo = rng.uniform(0.5, 4.0, size=n)
    off = rng.normal(scale=0.3, size=n)
    # counts that really depend on the exposure
    df["yc"] = rng.poisson(expo * np.exp(0.2 + 0.4 * df["x1"].to_numpy())).astype(float)

    yield "formula_extras_glm_exposure", glm_case(
        df, "yc ~ x1 + C(g, Sum)", F.Poisson(), exposure=expo
    )
    yield "formula_extras_glm_offset", glm_case(df, "yc ~ x1 + g", F.Poisson(), offset=off)
    yield "formula_extras_glm_offset_exposure", glm_case(
        df, "yc ~ x1 * h", F.Poisson(), offset=off, exposure=expo
    )
    yield "formula_extras_glm_gaussian_log_offset", glm_case(
        df.assign(ypos=np.exp(0.3 + 0.2 * df["x1"]) + 0.1 * np.abs(df["x2"])),
        "ypos ~ x1 + g",
        F.Gaussian(F.links.Log()),
        link="log",
        offset=off,
    )

    # Rows are dropped for NaN in the data and in the offset / exposure arrays.
    dm = with_missing(contrast_data(n=n, seed=20260402), seed=11, orphan_level=False)
    dm["yc"] = df["yc"]
    off_m = off.copy()
    off_m[[3, 40, 77]] = np.nan
    expo_m = expo.copy()
    expo_m[[8, 41]] = np.nan
    yield "formula_extras_glm_missing", glm_case(
        dm, "yc ~ x1 + g", F.Poisson(), offset=off_m, exposure=expo_m
    )
    yield "formula_extras_glm_missing_offset_only", glm_case(
        dm, "yc ~ x1 + g", F.Poisson(), offset=off_m
    )


# ------------------------------------------------------- categorical response


def response_error_cases():
    rng = np.random.default_rng(3)
    n = 60
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "g": rng.choice(["a", "b", "c"], n)})
    df["flag"] = (x + rng.normal(size=n)) > 0
    df["s"] = np.where(df["flag"], "yes", "no")
    df["ynum"] = df["flag"].astype(float)
    df["ord"] = pd.Categorical(df["s"], categories=["yes", "no"])
    out = []
    formulas = [
        "s ~ x",
        "flag ~ x",
        "ord ~ x",
        "g ~ x",
        "C(ynum) ~ x",
        "C(s, Treatment('yes')) ~ x",
        "ynum ~ x + C(g)",  # control: numeric response still works
    ]
    makers = {
        "logit": lambda f: smf.logit(f, df).fit(disp=0),
        "probit": lambda f: smf.probit(f, df).fit(disp=0),
        "ols": lambda f: smf.ols(f, df).fit(),
        "glm": lambda f: smf.glm(f, df, family=F.Binomial()).fit(),
    }
    for kind, make in makers.items():
        for f in formulas:
            entry = {"kind": kind, "formula": f}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = make(f)
                entry["ok"] = True
                entry["params"] = np.asarray(res.params).tolist()
            except Exception as exc:
                entry["ok"] = False
                entry["error"] = type(exc).__name__
            out.append(entry)
    return {"data": frame_json(df), "cases": out}


def cases():
    yield from glm_cases()
    yield "formula_extras_response_errors", response_error_cases()
