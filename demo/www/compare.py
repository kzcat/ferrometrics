"""statsmodels side of the ferrometrics browser demo; the page runs it in Pyodide.

fit(spec_json, csv_text) takes the same model spec and CSV text as the
ferrometrics wasm module (demo/src/lib.rs) and returns JSON in the same layout,
so that the page can compare the two value by value.
"""

import io
import json
import math
import sys
import warnings

import numpy as np
import pandas as pd
import patsy
import scipy
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.arima.model import ARIMA

_links = sm.families.links
FAMILIES = {
    "gaussian": sm.families.Gaussian,
    "binomial": sm.families.Binomial,
    "poisson": sm.families.Poisson,
    "gamma": sm.families.Gamma,
    "inverse_gaussian": sm.families.InverseGaussian,
}
LINKS = {
    "identity": _links.Identity,
    "log": _links.Log,
    "logit": _links.Logit,
    "probit": _links.Probit,
    "cauchy": _links.Cauchy,
    "cloglog": _links.CLogLog,
    "loglog": _links.LogLog,
    "inverse_power": _links.InversePower,
    "inverse_squared": _links.InverseSquared,
    "sqrt": _links.Sqrt,
}
# Results attributes compared with ferrometrics, in the order of lib.rs.
STATS = {
    "ols": ["nobs", "df_model", "df_resid", "rsquared", "rsquared_adj", "fvalue",
            "f_pvalue", "llf", "aic", "bic", "scale"],
    "glm": ["nobs", "df_model", "df_resid", "deviance", "null_deviance", "pearson_chi2",
            "scale", "llf", "aic", "bic_llf"],
    "logit": ["nobs", "df_model", "df_resid", "llf", "llnull", "prsquared", "llr",
              "llr_pvalue", "aic", "bic"],
    "arima": ["nobs", "llf", "aic", "bic", "hqic"],
}
STATS["probit"] = STATS["logit"]


def _num(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _nums(xs):
    return [_num(x) for x in np.asarray(xs, dtype=float).ravel()]


def versions():
    """Versions of Python and the packages, as JSON."""
    return json.dumps({
        "python": sys.version.split()[0],
        "statsmodels": statsmodels.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "patsy": patsy.__version__,
    })


def _fit_formula(spec, df):
    model, formula = spec["model"], spec["formula"]
    if model == "ols":
        return smf.ols(formula, data=df).fit(), "OLS"
    if model == "glm":
        family_class = FAMILIES[spec["family"]]
        link = spec.get("link")
        family = family_class(link=LINKS[link]()) if link else family_class()
        res = smf.glm(formula, data=df, family=family).fit()
        title = (f"GLM, {type(res.family).__name__} family, "
                 f"{type(res.family.link).__name__} link")
        return res, title
    if model == "logit":
        return smf.logit(formula, data=df).fit(disp=0), "Logit"
    if model == "probit":
        return smf.probit(formula, data=df).fit(disp=0), "Probit"
    raise ValueError(f"unknown model {model!r}")


def _fit_arima(spec, df):
    column = spec["column"]
    if column not in df.columns:
        raise KeyError(f"there is no column named {column!r}")
    series = df[column]
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise TypeError(f"column {column!r} is not numeric")
    p, d, q = spec["order"]
    # A float Series with read_csv's RangeIndex, so the summary names the column.
    res = ARIMA(series.astype(float), order=(p, d, q)).fit()
    return res, f"ARIMA({p}, {d}, {q}) of {column}", list(res.model.param_names)


def fit(spec_json, csv_text):
    """Fit the model described by spec_json to csv_text and return JSON.

    An exception becomes {"error": message}, the message without the traceback.
    """
    try:
        return json.dumps(_fit(json.loads(spec_json), csv_text), allow_nan=False)
    except Exception as e:  # noqa: BLE001 - every error is shown on the page
        return json.dumps({"error": _message(e)})


def _message(e):
    # Not traceback.format_exception_only: on Python 3.14 its NameError
    # suggestions fail on the namespace object of patsy 1.0.2 (KeyError: 0).
    cls = type(e)
    name = cls.__qualname__ if cls.__module__ == "builtins" else f"{cls.__module__}.{cls.__qualname__}"
    text = str(e)
    return f"{name}: {text}" if text else name


def _fit(spec, csv_text):
    df = pd.read_csv(io.StringIO(csv_text), skipinitialspace=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if spec["model"] == "arima":
            res, title, names = _fit_arima(spec, df)
        else:
            res, title = _fit_formula(spec, df)
            names = list(res.params.index)
        out = {
            "model": title,
            "names": names,
            "params": _nums(res.params),
            "bse": _nums(res.bse),
            "pvalues": _nums(res.pvalues),
            "stats": [[name, _num(getattr(res, name))] for name in STATS[spec["model"]]],
        }
        if spec.get("steps"):
            forecast = res.get_forecast(spec["steps"])
            out["forecast"] = {"mean": _nums(forecast.predicted_mean),
                               "se": _nums(forecast.se_mean)}
        out["summary"] = res.summary().as_text()
    out["notes"] = list(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in caught))
    return out
