"""AutoReg reference values. See tools/gen_fixtures.py."""
import warnings

import numpy as np
from statsmodels.tsa.ar_model import AutoReg

from fixtures.tsa_acf import clean, series


def autoreg_case(x, lags, trend, hold_back=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AutoReg(x, lags, trend=trend, hold_back=hold_back)
        res = model.fit()
    n = len(x)
    ci = np.asarray(res.conf_int(0.05))
    return {
        "lags": lags,
        "trend": trend,
        "hold_back": hold_back,
        "params": res.params,
        "bse": res.bse,
        "pvalues": res.pvalues,
        "conf_int_lower": ci[:, 0],
        "conf_int_upper": ci[:, 1],
        "llf": res.llf,
        "aic": res.aic,
        "bic": res.bic,
        "hqic": res.hqic,
        "sigma2": res.sigma2,
        "nobs": res.nobs,
        "df_model": res.df_model,
        "df_resid": res.df_resid,
        "fittedvalues": res.fittedvalues,
        "forecast_10": res.forecast(10),
        # In-sample start before the estimation sample (NaN padded) through out-of-sample.
        "predict_start": 0,
        "predict_end": n + 4,
        "predict": model.predict(res.params, start=0, end=n + 4),
    }


def cases():
    for sname, x in series().items():
        cs = []
        for lags, trend, hb in [
            (1, "c", None),
            (2, "c", None),
            (4, "c", None),
            (1, "n", None),
            (3, "n", None),
            (2, "ct", None),
            (3, "t", None),
            (4, "ct", None),
            ([1, 3], "c", None),
            ([2, 5], "ct", None),
            (2, "c", 6),
            (0, "c", None),
            (0, "ct", None),
        ]:
            cs.append(autoreg_case(x, lags, trend, hb))
        yield f"tsa_autoreg_{sname}", clean({"x": x, "cases": cs})
