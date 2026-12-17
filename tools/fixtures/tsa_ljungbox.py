"""Ljung-Box / Box-Pierce reference values. See tools/gen_fixtures.py."""
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox

from fixtures.tsa_acf import clean, series


def lb_case(x, lags=None, boxpierce=False, model_df=0, period=None, auto_lag=False):
    df = acorr_ljungbox(x, lags=lags, boxpierce=boxpierce, model_df=model_df,
                        period=period, auto_lag=auto_lag)
    out = {
        "lags_arg": lags,
        "boxpierce": boxpierce,
        "model_df": model_df,
        "period": period,
        "auto_lag": auto_lag,
        "lags": np.asarray(df.index, int),
        "lb_stat": df["lb_stat"].to_numpy(),
        "lb_pvalue": df["lb_pvalue"].to_numpy(),
    }
    if boxpierce:
        out["bp_stat"] = df["bp_stat"].to_numpy()
        out["bp_pvalue"] = df["bp_pvalue"].to_numpy()
    return out


def cases():
    for sname, x in series().items():
        cs = [
            lb_case(x),
            lb_case(x, lags=5, boxpierce=True),
            lb_case(x, lags=[1, 4, 8], boxpierce=True, model_df=2),
            lb_case(x, lags=6, model_df=3),
            lb_case(x, period=4, boxpierce=True),
            lb_case(x, auto_lag=True),
            lb_case(x, auto_lag=True, boxpierce=True),
        ]
        yield f"tsa_ljungbox_{sname}", clean({"x": x, "cases": cs})
