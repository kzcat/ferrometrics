"""grangercausalitytests reference values. See tools/gen_fixtures.py."""
import warnings

import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests

from fixtures.tsa_acf import clean


def pairs():
    """Deterministic (n, 2) arrays: column 1 is tested as a cause of column 0."""
    macro = sm.datasets.macrodata.load_pandas().data[["realgdp", "realcons"]]
    macro = macro.pct_change().dropna().to_numpy(float)

    rng = np.random.default_rng(139)
    n = 300
    e = rng.normal(size=(n + 50, 2))
    cause = np.zeros((n + 50, 2))  # column 1 drives column 0 at lags 1 and 2
    for t in range(2, n + 50):
        cause[t, 1] = 0.5 * cause[t - 1, 1] + e[t, 1]
        cause[t, 0] = 0.3 * cause[t - 1, 0] + 0.6 * cause[t - 1, 1] + 0.3 * cause[t - 2, 1] + e[t, 0]
    cause = cause[50:]

    rng = np.random.default_rng(140)
    e = rng.normal(size=(n + 50, 2))
    indep = np.zeros((n + 50, 2))  # two unrelated AR(1) series
    for t in range(1, n + 50):
        indep[t] = np.array([0.6, -0.4]) * indep[t - 1] + e[t]
    indep = indep[50:]

    rng = np.random.default_rng(141)
    short = rng.normal(size=(24, 2))
    short[1:, 0] += 0.5 * short[:-1, 1]

    # A second series equal to the first: the unrestricted design is rank deficient.
    dup = np.column_stack([indep[:80, 0], indep[:80, 0]])

    # The causal pair at another scale and level: the fits and the tests do not depend on them.
    level = 1e3 + 5.0 * cause[:120]

    return {
        "macro": macro,
        "causal": cause,
        "independent": indep,
        "short": short,
        "duplicate": dup,
        "large_level": level,
    }


def run(x, maxlag, addconst=True):
    """Call statsmodels; return the results per lag, or the error class and message."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = grangercausalitytests(x, maxlag, addconst=addconst, verbose=False)
        except Exception as e:  # noqa: BLE001 - the error class is the reference value
            return None, f"{type(e).__name__}: {e}"
    out = []
    for lag, (tests, (down, joint, rconstr)) in res.items():
        out.append(
            {
                "lag": int(lag),
                "ssr_ftest": list(tests["ssr_ftest"]),
                "ssr_chi2test": list(tests["ssr_chi2test"]),
                "lrtest": list(tests["lrtest"]),
                "params_ftest": list(tests["params_ftest"]),
                "restricted": fit_fields(down),
                "unrestricted": fit_fields(joint),
                "rconstr": rconstr,
            }
        )
    return out, None


def fit_fields(r):
    return {
        "params": r.params,
        "bse": r.bse,
        "ssr": r.ssr,
        "llf": r.llf,
        "nobs": r.nobs,
        "df_resid": r.df_resid,
        "df_model": r.df_model,
        "rsquared": r.rsquared,
    }


def cases():
    data = pairs()
    calls = [
        ("lag1", 1),
        ("lag4", 4),
        ("list_2_4", [2, 4]),
        ("list_dup", [3, 1, 3]),
        ("lag6", 6),
    ]
    out = []
    for dname, x in data.items():
        for cname, maxlag in calls:
            results, error = run(x, maxlag)
            out.append(
                {"name": f"{dname}_{cname}", "data": dname, "maxlag": maxlag,
                 "addconst": True, "results": results, "error": error}
            )
    # The largest lag allowed by `n > 3 * maxlag + 1`.
    x = data["short"]
    n = len(x)
    top = (n - 2) // 3
    for name, maxlag in [("short_top", top), ("short_over", top + 1)]:
        results, error = run(x, maxlag)
        out.append({"name": name, "data": "short", "maxlag": maxlag, "addconst": True,
                    "results": results, "error": error})
    # addconst=False: NotImplementedError in 0.14.6.
    for maxlag in (1, [1, 2]):
        results, error = run(data["causal"], maxlag, addconst=False)
        out.append({"name": f"causal_noconst_{maxlag}".replace(" ", ""), "data": "causal",
                    "maxlag": maxlag, "addconst": False, "results": results, "error": error})
    # InfeasibleTestError: a constant column (also zero), a perfect fit, constant y.
    rng = np.random.default_rng(143)
    base = rng.normal(size=(40, 2))
    const_x = base.copy()
    const_x[:, 1] = 3.0
    zero_x = base.copy()
    zero_x[:, 1] = 0.0
    const_y = base.copy()
    const_y[:, 0] = -2.0
    trend = np.column_stack([np.arange(40.0) ** 2, np.arange(40.0)])
    shift = base.copy()  # x is constant over the sample of lag 1 and 2, not of lag 3
    shift[:2, 1] = 9.0
    shift[2:, 1] = 5.0
    for name, x, maxlag in [
        ("err_const_x", const_x, 2),
        ("err_zero_x", zero_x, 2),
        ("err_const_y", const_y, 2),
        ("err_perfect_fit", trend, 2),
        ("shift_const_lag2", shift, 2),
        ("shift_const_lag3", shift, 3),
        ("shift_list_1_3", shift, [1, 3]),
    ]:
        results, error = run(x, maxlag)
        out.append({"name": name, "x": x, "maxlag": maxlag, "addconst": True,
                    "results": results, "error": error})
    for case in out:
        if "x" not in case:
            case["x"] = data[case.pop("data")]
    yield "tsa_grangercausality", clean({"cases": out})
