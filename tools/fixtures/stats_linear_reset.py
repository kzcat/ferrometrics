"""linear_reset reference values (statsmodels.stats.diagnostic.linear_reset). See tools/gen_fixtures.py.

Each case holds `y`, `exog` and a list of calls with `power` (an int or a list), `test_type`,
`use_f` and `cov_type` (nonrobust or HC0-HC3), and the statistic, p-value, `df_num` (the
number of restrictions; statsmodels calls it `df_denom` for the chi-squared form) and
`df_denom` (F form only). `cov_type="HAC"` is not recorded: statsmodels 0.14.6 raises a
KeyError for it, because `linear_reset` hands `cov_kwargs` to `OLS.fit` as a keyword argument
instead of `cov_kwds` (see tests/edge_stats.rs).
"""
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import linear_reset


def call(res, power, test_type, use_f, cov_type):
    r = linear_reset(res, power=power, test_type=test_type, use_f=use_f, cov_type=cov_type)
    return {
        "power": power, "test_type": test_type, "use_f": use_f, "cov_type": cov_type,
        "statistic": float(r.statistic), "pvalue": float(r.pvalue),
        "df_num": float(r.df_num) if use_f else float(r.df_denom),
        "df_denom": float(r.df_denom) if use_f else None,
    }


def case(y, X, calls):
    res = sm.OLS(y, X).fit()
    return {
        "y": np.asarray(y, float).tolist(),
        "exog": np.asarray(X, float).tolist(),
        "calls": [call(res, **c) for c in calls],
    }


def grid(test_types=("fitted", "exog")):
    out = []
    for tt in test_types:
        for use_f in (False, True):
            for cov in ("nonrobust", "HC0", "HC1", "HC2", "HC3"):
                out.append(dict(power=3, test_type=tt, use_f=use_f, cov_type=cov))
    return out


EXTRA = [
    dict(power=2, test_type="fitted", use_f=False, cov_type="nonrobust"),
    dict(power=4, test_type="fitted", use_f=True, cov_type="nonrobust"),
    dict(power=[2, 4], test_type="fitted", use_f=False, cov_type="HC1"),
    dict(power=[4, 2], test_type="exog", use_f=True, cov_type="nonrobust"),
    dict(power=[3], test_type="exog", use_f=False, cov_type="HC3"),
]


def cases():
    rng = np.random.default_rng(2027)
    n = 80
    x = rng.normal(size=(n, 2))
    d = (rng.random(n) < 0.5).astype(float)
    X = sm.add_constant(np.c_[x, d])
    noise = rng.normal(size=n)
    # Correctly specified: linear in x.
    y_lin = 1 + x @ [1.0, -0.5] + 0.8 * d + 0.5 * noise
    yield "stats_linear_reset_linear", case(y_lin, X, grid() + EXTRA)
    # A missing squared term.
    y_quad = 1 + x @ [1.0, -0.5] + 0.8 * d + 0.7 * x[:, 0] ** 2 + 0.5 * noise
    yield "stats_linear_reset_missing_square", case(y_quad, X, grid() + EXTRA)
    # Heteroskedastic errors and a missing cubic term, so the HC variants differ from nonrobust.
    y_het = 1 + x @ [1.0, -0.5] + 0.8 * d + 0.4 * x[:, 1] ** 3 + (0.3 + np.abs(x[:, 0])) * noise
    yield "stats_linear_reset_heteroskedastic", case(y_het, X, grid() + EXTRA)
    # No constant: statsmodels still runs the test (k_constant is 0).
    y_nc = x @ [1.0, -0.5] + 0.3 * x[:, 0] ** 2 + 0.5 * noise
    yield "stats_linear_reset_no_constant", case(y_nc, x, grid() + EXTRA[:5])
    # One regressor and a constant, a small sample.
    xs = np.linspace(0.5, 6.0, 14)
    ys = 1.0 + 0.8 * xs + 0.15 * xs ** 2 + 0.4 * rng.normal(size=14)
    yield "stats_linear_reset_small", case(ys, sm.add_constant(xs), grid(("fitted",)) + EXTRA[:5])
    # A design with a two-valued column that is not 0/1 (binary for test_type="exog") and a
    # full set of dummies without a constant (an implicit constant).
    g = np.arange(n) % 3
    D = np.eye(3)[g]
    X2 = np.c_[D, x[:, 0], 3.0 + 4.0 * d]
    yield "stats_linear_reset_implicit_const", case(
        1 + D @ [0.0, 1.0, 2.0] + x[:, 0] + 0.5 * x[:, 0] ** 2 + 0.5 * noise, X2,
        [dict(power=3, test_type="fitted", use_f=False, cov_type="nonrobust"),
         dict(power=3, test_type="exog", use_f=False, cov_type="nonrobust"),
         dict(power=[2, 3], test_type="exog", use_f=True, cov_type="HC1")])
    # A rank-deficient design (a duplicated column): the restrictions are rank deficient too.
    X3 = np.c_[X, x[:, 0]]
    yield "stats_linear_reset_rank_deficient", case(
        y_quad, X3,
        [dict(power=3, test_type="fitted", use_f=False, cov_type="nonrobust"),
         dict(power=3, test_type="exog", use_f=False, cov_type="nonrobust"),
         dict(power=3, test_type="exog", use_f=True, cov_type="HC0")])
    # A trend regressor with a big scale: powers up to 5 of the fitted values.
    t = np.arange(60, dtype=float)
    yt = 5.0 + 0.1 * t + 0.002 * t ** 2 + rng.normal(size=60)
    yield "stats_linear_reset_trend", case(
        yt, sm.add_constant(t),
        [dict(power=3, test_type="fitted", use_f=False, cov_type="nonrobust"),
         dict(power=5, test_type="fitted", use_f=True, cov_type="HC3"),
         dict(power=[2, 5], test_type="exog", use_f=False, cov_type="nonrobust")])
