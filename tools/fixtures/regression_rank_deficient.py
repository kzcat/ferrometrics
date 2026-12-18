"""OLS on exactly rank-deficient designs (pinv / minimum-norm solution).

Covers designs where nalgebra's plain SVD is inaccurate (all rows identical),
so the Rust side must use the QR-then-SVD path in src/linalg.rs.
"""
import numpy as np
import statsmodels.api as sm


def case(name, y, X):
    res = sm.OLS(y, X).fit()
    return name, {
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        "params": np.asarray(res.params).tolist(),
        "bse": np.asarray(res.bse).tolist(),
        "fittedvalues": np.asarray(res.fittedvalues).tolist(),
        "ssr": res.ssr,
        "llf": res.llf,
        "df_resid": res.df_resid,
        "rank": int(np.linalg.matrix_rank(X)),
    }


def cases():
    rng = np.random.default_rng(42)
    n = 19
    y = 2.0 + rng.normal(size=n)
    yield case("ols_rankdef_identical_rows", y, np.column_stack([np.ones(n), 2 * np.ones(n)]))
    x = rng.normal(size=n)
    yield case(
        "ols_rankdef_const_twice",
        1.0 + 0.5 * x + rng.normal(size=n),
        np.column_stack([np.ones(n), x, 3 * np.ones(n)]),
    )
    a = rng.normal(size=40)
    b = rng.normal(size=40)
    yield case(
        "ols_rankdef_linear_combination",
        1.0 + a - b + rng.normal(size=40),
        np.column_stack([np.ones(40), a, b, 2 * a - 3 * b + 1]),
    )
