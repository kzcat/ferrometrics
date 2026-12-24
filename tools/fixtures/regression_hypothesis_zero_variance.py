"""wald_test and f_test when a restriction has zero variance (covariance of rank 0).

statsmodels (`LikelihoodModelResults.wald_test`) computes `pinv(R V R')`, which is the zero matrix
when `R V R'` is zero, so the chi-squared statistic is 0 and its p-value is NaN (zero degrees
of freedom). The F statistic is 0 / 0 = NaN. A covariance of rank 1 out of 2 restrictions
(the case that was already supported) is recorded next to them. NaN is stored as null (JSON has
no NaN). See tools/gen_fixtures.py.
"""
import warnings

import numpy as np
import statsmodels.api as sm


def num(v):
    v = float(np.squeeze(v))
    return None if np.isnan(v) else v


def case_entry(res, kind, r, q, cov_p, use_f):
    arg = r if q is None else (r, np.asarray(q, float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "f":
            w = res.f_test(arg, cov_p=cov_p)
        else:
            w = res.wald_test(arg, cov_p=cov_p, use_f=use_f, scalar=True)
    if w.distribution == "F":
        stat, df_num, df_denom, dist = w.fvalue, float(w.df_num), float(w.df_denom), "F"
    else:
        stat, df_num, df_denom, dist = w.statistic, float(w.df_denom), None, "chi2"
    return {"kind": kind, "r": r.tolist(), "q": q, "cov_p": cov_p.tolist(), "option": use_f,
            "statistic": num(stat), "pvalue": num(w.pvalue), "df_num": df_num,
            "df_denom": df_denom, "dist": dist}


def cases():
    x = sm.add_constant(np.arange(6.0))
    y = np.array([1.0, 3.0, 1.0, 3.0, 4.0, 4.0])
    res = sm.OLS(y, x).fit()
    slope = np.array([[0.0, 1.0]])
    both = np.eye(2)
    one_zero = np.diag([1.0, 0.0])
    zero = np.zeros((2, 2))
    tests = [
        case_entry(res, "wald", slope, None, one_zero, False),
        case_entry(res, "wald", slope, None, one_zero, True),
        case_entry(res, "f", slope, None, one_zero, None),
        case_entry(res, "wald", slope, [0.5], one_zero, False),
        case_entry(res, "wald", np.array([[1.0, 0.0]]), None, np.diag([0.0, 1.0]), False),
        case_entry(res, "wald", both, None, zero, False),
        case_entry(res, "wald", both, [0.1, 0.2], zero, False),
        case_entry(res, "wald", both, None, zero, True),
        case_entry(res, "f", both, None, zero, None),
        # rank 1 of 2 restrictions: the degrees of freedom drop to 1
        case_entry(res, "wald", both, None, one_zero, False),
        case_entry(res, "wald", both, None, one_zero, True),
    ]
    yield "hypzero_ols", {"x": x.tolist(), "y": y.tolist(), "params": res.params.tolist(),
                          "tests": tests}
