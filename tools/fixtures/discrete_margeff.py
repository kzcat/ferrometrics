"""Marginal effects of Logit and Probit, `BinaryResults.get_margeff`. See tools/gen_fixtures.py.

Each case fits one model and records `get_margeff` for a list of calls: every `at` x `method`
combination, `dummy` and `count` (alone and together) where statsmodels allows them, `atexog`
as a dictionary (a scalar and a full column) and as an array (one row and several rows), and
the calls statsmodels rejects, with their error message. `at='all'` has no inference in
statsmodels, so only its `margeff` matrix is recorded.

NaN (a zero standard error, for example `eyex` at `zero`, where every effect is 0) is written
as null, because serde_json does not read NaN.
"""
import numpy as np
import statsmodels.api as sm

AT = ["overall", "mean", "median", "zero"]
METHODS = ["dydx", "eyex", "dyex", "eydx"]


def ravel(a):
    a = np.asarray(a, float)
    return [None if np.isnan(v) else float(v) for v in a.ravel()]


def call(at="overall", method="dydx", atexog=None, dummy=False, count=False):
    return {"at": at, "method": method, "atexog": atexog, "dummy": dummy, "count": count}


def run_call(res, c):
    atexog = None
    if c["atexog"] is not None:
        if "dict" in c["atexog"]:
            atexog = {int(k): (v[0] if len(v) == 1 else np.asarray(v, float))
                      for k, v in c["atexog"]["dict"]}
        else:
            atexog = np.asarray(c["atexog"]["array"], float)
    out = dict(c)
    try:
        m = res.get_margeff(at=c["at"], method=c["method"], atexog=atexog,
                            dummy=c["dummy"], count=c["count"])
    except ValueError as e:
        out["error"] = str(e)
        return out
    out["dummy_idx"] = None if m.dummy_idx is None else [int(i) for i in m.dummy_idx]
    out["count_idx"] = None if m.count_idx is None else [int(i) for i in m.count_idx]
    if c["at"] == "all":
        out["margeff"] = np.asarray(m.margeff, float).tolist()
        return out
    lo_hi = np.asarray(m.conf_int(0.05), float).reshape(-1, 2)
    lo_hi10 = np.asarray(m.conf_int(0.1), float).reshape(-1, 2)
    out.update({
        "margeff": ravel(m.margeff), "margeff_se": ravel(m.margeff_se),
        "tvalues": ravel(m.tvalues), "pvalues": ravel(m.pvalues),
        "margeff_cov": [ravel(r) for r in np.atleast_2d(m.margeff_cov)] if m.margeff.size else [],
        "conf_int_lower": ravel(lo_hi[:, 0]), "conf_int_upper": ravel(lo_hi[:, 1]),
        "conf_int_lower_10": ravel(lo_hi10[:, 0]), "conf_int_upper_10": ravel(lo_hi10[:, 1]),
    })
    if m.margeff.size:
        frame = m.summary_frame(0.05)
        out["frame_names"] = [str(s) for s in frame.index]
        out["frame_columns"] = [str(s) for s in frame.columns]
    return out


def standard_calls(X):
    calls = [call(at, method) for at in AT for method in METHODS]
    calls += [call("all", method) for method in METHODS]
    for flags in [{"dummy": True}, {"count": True}, {"dummy": True, "count": True}]:
        for at in ["overall", "mean", "all"]:
            for method in ["dydx", "eydx"]:
                calls.append(call(at, method, **flags))
        # rejected: dyex / eyex and median / zero with discrete variables
        calls.append(call("overall", "eyex", **flags))
        calls.append(call("overall", "dyex", **flags))
        calls.append(call("median", "dydx", **flags))
        calls.append(call("zero", "eydx", **flags))
    k = X.shape[1]
    row = [float(v) for v in np.round(X.mean(0) + 0.5 * X.std(0), 3)]
    rows = [[float(v) for v in r] for r in X[::7][:5]]
    col = [float(v) for v in np.linspace(-1.0, 2.0, X.shape[0])]
    calls += [
        call("overall", "dydx", atexog={"dict": [[k - 1, [1.0]]]}),
        call("mean", "eydx", atexog={"dict": [[1, [row[1]]], [k - 1, [0.0]]]}),
        call("overall", "dyex", atexog={"dict": [[1, col]]}),
        call("median", "dydx", atexog={"dict": [[1, col]]}),
        call("zero", "dydx", atexog={"dict": [[0, [2.0]]]}),
        call("overall", "dydx", atexog={"dict": [[0, [2.0]]]}),
        call("overall", "dydx", atexog={"array": [row]}),
        call("mean", "eyex", atexog={"array": [row]}),
        call("overall", "eydx", atexog={"array": rows}),
        call("median", "dyex", atexog={"array": rows}),
        call("zero", "dydx", atexog={"array": rows}),
        call("all", "dydx", atexog={"array": rows}),
        call("overall", "dydx", atexog={"array": rows}, dummy=True, count=True),
        call("mean", "eydx", atexog={"dict": [[1, [row[1]]]]}, dummy=True),
        # rejected: an array with the wrong number of columns
        call("overall", "dydx", atexog={"array": [row[:-1]]}),
    ]
    return calls


def case(name, model, y, X, names=None, calls=None):
    res = model(y, X).fit(disp=0)
    calls = standard_calls(X) if calls is None else calls
    return name, {
        "model": "logit" if model is sm.Logit else "probit",
        "x": np.asarray(X, float).tolist(), "y": np.asarray(y, float).tolist(),
        "exog_names": list(res.model.exog_names), "params": ravel(res.params),
        "calls": [run_call(res, c) for c in calls],
    }


def cases():
    # Spector and Mazzeo: GPA (continuous), TUCE (a count) and PSI (binary), the data of the
    # marginal-effects examples in the statsmodels documentation.
    d = sm.datasets.spector.load_pandas()
    X = np.asarray(sm.add_constant(d.exog), float)
    y = np.asarray(d.endog, float)
    yield case("margeff_logit_spector", sm.Logit, y, X)
    yield case("margeff_probit_spector", sm.Probit, y, X)

    # Synthetic: the constant in the middle, a binary column, a count column (0 to 6) and
    # two continuous ones; no constant in the second design.
    rng = np.random.default_rng(137)
    n = 120
    x1 = rng.normal(size=n)
    dum = (rng.uniform(size=n) < 0.4).astype(float)
    cnt = rng.poisson(2.0, size=n).astype(float)
    x2 = rng.normal(1.0, 2.0, size=n)
    X2 = np.column_stack([x1, np.ones(n), dum, cnt, x2])
    lin = X2 @ np.array([0.8, -0.4, 0.9, 0.3, -0.35])
    y_logit = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-lin))).astype(float)
    y_probit = (lin + rng.normal(size=n) > 0).astype(float)
    yield case("margeff_logit_synthetic", sm.Logit, y_logit, X2)
    yield case("margeff_probit_synthetic", sm.Probit, y_probit, X2)
    Xn = np.column_stack([x1, dum, x2])
    yield case("margeff_logit_noconst", sm.Logit, y_logit, Xn)

    # Constant-only model: no effects (statsmodels returns empty arrays).
    c0 = [call(at, "dydx") for at in ["overall", "mean", "median", "zero"]] + [call("all", "eydx")]
    yield case("margeff_logit_const_only", sm.Logit, y_logit, np.ones((n, 1)), calls=c0)
    yield case("margeff_probit_const_only", sm.Probit, y_probit, np.ones((n, 1)), calls=c0)
