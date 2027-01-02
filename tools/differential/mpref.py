# /// script
# requires-python = ">=3.10"
# dependencies = ["mpmath==1.4.1", "numpy"]
# ///
"""High-precision reference for linear-regression cases (OLS/WLS/GLS, full-rank designs).

Used to decide who is right when ferrometrics and statsmodels disagree on an
ill-conditioned design:

    uv run tools/differential/mpref.py <dir>/ols.jsonl <line-number>

Prints params / bse / cov_params (for the case's cov_type) at 60 digits next to statsmodels'
recorded values. Not part of the nightly run.
"""
import json
import sys

import mpmath as mp

mp.mp.dps = 60


def M(rows):
    return mp.matrix([[mp.mpf(v) for v in r] for r in rows])


def cluster_cov(X, e, XtXi, inp):
    """`cov_cluster` (one-way) or `cov_cluster_2groups` of statsmodels at 60 digits."""
    n, k = X.rows, X.cols

    def one(labels):
        sums = {}
        for i, lab in enumerate(labels):
            v = sums.setdefault(lab, mp.zeros(k, 1))
            for j in range(k):
                v[j] += X[i, j] * e[i]
        S = mp.zeros(k, k)
        for v in sums.values():
            S += v * v.T
        cov = XtXi * S * XtXi
        if inp["use_correction"]:
            g = len(sums)
            cov *= mp.mpf(g) / (g - 1) * (mp.mpf(n) - 1) / (n - k)
        return cov

    if "groups" in inp:
        return one(inp["groups"])
    g0, g1 = inp["groups0"], inp["groups1"]
    return one(g0) + one(g1) - one(list(zip(g0, g1)))


def reference(c):
    """60-digit `beta`, `cov` (the case's cov_type), residuals `e` and leverages `H` of the
    weighted problem of a case (`X` and `y` are the weighted ones)."""
    inp = c["input"]
    X = M(inp["x"])
    y = mp.matrix([mp.mpf(v) for v in inp["y"]])
    n, k = X.rows, X.cols
    model = c["kind"].split("-")[0]
    if model == "wls":
        sw = [mp.sqrt(mp.mpf(w)) for w in inp["weights"]]
        X = mp.matrix([[X[i, j] * sw[i] for j in range(k)] for i in range(n)])
        y = mp.matrix([y[i] * sw[i] for i in range(n)])
    elif model == "gls":
        S = M(inp["sigma"])
        L = mp.cholesky(S)
        Li = L ** -1
        X, y = Li * X, Li * y
    XtXi = (X.T * X) ** -1
    beta = XtXi * (X.T * y)
    e = y - X * beta
    ct = inp["cov_type"]
    if ct == "nonrobust":
        scale = sum(v * v for v in e) / (n - k)
        cov = XtXi * scale
    else:
        H = [sum(X[i, j] * (XtXi * X[i, :].T)[j] for j in range(k)) for i in range(n)]
        if ct.startswith("hc"):
            p = int(ct[2])
            w = [e[i] ** 2 / (1 if p < 2 else (1 - H[i]) ** (p - 1)) * (mp.mpf(n) / (n - k) if p == 1 else 1) for i in range(n)]
            if p == 2:
                w = [e[i] ** 2 / (1 - H[i]) for i in range(n)]
            if p == 3:
                w = [e[i] ** 2 / (1 - H[i]) ** 2 for i in range(n)]
            if p == 0:
                w = [e[i] ** 2 for i in range(n)]
            if p == 1:
                w = [e[i] ** 2 * mp.mpf(n) / (n - k) for i in range(n)]
            S = X.T * mp.diag(w) * X
        elif ct in ("cluster", "cluster2"):
            S = None  # the covariance is built below, per clustering
        else:
            L_ = int(inp["maxlags"])
            xu = mp.matrix([[X[i, j] * e[i] for j in range(k)] for i in range(n)])
            S = xu.T * xu
            for lag in range(1, min(L_, n - 1) + 1):
                wt = 1 - mp.mpf(lag) / (L_ + 1)
                G = xu[lag:, :].T * xu[: n - lag, :]
                S += wt * (G + G.T)
            if inp["use_correction"]:
                S *= mp.mpf(n) / (n - k)
        if S is not None:
            cov = XtXi * S * XtXi
        else:
            cov = cluster_cov(X, e, XtXi, inp)
    return {"X": X, "y": y, "n": n, "k": k, "model": model, "beta": beta, "cov": cov, "e": e,
            "H": None if ct == "nonrobust" else H}


def main(path, line):
    with open(path) as fh:
        for i, l in enumerate(fh, 1):
            if i == line:
                c = json.loads(l)
                break
    inp, ex = c["input"], c["expected"]
    ct = inp["cov_type"]
    r = reference(c)
    X, n, k, model, beta, cov = r["X"], r["n"], r["k"], r["model"], r["beta"], r["cov"]
    # robust F test of all slopes (only when there is an explicit constant column or none)
    const_idx = [j for j in range(k) if all(X[i, j] == X[0, j] for i in range(n)) and X[0, j] != 0] if model == "ols" else []
    idx = [j for j in range(k) if j not in const_idx[:1]]
    if idx and ct != "nonrobust":
        b = mp.matrix([beta[j] for j in idx])
        V = mp.matrix([[cov[i, j] for j in idx] for i in idx])
        try:
            F = (b.T * (V ** -1) * b)[0] / len(idx)
            print("fvalue", mp.nstr(F, 15), ex["fvalue"], "(slopes only; valid for OLS with explicit constant or no constant)")
        except ZeroDivisionError:  # a cluster covariance with fewer than len(idx) + 1 clusters
            print("fvalue: the covariance of the slopes is singular, the F statistic is not defined")
    print("param  truth | statsmodels | rust(see report)")
    for j in range(k):
        print(j, "params", mp.nstr(beta[j], 15), ex["params"][j] if isinstance(ex["params"], list) else ex["params"])
    for j in range(k):
        print(j, "bse   ", mp.nstr(mp.sqrt(cov[j, j]), 15), ex["bse"][j])
    # cov_params next to statsmodels' entries (row-major); an entry that is 0 in exact
    # arithmetic shows the size of the rounding noise of the recorded value
    for i in range(k):
        for j in range(k):
            sm_v = ex["cov_params"][i][j] if isinstance(ex["cov_params"][0], list) else ex["cov_params"][i * k + j]
            print(i, j, "cov_params", mp.nstr(cov[i, j], 15), sm_v)
    if ct in ("cluster", "cluster2"):
        for j in range(k):
            print(j, "cov_params diagonal", mp.nstr(cov[j, j], 15), ex["cov_params"][j][j])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
