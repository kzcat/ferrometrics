# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1"]
# ///
"""100-digit Kalman filter of a SARIMAX (p,0,q)x(P,0,Q,s) model without trend or exog, exactly
initialized. Triage and test reference only (issue #94, findings/README.md (o)).

The transition matrix holds the float64 coefficients of the lag polynomial products, formed as
a float64 implementation forms them (statsmodels and ferrometrics agree: each coefficient of a
non-seasonal times a seasonal polynomial is one product). From there everything is exact to 100
digits: the stationary initialization solves the Kronecker system `(I - T (x) T) vec(P0) =
vec(sigma2 R R')`, and the filter is statsmodels' (Harvey form, no measurement error) with its
steady-state shortcut (the predicted covariance is frozen once the sum of squared changes is below
1e-19, as `kalman_filter` in src/tsa/statespace.rs describes).

    uv run tools/differential/kalman_mpref.py CASE.json p1 p2 ... [--grad]

CASE.json holds `x`, `order`, `seasonal_order` at the top level or under `input` (a line of the
differential harness, or one case of a fixture). Parameters are decimal strings in statsmodels'
order (ar, ma, seasonal ar, seasonal ma, sigma2). Prints JSON: `llf`, `llf_obs`, `F` (forecast
error variances) and the diagonal of `P0`. `--grad` adds the gradient of `llf` by central
differences of step 1e-40 in 100-digit arithmetic around the doubles, with the polynomial products formed in
mpmath (identical to the float64 ones when every product is exact, as for a non-seasonal model).
"""
import json
import sys

import mpmath as mp

mp.mp.dps = 100


def polymul(a, b, exact):
    out = [mp.mpf(0) if exact else 0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x != 0 and y != 0:
                out[i + j] += x * y
    return out


def build(order, sorder, params, exact=False):
    p, d, q = order
    P, D, Q, s = sorder
    if d or D:
        raise SystemExit("integrated models are not supported")
    conv = (lambda v: v) if exact else float
    params = list(params)
    k = 0
    ar = [conv(v) for v in params[k : k + p]]
    k += p
    ma = [conv(v) for v in params[k : k + q]]
    k += q
    sar = [conv(v) for v in params[k : k + P]]
    k += P
    sma = [conv(v) for v in params[k : k + Q]]
    k += Q
    one, zero = (mp.mpf(1), mp.mpf(0)) if exact else (1.0, 0.0)
    seas = lambda coefs, sign: [one] + sum(([zero] * (s - 1) + [sign * v] for v in coefs), [])
    arp = polymul([one] + [-v for v in ar], seas(sar, -1), exact)
    map_ = polymul([one] + ma, seas(sma, 1), exact)
    m = max(len(arp) - 1, len(map_))
    phi = [-v for v in arp[1:]] + [zero] * (m - len(arp) + 1)
    theta = map_ + [zero] * (m - len(map_))
    return m, [mp.mpf(v) for v in phi], [mp.mpf(v) for v in theta], mp.mpf(conv(params[k]))


def run(case, params, exact=False):
    inp = case.get("input", case)
    x = [mp.mpf(float(v)) for v in inp["x"]]  # the doubles, not the decimal strings
    m, phi, theta, sigma2 = build(inp["order"], inp["seasonal_order"], params, exact)
    T = mp.zeros(m, m)
    for i in range(m):
        T[i, 0] = phi[i]
        if i + 1 < m:
            T[i, i + 1] = 1
    R = mp.matrix(theta)
    Qm = R * R.T * sigma2
    n2 = m * m
    K = mp.eye(n2)
    for i in range(m):
        for j in range(m):
            for k in range(m):
                for l in range(m):
                    K[i * m + j, k * m + l] -= T[i, k] * T[j, l]
    vx = mp.lu_solve(K, mp.matrix([Qm[i // m, i % m] for i in range(n2)]))
    Pm = mp.matrix(m, m)
    for i in range(n2):
        Pm[i // m, i % m] = vx[i]
    a = mp.zeros(m, 1)
    llf, F = [], []
    conv = None
    for t, y in enumerate(x):
        f = Pm[0, 0] if conv is None else conv[0]
        v = y - a[0]
        F.append(f)
        llf.append(-(mp.log(2 * mp.pi) + mp.log(f) + v * v / f) / 2)
        pz = Pm[:, 0]
        a = T * (a + pz * (v / f))
        if conv is not None:
            pn = conv[1]
        else:
            pn = T * (Pm - pz * pz.T / f) * T.T + Qm
            if t >= 1:
                ss = mp.fsum((Pm[i, j] - pn[i, j]) ** 2 for i in range(m) for j in range(m))
                if ss < mp.mpf("1e-19"):
                    conv = (f, Pm.copy())
        Pm = pn
    return {
        "llf": mp.fsum(llf),
        "llf_obs": llf,
        "F": F,
        "P0_diag": [vx[i * m + i] for i in range(m)],
    }


def main():
    args = [a for a in sys.argv[1:] if a != "--grad"]
    case = json.loads(open(args[0]).read())
    if "cases" in case:
        case = case["cases"][0]
    params = args[1:]
    out = run(case, params)
    res = {k: (mp.nstr(v, 30) if not isinstance(v, list) else [mp.nstr(u, 30) for u in v])
           for k, v in out.items()}
    if "--grad" in sys.argv:
        h = mp.mpf("1e-40")
        grad = []
        for i in range(len(params)):
            up = [mp.mpf(float(v)) for v in params]
            dn = list(up)
            up[i] += h
            dn[i] -= h
            grad.append((run(case, up, True)["llf"] - run(case, dn, True)["llf"]) / (2 * h))
        res["grad"] = [mp.nstr(g, 30) for g in grad]
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
