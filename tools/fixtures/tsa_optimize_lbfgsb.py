"""scipy's L-BFGS-B pieces that src/tsa/optimize.rs ports, on small deterministic problems.

* `dcsrch`: the trial steps of Moré and Thuente's line search on the six test functions of their
  paper (ACM TOMS 20, 1994, table 1 to 6), from four initial steps, with the paper's parameters
  and with those of L-BFGS-B's lnsrlb (ftol 1e-3, gtol 0.9, xtol 0.1). scipy's
  `scipy.optimize._dcsrch.DCSRCH` is the Python port of the same MINPACK-2 routine that
  `scipy/optimize/__lbfgsb.c` contains. Each record also says which of dcstep's four cases every
  step took, so the fixture shows that all four are covered.
* `fmin_l_bfgs_b` (statsmodels' optimizer) on Rosenbrock's function in 2 and 4 dimensions without
  bounds: its iterates, for comparison with our unbounded L-BFGS from the same start.
"""
import math

import numpy as np
from scipy.optimize import _dcsrch, fmin_l_bfgs_b

from fixtures.tsa_acf import clean


def phi(k, a):
    """Value and derivative of Moré-Thuente test function k (1-6) at step a."""
    if k == 1:
        b = 2.0
        return -a / (a * a + b), (a * a - b) / (a * a + b) ** 2
    if k == 2:
        b = 0.004
        return (a + b) ** 5 - 2 * (a + b) ** 4, 5 * (a + b) ** 4 - 8 * (a + b) ** 3
    if k == 3:
        b, l = 0.01, 39.0
        if a <= 1 - b:
            f0, g0 = 1 - a, -1.0
        elif a >= 1 + b:
            f0, g0 = a - 1, 1.0
        else:
            f0, g0 = (a - 1) ** 2 / (2 * b) + b / 2, (a - 1) / b
        c = 2 * (1 - b) / (l * math.pi)
        return f0 + c * math.sin(l * math.pi * a / 2), g0 + (1 - b) * math.cos(l * math.pi * a / 2)
    b1, b2 = {4: (0.001, 0.001), 5: (0.01, 0.001), 6: (0.001, 0.01)}[k]
    gam = lambda b: math.sqrt(1 + b * b) - b
    r1, r2 = math.sqrt((1 - a) ** 2 + b2 * b2), math.sqrt(a * a + b1 * b1)
    return gam(b1) * r1 + gam(b2) * r2, gam(b1) * (a - 1) / r1 + gam(b2) * a / r2


PAPER = {1: (1e-3, 0.1), 2: (1e-1, 0.1), 3: (1e-1, 0.1), 4: (1e-3, 1e-3), 5: (1e-3, 1e-3), 6: (1e-3, 1e-3)}
STARTS = [1e-3, 1e-1, 1e1, 1e3]


def dcstep_case(stx, fx, dx, sty, fy, dy, stp, fp, dp, brackt, stpmin, stpmax):
    if fp > fx:
        return 1
    if np.sign(dp) * np.sign(dx) < 0:
        return 2
    if abs(dp) < abs(dx):
        return 3
    return 4


def trace(k, ftol, gtol, xtol, stp):
    taken = []
    orig = _dcsrch.dcstep

    def spy(*args):
        taken.append(dcstep_case(*args))
        return orig(*args)

    _dcsrch.dcstep = spy
    try:
        ls = _dcsrch.DCSRCH(None, None, ftol, gtol, xtol, 0.0, 1e10)
        f0, g0 = phi(k, 0.0)
        steps = []
        stp, f, g, task = ls._iterate(stp, f0, g0, b"START")
        for _ in range(100):
            steps.append(stp)
            f, g = phi(k, stp)
            stp, f, g, task = ls._iterate(stp, f, g, b"FG")
            if task[:2] != b"FG":
                break
    finally:
        _dcsrch.dcstep = orig
    return {"function": k, "ftol": ftol, "gtol": gtol, "xtol": xtol, "steps": steps,
            "task": task.decode(), "dcstep_cases": taken}


def rosen(x):
    x = np.asarray(x, float)
    f = np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)
    g = np.zeros_like(x)
    g[:-1] = -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2 * (1 - x[:-1])
    g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return f, g


def lbfgsb(x0):
    path = []
    x, f, info = fmin_l_bfgs_b(rosen, np.asarray(x0, float), pgtol=1e-10, factr=10.0, maxiter=1000,
                               callback=lambda p: path.append(np.array(p)))
    return {"x0": x0, "pgtol": 1e-10, "factr": 10.0, "iterates": path, "x": x, "f": f,
            "nit": info["nit"], "warnflag": info["warnflag"]}


def cases():
    searches = []
    for k in range(1, 7):
        for ftol, gtol in (PAPER[k], (1e-3, 0.9)):
            for s in STARTS:
                searches.append(trace(k, ftol, gtol, 0.1, s))
    covered = {c for t in searches for c in t["dcstep_cases"]}
    assert covered == {1, 2, 3, 4}, covered
    runs = [lbfgsb([-1.2, 1.0]), lbfgsb([-1.2, 1.0, -1.2, 1.0])]
    yield "tsa_optimize_lbfgsb", clean({"searches": searches, "lbfgsb": runs})
