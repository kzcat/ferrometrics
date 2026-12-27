# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "statsmodels==0.14.6",
#     "numpy==2.4.6",
#     "scipy==1.17.1",
#     "pandas==3.1.2",
#     "patsy==1.0.3",
# ]
# ///
"""Cases with a tiny auxiliary R-squared for the measurement of findings/README.md (t).

The generator draws a Breusch-Pagan, White or ARCH case with an auxiliary R-squared below 1e-9
about once in a thousand (the CI case that led here is 2.1e-10). To measure the error of both
libraries there, this script writes more of them, in the format of `gen.py` (statsmodels' own
results in `expected`, so the harness and `het_ess_ref.py` read them as any other case; not
meant for the nightly run):

    uv run tools/differential/het_ess_stress.py --model het_breuschpagan --src <dir>/het_breuschpagan.jsonl \\
        --cases 1500 --seed 7 --out <dir2>
    uv run tools/differential/het_ess_stress.py --model het_arch --cases 1500 --seed 7 --out <dir2>

Breusch-Pagan and White: a non-gray case of `--src` is taken and the explained part of the squared
residuals (the fit of `y = resid ** 2` on the auxiliary design) is multiplied by `t`, drawn
log-uniformly from 1e-5 to 1e-1; the residuals are the square roots of the new `y` (a case whose
`y` would be negative is dropped). The R-squared of the auxiliary regression falls by `t ** 2`,
the design, its conditioning and the scales stay. ARCH: normal series of 30 to 1200 values with
one lag, kept when the R-squared of the squares on their first lag is below 3e-7 (rejection
sampling: about 1 in 70 draws).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "models"))
sys.path.insert(0, str(HERE.parent))

import pinned_env  # noqa: E402
from common import design_info, enc, run_sm  # noqa: E402
from models.stats import het_white_ref_spread  # noqa: E402
from statsmodels.stats import diagnostic as dg  # noqa: E402

ENV = pinned_env.check()


def fields(lm, lmp, f, fp):
    return {"lm": np.asarray(lm), "lm_pvalue": np.asarray(lmp), "fvalue": np.asarray(f), "f_pvalue": np.asarray(fp)}


def aux_design(model, X):
    if model == "het_white":
        i0, i1 = np.triu_indices(X.shape[1])
        return X[:, i0] * X[:, i1]
    return X


def stress_squares(rng, model, case):
    inp = case["input"]
    e = np.array([float(v) for v in inp["resid"]])
    X = np.array([[float(v) for v in row] for row in inp["exog"]])
    y = e ** 2
    A = aux_design(model, X)
    fit = A @ np.linalg.lstsq(A, y, rcond=None)[0]
    t = 10.0 ** -rng.uniform(1, 5)
    y2 = y - (1 - t) * (fit - y.mean())
    if not np.all(y2 > 0) or not np.all(np.isfinite(y2)):
        return None
    return np.sqrt(y2), X, t


def build_squares(rng, model, case):
    s = stress_squares(rng, model, case)
    if s is None:
        return None
    e, X, t = s
    robust = bool(case["input"].get("robust", False))

    def go():
        if model == "het_breuschpagan":
            return fields(*dg.het_breuschpagan(e, X, robust=robust))
        return fields(*dg.het_white(e, X))

    expected, err = run_sm(go)
    meta = dict(case["meta"])
    meta["stress_t"] = t
    if model == "het_white" and expected is not None:
        spread = het_white_ref_spread(e, X)
        if spread is not None:
            meta["ref_spread"] = spread
    inp = {"resid": e, "exog": X}
    if model == "het_breuschpagan":
        inp["robust"] = robust
    return {"kind": case["kind"], "input": inp, "expected": expected, "sm_error": err, "meta": meta}


def build_arch(rng, index):
    for _ in range(100000):
        n = int(rng.integers(30, 1200))
        e = rng.normal(size=n)
        if rng.random() < 0.3:
            e = e * 10.0 ** rng.uniform(-6, 6)
        sq = e ** 2
        r2 = np.corrcoef(sq[1:], sq[:-1])[0, 1] ** 2
        if r2 < 3e-7:
            break
    else:
        return None
    ddof = 0 if rng.random() < 0.7 else int(rng.integers(0, 4))
    inp = {"resid": e, "nlags": 1, "ddof": ddof}
    expected, err = run_sm(lambda: fields(*dg.het_arch(e, nlags=1, ddof=ddof)))
    aux = np.c_[np.ones(n - 1), sq[:-1]]
    info = design_info(aux)
    meta = {"n": n, "maxlag": 1, "series": "normal", "gray": info["gray"], "m": n - 1, "cond": info["cond"],
            "rank": info["rank"], "stress_r2": float(r2)}
    return {"kind": "het_arch-normal", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["het_breuschpagan", "het_white", "het_arch"])
    ap.add_argument("--src", help="gen.py output of the model (Breusch-Pagan and White)")
    ap.add_argument("--cases", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    if a.model == "het_arch":
        while len(cases) < a.cases:
            c = build_arch(rng, len(cases))
            if c is not None:
                cases.append(c)
    else:
        src = [json.loads(l) for l in open(a.src)]
        src = [c for c in src if c["expected"] is not None and not c["meta"].get("gray")]
        rng.shuffle(src)
        for c in src:
            if len(cases) >= a.cases:
                break
            built = build_squares(rng, a.model, c)
            if built is not None:
                cases.append(built)
    with open(out / f"{a.model}.jsonl", "w") as fh:
        for i, c in enumerate(cases):
            line = {"model": a.model, "seed": a.seed, "index": i, "statsmodels": ENV["statsmodels"],
                    "environment": ENV, "kind": c["kind"], "input": c["input"], "expected": c["expected"],
                    "sm_error": c["sm_error"], "divergence": None, "meta": c["meta"]}
            fh.write(json.dumps(enc(line), separators=(",", ":")) + "\n")
    print(f"{a.model}: {len(cases)} stress cases written to {out}")


if __name__ == "__main__":
    main()
