"""Logit and Probit, including near-separation and separation."""
import numpy as np
import statsmodels.api as sm
from scipy import stats as sps

from common import collect_fields, design_info, draw_n, make_design, run_sm
from models.regression import draw_p


def build(rng, index, which):
    p = min(draw_p(rng), 8)
    n = draw_n(rng, p, hi=1500)
    if rng.random() < 0.7:
        n = max(n, 15 * p)  # most cases have enough data to be identified; the rest probe tiny n
    scales = str(rng.choice(["unit", "mixed", "extreme"], p=[0.6, 0.3, 0.1]))
    X, tags = make_design(rng, n, p, scales=scales)
    k = X.shape[1]
    beta = rng.normal(size=k)
    z = X @ beta
    z = (z - z.mean()) / (z.std() or 1.0)
    # signal strength: weak .. very strong (near / perfect separation)
    strength = float(10 ** rng.uniform(-1, 0.9)) if rng.random() < 0.85 else float(10 ** rng.uniform(0.9, 1.7))
    shift = float(rng.normal() * 0.5) if rng.random() < 0.7 else float(rng.choice([-4.0, 4.0]))  # rare outcomes
    eta = shift + strength * z
    if which == "logit":
        prob = 1.0 / (1.0 + np.exp(-np.clip(eta, -700, 700)))
    else:
        prob = sps.norm.cdf(eta)
    y = (rng.random(n) < prob).astype(float)
    mode = "random"
    r = rng.random()
    if r < 0.05:
        mode = "separated"  # sign of the signal decides y: complete separation
        y = (z > 0).astype(float)
    elif r < 0.08:
        mode = "constant_y"
        y = np.full(n, float(rng.integers(0, 2)))
    inp = {"y": y, "x": X, "alpha": 0.05}
    cls = sm.Logit if which == "logit" else sm.Probit

    def go():
        res = cls(y, X).fit(disp=0)
        ci = lambda: np.asarray(res.conf_int(0.05))  # noqa: E731
        fields, errs = collect_fields({
            "params": lambda: res.params, "bse": lambda: res.bse, "tvalues": lambda: res.tvalues,
            "pvalues": lambda: res.pvalues, "conf_int_lower": lambda: ci()[:, 0],
            "conf_int_upper": lambda: ci()[:, 1], "cov_params": lambda: res.cov_params(),
            "llf": lambda: res.llf, "llnull": lambda: res.llnull, "prsquared": lambda: res.prsquared,
            "llr": lambda: res.llr, "llr_pvalue": lambda: res.llr_pvalue, "aic": lambda: res.aic,
            "bic": lambda: res.bic, "df_model": lambda: res.df_model, "df_resid": lambda: res.df_resid,
            "nobs": lambda: res.nobs, "converged": lambda: float(res.mle_retvals["converged"]),
            "iterations": lambda: float(res.mle_retvals["iterations"]),
        })
        holder["errs"] = errs
        return fields

    holder = {}
    expected, err = run_sm(go)
    info = design_info(X)
    meta = {"n": n, "p": k, "cond": info["cond"], "rank": info["rank"], "gray": info["gray"],
            "mode": mode, "strength": strength, "scales": scales, **tags}
    if holder.get("errs"):
        meta["sm_field_errors"] = holder["errs"]
    if expected is not None:
        if not float(expected["converged"]):
            meta["gray"] = True
            meta["not_converged"] = True
        if float(expected["iterations"]) >= 20:
            # Newton needs 4-10 steps on a well-posed problem; 20+ means a long, ill-conditioned path
            meta["gray"] = True
            meta["long_path"] = True
        pr = np.asarray(expected["params"], float)
        sd = np.std(X, axis=0)
        bs = np.asarray(expected["bse"], float)
        if (not np.all(np.isfinite(pr)) or np.max(np.abs(pr) * np.where(sd > 0, sd, 1.0)) > 15
                or not np.all(np.isfinite(bs)) or np.max(bs * np.where(sd > 0, sd, 1.0)) > 1e3):
            # (quasi-)separation: the likelihood has no finite maximum, Newton's iterates run off
            # (statsmodels: NaN or a huge value that depends on where it stopped)
            meta["gray"] = True
            meta["separation"] = True
    if min(float(np.sum(y)), float(n - np.sum(y))) <= 5:
        meta["gray"] = True  # five or fewer events: quasi-separation, statsmodels' Newton may run off to a flat region
        meta["rare_outcome"] = True
    if info["rank"] <= 1:
        meta["err_ok"] = "llr_pvalue is NaN when df_model = 0 (documented, as in statsmodels)"
    if mode == "separated":
        meta["gray"] = True  # complete separation by construction: the iteration never converges to a point
    if info["rank"] < k:
        meta["gray"] = True  # singular Hessian: statsmodels' Newton step uses pinv with its own cut-off
        meta["rank_deficient"] = True
    if info["cond"] > 1e5:
        meta["gray"] = True
    if tags.get("collinear") == "fp":
        meta["gray"] = True
    return {"kind": f"{which}-{mode}", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


MODELS = {"logit": lambda rng, i: build(rng, i, "logit"), "probit": lambda rng, i: build(rng, i, "probit")}
