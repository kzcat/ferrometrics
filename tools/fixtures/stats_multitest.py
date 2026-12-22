"""p-value corrections: statsmodels.stats.multitest.multipletests (#38, #63).

One fixture per p-value vector. Each holds a list of `results`, one per call, with the
exact input of the call (`pvals` is sorted for `is_sorted=True`), so the Rust test replays
the call and compares `reject` exactly and the rest at relative 1e-7.

The methods of #38 are in the fixtures named `stats_multitest_<vector>`. The methods of #63
(fdr_tsbh, fdr_tsbky with `maxiter`, fdr_gbs) are in `stats_multitest_<vector>_fdr2` on the
same vectors, so that the fixtures of #38 are unchanged; a call with `maxiter` records it.
"""
import warnings

import numpy as np
from statsmodels.stats.multitest import fdrcorrection_twostage, multipletests

METHODS = ["bonferroni", "sidak", "holm-sidak", "holm", "simes-hochberg", "hommel", "fdr_bh", "fdr_by"]
# #63: the two-stage methods are called once per maxiter (the default 1, a single stage 0, 2 and
# full iteration -1); fdr_gbs ignores it.
TWO_STAGE = ["fdr_tsbh", "fdr_tsbky"]
MAXITERS = [0, 1, 2, -1]
# (is_sorted, returnsorted): the default call, the sorted order of the results, and sorted input.
MODES = [(False, False), (False, True), (True, False)]
ALPHAS = [0.05, 0.01, 0.1, 0.25]
FEW = [0.05, 0.25]


def one(pvals, method, alpha, is_sorted, returnsorted, maxiter=None):
    p = np.sort(np.asarray(pvals, float)) if is_sorted else np.asarray(pvals, float)
    kw = {} if maxiter is None else {"maxiter": maxiter}
    with warnings.catch_warnings():
        # the last stage of a full iteration divides by zero when every hypothesis is rejected
        warnings.simplefilter("ignore", RuntimeWarning)
        reject, corrected, a_sidak, a_bonf = multipletests(
            p, alpha=alpha, method=method, is_sorted=is_sorted, returnsorted=returnsorted, **kw
        )
    out = {
        "pvals": p.tolist(),
        "method": method,
        "alpha": alpha,
        "is_sorted": is_sorted,
        "returnsorted": returnsorted,
        "reject": [bool(r) for r in reject],
        "pvals_corrected": corrected.tolist(),
        "alphac_sidak": float(a_sidak),
        "alphac_bonf": float(a_bonf),
    }
    if maxiter is not None:
        out["maxiter"] = maxiter
    return out


def grid(pvals, alphas=ALPHAS, modes=MODES, methods=METHODS):
    return [one(pvals, m, a, s, r) for m in methods for a in alphas for s, r in modes]


def grid2(pvals, alphas=ALPHAS, modes=MODES, maxiters=MAXITERS, methods=None):
    """The methods of #63: fdr_gbs, and the two-stage methods for each maxiter."""
    out = []
    for a in alphas:
        for s, r in modes:
            if methods is None or "fdr_gbs" in methods:
                out.append(one(pvals, "fdr_gbs", a, s, r))
            for m in TWO_STAGE:
                if methods is None or m in methods:
                    out += [one(pvals, m, a, s, r, maxiter=k) for k in maxiters]
    return out


def vector_case(name, pvals, **kw):
    """Yield the fixture of the methods of #38 and the one of the methods of #63."""
    kw2 = {k: v for k, v in kw.items() if k != "methods"}  # `methods` restricts those of #38 only
    yield name, {"results": grid(pvals, **kw)}
    yield name + "_fdr2", {"results": grid2(pvals, **kw2)}


def chain_vectors():
    """p-values for which the second stage iterates several times (deterministic search).

    One vector per kind: a long chain of stages that ends with some hypotheses not rejected, and
    one that ends with every hypothesis rejected (the estimated number of true hypotheses is 0
    and the level of the last stage is infinite), for the bh and the bky variants.
    """
    want = {False: 5, True: 3}  # stages, by "ends with every hypothesis rejected"
    found = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed, m in enumerate(("bh", "bky"), start=63):  # each method has its own vectors
            rng = np.random.default_rng(seed)
            while sum(k[0] == m for k in found) < len(want):
                n = int(rng.integers(8, 40))
                k = int(rng.integers(1, n))
                p = np.sort(np.concatenate([rng.uniform(0, 0.03, size=k) ** 2, rng.uniform(size=n - k)]))
                _, _, m0, stages = fdrcorrection_twostage(p, 0.05, m, maxiter=-1, is_sorted=True)
                key = (m, m0 == 0)
                if key not in found and len(stages) >= want[m0 == 0]:
                    found[key] = rng.permutation(p).tolist()
    return found


def boundary_vector(alpha=0.05, n=6):
    """p-values equal to the thresholds of the step procedures, computed as statsmodels does.

    Bonferroni compares `p <= alpha / n`, Holm `p > alpha / (n - i)` and the Benjamini-Hochberg
    procedure `p <= (i + 1) / n * alpha`: both sides evaluate the same double operations, so a
    p-value exactly on the threshold is rejected by both. (Sidak and Holm-Sidak thresholds use
    `pow`, whose last bit is the C library's; none is put on that edge.)
    """
    return [alpha / n, alpha / (n - 1), alpha / (n - 2), (4 / n) * alpha, (5 / n) * alpha, 0.5]


def cases():
    rng = np.random.default_rng(38)

    small = [0.01, 0.04, 0.03, 0.005, 0.2, 0.5, 0.0008, 0.012]
    yield from vector_case("stats_multitest_small", small)
    # ties between neighbours and across the rejection boundary
    yield from vector_case("stats_multitest_ties", [0.01, 0.04, 0.04, 0.01, 0.2, 0.2, 0.2, 0.03, 0.04])
    # 0 and 1 (sidak's log1p(-1) is -inf, the corrected p-value is clipped at 1)
    yield from vector_case("stats_multitest_zero_one", [0.0, 0.001, 1.0, 0.5, 1.0, 0.0, 0.03])
    yield from vector_case("stats_multitest_all_ones", [1.0, 1.0, 1.0], alphas=FEW)
    yield from vector_case("stats_multitest_all_zeros", [0.0, 0.0, 0.0, 0.0], alphas=FEW)
    # a single value
    yield from vector_case("stats_multitest_single", [0.03], alphas=FEW)
    yield from vector_case("stats_multitest_single_zero", [0.0], alphas=FEW)
    yield from vector_case("stats_multitest_single_one", [1.0], alphas=FEW)
    yield from vector_case("stats_multitest_two", [0.03, 0.01], alphas=FEW)
    # every hypothesis rejected, none rejected
    yield from vector_case("stats_multitest_all_reject", [1e-6, 3e-7, 2e-5, 1e-9, 5e-6], alphas=FEW)
    yield from vector_case("stats_multitest_none_reject", [0.3, 0.9, 0.55, 0.7, 0.41, 0.95], alphas=FEW)
    # p-values on the thresholds (alpha = 0.05 is the first of ALPHAS); sorted and shuffled
    b = boundary_vector()
    yield from vector_case("stats_multitest_boundary", b, alphas=[0.05], methods=["bonferroni", "holm", "simes-hochberg", "hommel", "fdr_bh"])
    yield from vector_case("stats_multitest_boundary_shuffled", list(rng.permutation(b)), alphas=[0.05],
                      methods=["bonferroni", "holm", "simes-hochberg", "hommel", "fdr_bh"])
    # a mixed bag: a few real effects among nulls, as a test battery gives
    mixed = np.concatenate([rng.beta(0.2, 20, size=6), rng.uniform(size=24)])
    yield from vector_case("stats_multitest_mixed30", rng.permutation(mixed).tolist())
    yield from vector_case("stats_multitest_uniform12", rng.uniform(size=12).tolist())
    # sizes above numpy's pairwise-sum block of 128 (fdr_by sums 1 / i), hommel is quadratic
    big = np.concatenate([rng.beta(0.1, 30, size=40), rng.uniform(size=160)])
    yield from vector_case("stats_multitest_n200", rng.permutation(big).tolist(), alphas=[0.05],
                      modes=[(False, False), (True, False)])
    big = np.concatenate([rng.beta(0.1, 30, size=80), rng.uniform(size=320)])
    yield from vector_case("stats_multitest_n400", rng.permutation(big).tolist(), alphas=[0.05], modes=[(False, False)])

    # the two-stage methods on vectors where the second stage iterates (#63)
    for (m, all_rejected), p in chain_vectors().items():
        tag = "all_rejected" if all_rejected else "some_left"
        yield (f"stats_multitest_chain_{m}_{tag}_fdr2",
               {"results": grid2(p, alphas=[0.05, 0.1], maxiters=[0, 1, 2, 3, 5, -1, -2, 100])})

    # method aliases and case, as the statsmodels if-chain spells them
    p = [0.012, 0.3, 0.004, 0.041, 0.2, 0.02]
    aliases = [
        "b", "bonf", "bonferroni", "BONFERRONI", "s", "sidak", "h", "holm", "hs", "holm-sidak", "Holm-Sidak",
        "sh", "simes-hochberg", "ho", "hommel", "fdr_bh", "fdr_i", "fdr_p", "fdri", "fdrp", "FDR_BH",
        "fdr_by", "fdr_n", "fdr_c", "fdrn", "fdrcorr",
    ]
    yield "stats_multitest_aliases", {"results": [one(p, m, 0.05, False, False) for m in aliases]}
    aliases2 = ["fdr_tsbh", "fdr_2sbh", "FDR_TSBH", "fdr_tsbky", "fdr_2sbky", "fdr_twostage", "Fdr_TwoStage", "fdr_gbs", "FDR_GBS"]
    # no maxiter: the default of multipletests
    yield "stats_multitest_aliases_fdr2", {"results": [one(p, m, 0.05, False, False) for m in aliases2]}
