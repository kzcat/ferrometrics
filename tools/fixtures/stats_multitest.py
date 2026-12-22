"""p-value corrections: statsmodels.stats.multitest.multipletests (methods in scope of #38).

One fixture per p-value vector. Each holds a list of `results`, one per call, with the
exact input of the call (`pvals` is sorted for `is_sorted=True`), so the Rust test replays
the call and compares `reject` exactly and the rest at relative 1e-7.

The two-stage methods (fdr_tsbh, fdr_tsbky, fdr_gbs) are not covered.
"""
import numpy as np
from statsmodels.stats.multitest import multipletests

METHODS = ["bonferroni", "sidak", "holm-sidak", "holm", "simes-hochberg", "hommel", "fdr_bh", "fdr_by"]
# (is_sorted, returnsorted): the default call, the sorted order of the results, and sorted input.
MODES = [(False, False), (False, True), (True, False)]
ALPHAS = [0.05, 0.01, 0.1, 0.25]
FEW = [0.05, 0.25]


def one(pvals, method, alpha, is_sorted, returnsorted):
    p = np.sort(np.asarray(pvals, float)) if is_sorted else np.asarray(pvals, float)
    reject, corrected, a_sidak, a_bonf = multipletests(
        p, alpha=alpha, method=method, is_sorted=is_sorted, returnsorted=returnsorted
    )
    return {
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


def grid(pvals, alphas=ALPHAS, modes=MODES, methods=METHODS):
    return [one(pvals, m, a, s, r) for m in methods for a in alphas for s, r in modes]


def vector_case(name, pvals, **kw):
    return name, {"results": grid(pvals, **kw)}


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
    yield vector_case("stats_multitest_small", small)
    # ties between neighbours and across the rejection boundary
    yield vector_case("stats_multitest_ties", [0.01, 0.04, 0.04, 0.01, 0.2, 0.2, 0.2, 0.03, 0.04])
    # 0 and 1 (sidak's log1p(-1) is -inf, the corrected p-value is clipped at 1)
    yield vector_case("stats_multitest_zero_one", [0.0, 0.001, 1.0, 0.5, 1.0, 0.0, 0.03])
    yield vector_case("stats_multitest_all_ones", [1.0, 1.0, 1.0], alphas=FEW)
    yield vector_case("stats_multitest_all_zeros", [0.0, 0.0, 0.0, 0.0], alphas=FEW)
    # a single value
    yield vector_case("stats_multitest_single", [0.03], alphas=FEW)
    yield vector_case("stats_multitest_single_zero", [0.0], alphas=FEW)
    yield vector_case("stats_multitest_single_one", [1.0], alphas=FEW)
    yield vector_case("stats_multitest_two", [0.03, 0.01], alphas=FEW)
    # every hypothesis rejected, none rejected
    yield vector_case("stats_multitest_all_reject", [1e-6, 3e-7, 2e-5, 1e-9, 5e-6], alphas=FEW)
    yield vector_case("stats_multitest_none_reject", [0.3, 0.9, 0.55, 0.7, 0.41, 0.95], alphas=FEW)
    # p-values on the thresholds (alpha = 0.05 is the first of ALPHAS); sorted and shuffled
    b = boundary_vector()
    yield vector_case("stats_multitest_boundary", b, alphas=[0.05], methods=["bonferroni", "holm", "simes-hochberg", "hommel", "fdr_bh"])
    yield vector_case("stats_multitest_boundary_shuffled", list(rng.permutation(b)), alphas=[0.05],
                      methods=["bonferroni", "holm", "simes-hochberg", "hommel", "fdr_bh"])
    # a mixed bag: a few real effects among nulls, as a test battery gives
    mixed = np.concatenate([rng.beta(0.2, 20, size=6), rng.uniform(size=24)])
    yield vector_case("stats_multitest_mixed30", rng.permutation(mixed).tolist())
    yield vector_case("stats_multitest_uniform12", rng.uniform(size=12).tolist())
    # sizes above numpy's pairwise-sum block of 128 (fdr_by sums 1 / i), hommel is quadratic
    big = np.concatenate([rng.beta(0.1, 30, size=40), rng.uniform(size=160)])
    yield vector_case("stats_multitest_n200", rng.permutation(big).tolist(), alphas=[0.05],
                      modes=[(False, False), (True, False)])
    big = np.concatenate([rng.beta(0.1, 30, size=80), rng.uniform(size=320)])
    yield vector_case("stats_multitest_n400", rng.permutation(big).tolist(), alphas=[0.05], modes=[(False, False)])

    # method aliases and case, as the statsmodels if-chain spells them
    p = [0.012, 0.3, 0.004, 0.041, 0.2, 0.02]
    aliases = [
        "b", "bonf", "bonferroni", "BONFERRONI", "s", "sidak", "h", "holm", "hs", "holm-sidak", "Holm-Sidak",
        "sh", "simes-hochberg", "ho", "hommel", "fdr_bh", "fdr_i", "fdr_p", "fdri", "fdrp", "FDR_BH",
        "fdr_by", "fdr_n", "fdr_c", "fdrn", "fdrcorr",
    ]
    yield "stats_multitest_aliases", {"results": [one(p, m, 0.05, False, False) for m in aliases]}
