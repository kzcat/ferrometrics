"""OLS and WLS on designs large enough for the preconditioned SVD of `src/linalg.rs` (#20).

`linalg::svd` takes a different algorithm when `n >= 2 p` and `n p^2 >= 1e6`
(`PRECONDITION_WORK`); every other fixture is below that size. These cases are above it.

The designs are not stored: Python and Rust build them from the same rule, which gives the
same doubles bit for bit because every step is exact (integer arithmetic modulo 2^64, then
sums and products whose results fit in 53 bits):

* `u(i, j, seed)`: splitmix64 of `i * K1 + j * K2 + seed * K3 (mod 2^64)` (the constants
  below), its top 24 bits minus 2^23, divided by 2^23: a value in [-1, 1) with 24
  significant bits. `cat(i, j, seed, m)` is the same 64-bit hash modulo `m`.
* `x[i, 0] = 1`; `x[i, j] = u(i, j, seed)` for the other columns, unless the kind says
  otherwise:
  * `well`: nothing else (condition number about 1.1).
  * `ill`: the last column is `x[:, 1] + 2^-26 u(i, 50, seed)`, a near copy of column 1
    (exact: at most 50 significant bits; condition number about 1e8).
  * `rankdef`: columns 1..5 are the dummies of `cat(i, 60, seed, 5)` (a dummy trap with
    the constant), and the last column is `2 x[:, 6]` (a duplicate): rank `p - 2`.
* `y[i] = u(i, 99, seed) + 3 x[i, 1] - 2 x[i, 2] + x[i, 3]` (exact: at most 27 bits).
* `wls`: weights `w[i] = 1.5 + u(i, 98, seed)`, in [0.5, 2.5).
"""
import numpy as np
import statsmodels.api as sm

K1, K2, K3 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
M1, M2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB


def _hash(i, j, seed):
    with np.errstate(over="ignore"):
        z = i * np.uint64(K1) + np.uint64(j) * np.uint64(K2) + np.uint64(seed) * np.uint64(K3)
        z ^= z >> np.uint64(30)
        z *= np.uint64(M1)
        z ^= z >> np.uint64(27)
        z *= np.uint64(M2)
        z ^= z >> np.uint64(31)
    return z


def u(i, j, seed):
    top = (_hash(i, j, seed) >> np.uint64(40)).astype(np.int64) - 2**23
    return top.astype(float) / 2.0**23


def cat(i, j, seed, m):
    return (_hash(i, j, seed) % np.uint64(m)).astype(np.int64)


def design(kind, n, p, seed):
    i = np.arange(n, dtype=np.uint64)
    x = np.empty((n, p))
    x[:, 0] = 1.0
    for j in range(1, p):
        x[:, j] = u(i, j, seed)
    if kind == "ill":
        x[:, p - 1] = x[:, 1] + 2.0**-26 * u(i, 50, seed)
    if kind == "rankdef":
        c = cat(i, 60, seed, 5)
        for k in range(5):
            x[:, 1 + k] = (c == k).astype(float)
        x[:, p - 1] = 2.0 * x[:, 6]
    y = u(i, 99, seed) + 3.0 * x[:, 1] - 2.0 * x[:, 2] + x[:, 3]
    w = 1.5 + u(i, 98, seed)
    return x, y, w


def case(name, kind, n, p, seed, weighted=False):
    x, y, w = design(kind, n, p, seed)
    model = sm.WLS(y, x, weights=w) if weighted else sm.OLS(y, x)
    res = model.fit()
    s = np.linalg.svd(x if not weighted else x * np.sqrt(w)[:, None], compute_uv=False)
    return name, {
        "kind": kind, "n": n, "p": p, "seed": seed, "weighted": weighted,
        # the sum (mod 2^64) of the bit patterns of every entry, to check that the Rust
        # rule builds the same doubles
        "x_bits": str(int(x.view(np.uint64).sum(dtype=np.uint64))),
        "y_bits": str(int(y.view(np.uint64).sum(dtype=np.uint64))),
        "w_bits": str(int(w.view(np.uint64).sum(dtype=np.uint64))),
        "condition_number": float(s[0] / s[s > 1e-15 * s[0]][-1]),
        "rank": int(res.model.rank),
        "params": res.params.tolist(), "bse": res.bse.tolist(),
        "df_model": res.df_model, "df_resid": res.df_resid,
        "ssr": res.ssr, "llf": res.llf, "rsquared": res.rsquared,
    }


def cases():
    yield case("large_ols_well", "well", 5000, 16, 1)
    yield case("large_ols_ill", "ill", 5000, 16, 2)
    yield case("large_ols_rankdef", "rankdef", 5000, 17, 3)
    yield case("large_wls_well", "well", 5000, 16, 4, weighted=True)
