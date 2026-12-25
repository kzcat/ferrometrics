//! Distribution functions and a root finder for [`super::proportion`]: the beta and
//! binomial distributions at scipy's precision, `norm.isf` and `scipy.optimize.brentq`.
//!
//! statrs' regularized incomplete beta function loses digits for large shape parameters
//! (its prefactor is a difference of `ln_gamma` values, so the error grows like
//! `1e-16 * (a + b)`, and its continued fraction stops after 140 terms), and its beta
//! quantile is off by up to 1e-3 for quantiles close to 0. The functions here keep the
//! prefactor in the saddle-point form of Loader (2000), "Fast and accurate computation of
//! binomial probabilities" (`stirlerr` and `bd0`), which is accurate for any shape, and solve quantiles with a safeguarded Newton iteration on
//! the tails, so that confidence limits agree with scipy to 1e-9 or better. The tests compare
//! each function with scipy 1.17.1 (`tests/fixtures/stats_proportion_special.json`).

use statrs::distribution::{ContinuousCDF, Normal};
use statrs::function::gamma::ln_gamma;

use crate::error::{Error, Result};

const LN_2PI: f64 = 1.837_877_066_409_345_5;

/// Below this `x`, and where the double result may have lost digits (`DD_LOSS`), the upper tail
/// is computed in double-double arithmetic (see [`beta_cf_dd`]).
const DD_BELOW: f64 = 0.25;
/// The upper tail is redone in double-double arithmetic when `pdf / tail` exceeds this: the
/// double result has then lost about `1e-16 * DD_LOSS` of relative accuracy, 1e-13 here.
const DD_LOSS: f64 = 1e3;
/// A quantile target `p >= 1 - FLIP_TAIL` is solved on the complementary tail (see `beta_quantile`).
const FLIP_TAIL: f64 = 1e-4;

/// Error of Stirling's formula, `ln Gamma(z + 1) - ((z + 1/2) ln z - z + ln(2 pi) / 2)`, for `z > 0`.
fn stirlerr(z: f64) -> f64 {
    if z < 30.0 {
        // Absolute error about 1e-14, which is all that `ln P` below needs.
        return ln_gamma(z + 1.0) - (z + 0.5) * z.ln() + z - 0.5 * LN_2PI;
    }
    const S0: f64 = 1.0 / 12.0;
    const S1: f64 = 1.0 / 360.0;
    const S2: f64 = 1.0 / 1260.0;
    const S3: f64 = 1.0 / 1680.0;
    const S4: f64 = 1.0 / 1188.0;
    let zz = z * z;
    (S0 - (S1 - (S2 - (S3 - S4 / zz) / zz) / zz) / zz) / z
}

/// Deviance term `x ln(x / np) + np - x`, without cancellation when `x` is close to `np`.
/// Close to `np` it is summed as the series `d v + 2 x (v^3 / 3 + v^5 / 5 + ...)` with
/// `d = x - np` and `v = d / (x + np)` (Loader, 2000).
fn bd0(x: f64, np: f64) -> f64 {
    let d = x - np;
    if d.abs() >= 0.1 * (x + np) {
        return x * (x / np).ln() + np - x;
    }
    let v = d / (x + np);
    let v2 = v * v;
    let mut sum = d * v;
    let mut power = 2.0 * x * v; // 2 x v^(2j - 1), before the first multiplication
    for j in 1..1000 {
        power *= v2;
        let next = sum + power / f64::from(2 * j + 1);
        if next == sum {
            break;
        }
        sum = next;
    }
    sum
}

/// `ln(x^a (1 - x)^b / B(a, b))` for `a, b > 0` and `0 < x < 1`.
fn ln_beta_prefactor(a: f64, b: f64, x: f64) -> f64 {
    let n = a + b;
    let y = 1.0 - x;
    stirlerr(n) - stirlerr(a) - stirlerr(b) - bd0(a, n * x) - bd0(b, n * y)
        + 0.5 * (a.ln() + b.ln() - n.ln() - LN_2PI)
}

/// Double-double arithmetic (about 106 bits), for the one place where a double is not enough:
/// the continued fraction of the upper tail at a small `x` (see [`beta_cf_dd`]).
mod dd {
    /// `hi + lo` with `|lo| <= ulp(hi) / 2`.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Dd {
        pub(super) hi: f64,
        pub(super) lo: f64,
    }

    /// Exact sum `a + b = s + e` (Knuth).
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let bb = s - a;
        (s, (a - (s - bb)) + (b - bb))
    }

    /// Exact sum for `|a| >= |b|` (Dekker).
    fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        (s, b - (s - a))
    }

    /// Exact product `a * b = p + e`.
    fn two_prod(a: f64, b: f64) -> (f64, f64) {
        let p = a * b;
        (p, a.mul_add(b, -p))
    }

    impl Dd {
        pub(super) fn new(x: f64) -> Dd {
            Dd { hi: x, lo: 0.0 }
        }

        /// The exact sum of two doubles.
        pub(super) fn sum(a: f64, b: f64) -> Dd {
            let (hi, lo) = two_sum(a, b);
            Dd { hi, lo }
        }

        pub(super) fn to_f64(self) -> f64 {
            self.hi + self.lo
        }

        pub(super) fn add(self, o: Dd) -> Dd {
            let (s1, s2) = two_sum(self.hi, o.hi);
            let (t1, t2) = two_sum(self.lo, o.lo);
            let (s1, s2) = quick_two_sum(s1, s2 + t1);
            let (hi, lo) = quick_two_sum(s1, s2 + t2);
            Dd { hi, lo }
        }

        pub(super) fn add_f64(self, b: f64) -> Dd {
            let (s1, s2) = two_sum(self.hi, b);
            let (hi, lo) = quick_two_sum(s1, s2 + self.lo);
            Dd { hi, lo }
        }

        pub(super) fn neg(self) -> Dd {
            Dd {
                hi: -self.hi,
                lo: -self.lo,
            }
        }

        pub(super) fn mul(self, o: Dd) -> Dd {
            let (p1, p2) = two_prod(self.hi, o.hi);
            let (hi, lo) = quick_two_sum(p1, p2 + (self.hi * o.lo + self.lo * o.hi));
            Dd { hi, lo }
        }

        pub(super) fn mul_f64(self, b: f64) -> Dd {
            let (p1, p2) = two_prod(self.hi, b);
            let (hi, lo) = quick_two_sum(p1, p2 + self.lo * b);
            Dd { hi, lo }
        }

        /// `self / o`, to the precision of a double-double (long division in three steps).
        pub(super) fn div(self, o: Dd) -> Dd {
            let q1 = self.hi / o.hi;
            let r = self.add(o.mul_f64(q1).neg());
            let q2 = r.hi / o.hi;
            let r = r.add(o.mul_f64(q2).neg());
            let q3 = r.hi / o.hi;
            let (s, e) = quick_two_sum(q1, q2);
            Dd { hi: s, lo: e }.add_f64(q3)
        }
    }
}

/// Continued fraction of the incomplete beta function (modified Lentz).
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    const FPMIN: f64 = f64::MIN_POSITIVE / f64::EPSILON;
    const MAX_ITER: u32 = 2_000_000;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_ITER {
        let m = f64::from(m);
        let m2 = 2.0 * m;
        let mut aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 2.0 * f64::EPSILON {
            break;
        }
    }
    h
}

/// [`beta_cf`] in double-double arithmetic, for the argument `y` given as a double-double
/// (`y = 1 - x` for a small `x`, which a double cannot hold).
///
/// The upper tail of a beta distribution at a small `x` far above its mean (`a` of a few and
/// `b` of 1e9 or more, say) is `p * cf / b` with `cf` evaluated at `1 - x`. There the first
/// denominator `1 - (a + b) y / (b + 1)` is of order `x`, so `y` rounded to a double, and each
/// rounding in the recurrence, cost `1e-16 / x` of relative accuracy (4e-7 at `x = 2.5e-10`).
/// With every quantity held to 106 bits (and `a + b`, `a + 1` and the like summed exactly) that
/// loss is `1e-32 / x`, which is far below a double's rounding for any `x` above 1e-16.
fn beta_cf_dd(a: f64, b: f64, y: dd::Dd) -> f64 {
    use dd::Dd;
    const FPMIN: f64 = f64::MIN_POSITIVE / f64::EPSILON;
    const MAX_ITER: u32 = 2_000_000;
    let guard = |v: Dd| {
        if v.hi.abs() < FPMIN {
            Dd::new(FPMIN)
        } else {
            v
        }
    };
    let one = Dd::new(1.0);
    let qab = Dd::sum(a, b);
    let qap = Dd::sum(a, 1.0);
    let qam = Dd::sum(a, -1.0);
    let mut c = one;
    let mut d = guard(one.add(qab.mul(y).div(qap).neg()));
    d = one.div(d);
    let mut h = d;
    for m in 1..=MAX_ITER {
        let m = f64::from(m);
        let m2 = 2.0 * m;
        // m (b - m) y / ((a - 1 + 2m) (a + 2m))
        let num = Dd::sum(b, -m).mul_f64(m).mul(y);
        let den = qam.add_f64(m2).mul(Dd::sum(a, m2));
        let mut aa = num.div(den);
        d = guard(one.add(aa.mul(d)));
        c = guard(one.add(aa.div(c)));
        d = one.div(d);
        h = h.mul(d).mul(c);
        // -(a + m) (a + b + m) y / ((a + 2m) (a + 1 + 2m))
        let num = Dd::sum(a, m).mul(qab.add_f64(m)).mul(y);
        let den = Dd::sum(a, m2).mul(qap.add_f64(m2));
        aa = num.div(den).neg();
        d = guard(one.add(aa.mul(d)));
        c = guard(one.add(aa.div(c)));
        d = one.div(d);
        let del = d.mul(c);
        h = h.mul(del);
        if (del.hi - 1.0).abs() <= 2.0 * f64::EPSILON && del.lo.abs() <= 2.0 * f64::EPSILON {
            break;
        }
    }
    h.to_f64()
}

/// Lower tail, upper tail and density of the beta distribution with shapes `a, b > 0` at `x`.
/// Each tail is computed directly, so the small one keeps its relative accuracy.
fn beta_eval(a: f64, b: f64, x: f64) -> (f64, f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0, if a < 1.0 { f64::INFINITY } else { 0.0 });
    }
    if x >= 1.0 {
        return (1.0, 0.0, if b < 1.0 { f64::INFINITY } else { 0.0 });
    }
    // A shape equal to 1 is a power, which Boost (scipy) computes with `pow`: exact where the
    // continued fraction is not (for `n = 1` or the end points of the binomial cdf), and a
    // root finder on the exact test is sensitive to that rounding.
    if a == 1.0 {
        // `1 - x` is rounded, which is harmless for a small power and ruins a large one.
        let upper = if b <= 64.0 && b.fract() == 0.0 {
            (1.0 - x).powf(b)
        } else {
            (b * (-x).ln_1p()).exp()
        };
        let lower = -(b * (-x).ln_1p()).exp_m1();
        return (lower, upper, b * (1.0 - x).powf(b - 1.0));
    }
    if b == 1.0 {
        let lower = x.powf(a);
        let upper = -(a * x.ln()).exp_m1();
        return (lower, upper, a * x.powf(a - 1.0));
    }
    let p = ln_beta_prefactor(a, b, x).exp();
    let pdf = p / (x * (1.0 - x));
    if x < (a + 1.0) / (a + b + 2.0) {
        let lower = (p * beta_cf(a, b, x) / a).min(1.0);
        (lower, 1.0 - lower, pdf)
    } else {
        let mut upper = (p * beta_cf(b, a, 1.0 - x) / b).min(1.0);
        // `1 - x` is rounded to a double, which moves the tail by `1e-16 * pdf / tail` of
        // itself (`pdf * (1 - x) / tail` is the elasticity of the tail in `1 - x`). Where that is
        // above DD_LOSS * 1e-16, as for a small `x` far above the mean of a distribution with a
        // huge `b`, redo the continued fraction with the digits of `1 - x` kept (see
        // `beta_cf_dd`). Elsewhere the double result stands, bit for bit.
        if x < DD_BELOW && pdf > DD_LOSS * upper {
            upper = (p * beta_cf_dd(b, a, dd::Dd::sum(1.0, -x)) / b).min(1.0);
        }
        (1.0 - upper, upper, pdf)
    }
}

/// `scipy.stats.beta.cdf(x, a, b)`.
#[cfg(test)]
pub(crate) fn beta_cdf(x: f64, a: f64, b: f64) -> f64 {
    beta_eval(a, b, x).0
}

/// `scipy.stats.beta.ppf(q, a, b)` for `0 <= q <= 1` and shapes `a, b > 0`.
pub(crate) fn beta_ppf(q: f64, a: f64, b: f64) -> f64 {
    beta_quantile(q, a, b, false)
}

/// `scipy.stats.beta.isf(q, a, b)` for `0 <= q <= 1` and shapes `a, b > 0`.
pub(crate) fn beta_isf(q: f64, a: f64, b: f64) -> f64 {
    beta_quantile(q, a, b, true)
}

/// The `x` with lower tail (`upper = false`) or upper tail (`upper = true`) equal to `p`.
/// A safeguarded Newton iteration on the tail that is not close to 1, so that a quantile
/// next to 0 or 1 keeps its relative accuracy.
fn beta_quantile(p: f64, a: f64, b: f64, upper: bool) -> f64 {
    if p <= 0.0 {
        return if upper { 1.0 } else { 0.0 };
    }
    if p >= 1.0 {
        return if upper { 0.0 } else { 1.0 };
    }
    // A target within `FLIP_TAIL` of 1 is the complement of a small tail, `1 - p` exactly in a
    // double. Solve for that tail: the residual `1 - tail - p` would lose `1e-16 / (1 - p)` of the
    // tail's accuracy, 2e-10 for `alpha = 1e-6` (the upper limit of `jeffreys` is the quantile at
    // `q = 1 - alpha / 2`). Not for a larger tail (alpha above 2e-4), where the two forms agree
    // to rounding (measured against mpmath in the tests) and the old one stays bit for bit.
    if p >= 1.0 - FLIP_TAIL {
        return beta_quantile(1.0 - p, a, b, !upper);
    }
    // Residual of the tail equation, increasing in `x`, and its derivative.
    let resid = |x: f64| -> (f64, f64) {
        let (lower, up, pdf) = beta_eval(a, b, x);
        if upper {
            (p - up, pdf)
        } else {
            (lower - p, pdf)
        }
    };
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    // Start from the mean, then let the iteration find its way.
    let mut x = a / (a + b);
    let mut dx_old = 1.0_f64;
    let mut dx = 1.0_f64;
    let (mut f, mut df) = resid(x);
    for _ in 0..4000 {
        if f == 0.0 {
            return x;
        }
        if f < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let newton_ok = df.is_finite()
            && df > 0.0
            && {
                let nx = x - f / df;
                nx > lo && nx < hi
            }
            && (2.0 * f).abs() <= (dx_old * df).abs();
        dx_old = dx;
        let nx = if newton_ok {
            dx = f / df;
            x - dx
        } else {
            // Bisect; on a log scale while the bracket spans orders of magnitude.
            let mid = if lo > 0.0 && hi / lo > 4.0 {
                (lo * hi).sqrt()
            } else if lo == 0.0 && hi > 1e-300 {
                0.5 * hi
            } else {
                0.5 * (lo + hi)
            };
            dx = mid - x;
            mid
        };
        let done = (nx - x).abs() <= 4.0 * f64::EPSILON * nx.abs() || nx == x;
        x = nx;
        if done || hi - lo <= 2.0 * f64::EPSILON * hi {
            return x;
        }
        (f, df) = resid(x);
    }
    x
}

/// `scipy.stats.binom.pmf(k, n, p)` for integer `0 <= k <= n` (the saddle-point formula of
/// Loader, 2000).
pub(crate) fn binom_pmf(k: f64, n: f64, p: f64) -> f64 {
    if k < 0.0 || k > n {
        return 0.0;
    }
    let q = 1.0 - p;
    if p == 0.0 {
        return if k == 0.0 { 1.0 } else { 0.0 };
    }
    if q == 0.0 {
        return if k == n { 1.0 } else { 0.0 };
    }
    // Boost (scipy) computes the two end points with `pow`, which is exact for `n = 1`:
    // root finding on the p-value then sees the same rounding as in scipy.
    if k == 0.0 {
        return q.powf(n);
    }
    if k == n {
        return p.powf(n);
    }
    let lc = stirlerr(n) - stirlerr(k) - stirlerr(n - k) - bd0(k, n * p) - bd0(n - k, n * q);
    let lf = LN_2PI + k.ln() + (-k / n).ln_1p();
    (lc - 0.5 * lf).exp()
}

/// `scipy.stats.binom.cdf(k, n, p)` for integer `k` and `n >= 1`, `0 <= p <= 1`.
pub(crate) fn binom_cdf(k: f64, n: f64, p: f64) -> f64 {
    if k < 0.0 {
        return 0.0;
    }
    if k >= n {
        return 1.0;
    }
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return 0.0;
    }
    // P(X <= k) is the upper tail of Beta(k + 1, n - k) at p.
    beta_eval(k + 1.0, n - k, p).1
}

/// `scipy.stats.binom.sf(k, n, p)` for integer `k` and `n >= 1`, `0 <= p <= 1`.
pub(crate) fn binom_sf(k: f64, n: f64, p: f64) -> f64 {
    if k < 0.0 {
        return 1.0;
    }
    if k >= n {
        return 0.0;
    }
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    beta_eval(k + 1.0, n - k, p).0
}

/// `scipy.stats.norm.isf(q)` for `0 < q < 1`.
pub(crate) fn norm_isf(q: f64) -> f64 {
    let normal = Normal::standard();
    if q <= 0.5 {
        -normal.inverse_cdf(q)
    } else {
        normal.inverse_cdf(1.0 - q)
    }
}

/// `scipy.stats.binomtest(k, n, p).pvalue` (two-sided) for integers `0 <= k <= n`, `n >= 1`
/// and `0 <= p <= 1`.
pub(crate) fn binomtest_two_sided(k: i64, n: i64, p: f64) -> f64 {
    let (kf, nf) = (k as f64, n as f64);
    let d = binom_pmf(kf, nf, p);
    let rerr = 1.0 + 1e-7;
    let pn = p * nf;
    let pval = if kf == pn {
        1.0
    } else if kf < pn {
        let ix = binary_search_for_binom_tst(
            |x| -binom_pmf(x as f64, nf, p),
            -d * rerr,
            pn.ceil() as i64,
            n,
        );
        let y = n - ix + i64::from(d * rerr == binom_pmf(ix as f64, nf, p));
        binom_cdf(kf, nf, p) + binom_sf((n - y) as f64, nf, p)
    } else {
        let ix = binary_search_for_binom_tst(
            |x| binom_pmf(x as f64, nf, p),
            d * rerr,
            0,
            pn.floor() as i64,
        );
        let y = ix + 1;
        binom_cdf((y - 1) as f64, nf, p) + binom_sf(kf - 1.0, nf, p)
    };
    pval.min(1.0)
}

/// `scipy.stats._binomtest._binary_search_for_binom_tst`: the index `i` in `[lo, hi]` with
/// `a(i) <= d < a(i + 1)`, for `a` ascending.
fn binary_search_for_binom_tst(a: impl Fn(i64) -> f64, d: f64, mut lo: i64, mut hi: i64) -> i64 {
    while lo < hi {
        let mid = lo + (hi - lo).div_euclid(2);
        let midval = a(mid);
        if midval < d {
            lo = mid + 1;
        } else if midval > d {
            hi = mid - 1;
        } else {
            return mid;
        }
    }
    if a(lo) <= d { lo } else { lo - 1 }
}

/// `scipy.optimize.brentq(f, xa, xb, xtol=2e-12, rtol=8.881784197001252e-16, maxiter=100)`.
///
/// Fails like scipy: `f(xa)` and `f(xb)` of the same sign, a NaN function value, or no
/// convergence within 100 iterations.
pub(crate) fn brentq(mut f: impl FnMut(f64) -> f64, xa: f64, xb: f64) -> Result<f64> {
    const XTOL: f64 = 2e-12;
    const RTOL: f64 = 4.0 * f64::EPSILON;
    const MAXITER: usize = 100;
    let mut eval = |x: f64| -> Result<f64> {
        let v = f(x);
        if v.is_nan() {
            Err(Error::InvalidInput(format!(
                "the function value at x={x} is NaN; the root finder cannot continue"
            )))
        } else {
            Ok(v)
        }
    };
    let (mut xpre, mut xcur) = (xa, xb);
    let (mut xblk, mut fblk) = (0.0_f64, 0.0_f64);
    let (mut spre, mut scur) = (0.0_f64, 0.0_f64);
    let mut fpre = eval(xpre)?;
    let mut fcur = eval(xcur)?;
    if fpre == 0.0 {
        return Ok(xpre);
    }
    if fcur == 0.0 {
        return Ok(xcur);
    }
    if fpre.is_sign_negative() == fcur.is_sign_negative() {
        return Err(Error::InvalidInput(
            "f(a) and f(b) must have different signs".into(),
        ));
    }
    for _ in 0..MAXITER {
        if fpre != 0.0 && fcur != 0.0 && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (XTOL + RTOL * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return Ok(xcur);
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                // interpolate
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                // extrapolate
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        fcur = eval(xcur)?;
    }
    Err(Error::ConvergenceFailure {
        iterations: MAXITER,
    })
}

#[cfg(test)]
mod tests {
    //! Each function against scipy 1.17.1 (`tools/fixtures/stats_proportion.py`).
    //!
    //! Each tolerance is the measured worst relative error, rounded up; the comment at
    //! each use gives the measurement.

    use super::*;
    use serde_json::Value;

    fn fixture() -> Value {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/stats_proportion_special.json"
        );
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn f(v: &Value, key: &str) -> f64 {
        v[key].as_f64().unwrap_or_else(|| panic!("{key} in {v}"))
    }

    fn rel(got: f64, want: f64) -> f64 {
        if got == want {
            0.0
        } else {
            (got - want).abs() / want.abs()
        }
    }

    /// Report the worst relative error and fail above `tol`.
    fn check(label: &str, tol: f64, errors: &[(f64, String)]) {
        let worst = errors
            .iter()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .expect("no cases");
        eprintln!(
            "{label}: {} cases, worst relative error {:e} ({})",
            errors.len(),
            worst.0,
            worst.1
        );
        assert!(
            worst.0 <= tol,
            "{label}: {:e} > {tol:e} at {}",
            worst.0,
            worst.1
        );
    }

    #[test]
    fn beta_quantiles_match_scipy() {
        let fx = fixture();
        for (key, upper) in [("beta_ppf", false), ("beta_isf", true)] {
            let errors: Vec<_> = fx[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    let (q, a, b) = (f(c, "q"), f(c, "a"), f(c, "b"));
                    let got = if upper {
                        beta_isf(q, a, b)
                    } else {
                        beta_ppf(q, a, b)
                    };
                    (
                        rel(got, f(c, "value")),
                        format!("q={q} a={a} b={b} got {got} want {}", f(c, "value")),
                    )
                })
                .collect();
            // Measured: 1.6e-9 at the worst case, a = 3, b = 1e8, q = 0.75, where scipy is the
            // one that is off (the root of the exact cdf, from mpmath at 100 digits, is
            // 3.920401944240781e-8: ours 3.920401944240763e-8, scipy 3.920401950660383e-8).
            // The only cases above 1e-11 are a = 3, b = 1e8 (12 of them, scipy's quantile is
            // off by 1.3e-10 to 1.6e-9 there; ours is within 4.6e-15 of mpmath at every one).
            // Elsewhere the error is below 1e-11.
            check(key, 5e-9, &errors);
        }
    }

    #[test]
    fn beta_cdf_matches_scipy() {
        let fx = fixture();
        let errors: Vec<_> = fx["beta_cdf"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let (x, a, b) = (f(c, "x"), f(c, "a"), f(c, "b"));
                let got = beta_cdf(x, a, b);
                (
                    rel(got, f(c, "value")),
                    format!("x={x} a={a} b={b} got {got} want {}", f(c, "value")),
                )
            })
            .collect();
        // Measured: 1.4e-11, at a = b = 5e7 close to the mode, where the error of the prefactor
        // grows like 1e-16 * sqrt(a + b).
        check("beta_cdf", 1e-10, &errors);
    }

    /// The deep upper tail of the beta distribution at a small `x` with a huge `b`, from
    /// mpmath at 100 digits (`tools/mp_proportion_large.py`): `binom.cdf(k, n, p)` is the upper
    /// tail of Beta(k + 1, n - k) at `p`, which a continued fraction in a rounded `1 - p`
    /// gets wrong in the first digits. The reference is mpmath, not scipy.
    #[test]
    fn binom_cdf_deep_tail_matches_mpmath() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/stats_proportion_large_nobs_mp.json"
        );
        let fx: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let errors: Vec<_> = fx["cdf"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let (k, n, p) = (f(c, "k"), f(c, "n"), f(c, "p"));
                let got = binom_cdf(k, n, p);
                (
                    rel(got, f(c, "cdf")),
                    format!("k={k} n={n} p={p} got {got:e} want {:e}", f(c, "cdf")),
                )
            })
            .collect();
        // Measured: 1.7e-14 at the worst (k = 20, n = 1e11, p = 1e-9, a tail of 2e-22); before the
        // fix 7.8e-6 (k = 5, n = 1e12, p = 3e-11, a tail of 2e-8).
        check("binom cdf deep tail", 5e-14, &errors);
    }

    #[test]
    fn binomial_matches_scipy() {
        let fx = fixture();
        for (key, func) in [
            ("pmf", binom_pmf as fn(f64, f64, f64) -> f64),
            ("cdf", binom_cdf),
            ("sf", binom_sf),
        ] {
            let errors: Vec<_> = fx["binom"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    let (k, n, p) = (f(c, "k"), f(c, "n"), f(c, "p"));
                    let got = func(k, n, p);
                    (
                        rel(got, f(c, key)),
                        format!("k={k} n={n} p={p} got {got} want {}", f(c, key)),
                    )
                })
                .collect();
            // Measured: 6e-13 (pmf), 9e-13 (cdf) and 1.4e-12 (sf), at n up to 1e8.
            check(&format!("binom {key}"), 1e-10, &errors);
        }
    }

    #[test]
    fn binomtest_matches_scipy() {
        let fx = fixture();
        let errors: Vec<_> = fx["binomtest"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let (k, n, p) = (f(c, "k") as i64, f(c, "n") as i64, f(c, "p"));
                let got = binomtest_two_sided(k, n, p);
                (
                    rel(got, f(c, "pvalue")),
                    format!("k={k} n={n} p={p} got {got} want {}", f(c, "pvalue")),
                )
            })
            .collect();
        // Measured: 1.9e-13, for n up to 20000.
        check("binomtest", 1e-10, &errors);
    }

    #[test]
    fn norm_isf_matches_scipy() {
        let fx = fixture();
        let errors: Vec<_> = fx["norm_isf"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let q = f(c, "q");
                let got = norm_isf(q);
                (
                    rel(got, f(c, "value")),
                    format!("q={q} got {got} want {}", f(c, "value")),
                )
            })
            .collect();
        // Measured: 3.3e-16, down to q = 1e-100.
        check("norm_isf", 1e-12, &errors);
    }

    #[test]
    fn brentq_matches_scipy() {
        let fx = fixture();
        type Func = fn(f64) -> f64;
        let funcs: [(&str, Func); 7] = [
            ("cos(x) - x", |x| x.cos() - x),
            ("x^3 - 2x - 5", |x| x.powi(3) - 2.0 * x - 5.0),
            ("exp(x) - 10", |x| x.exp() - 10.0),
            ("x^2 - 1e-6", |x| x * x - 1e-6),
            ("atan(x - 3)", |x| (x - 3.0).atan()),
            ("step at 0.3", |x| if x < 0.3 { -1.0 } else { 2.0 }),
            ("x - 0.5 reversed", |x| 0.5 - x),
        ];
        let cases = fx["brentq"].as_array().unwrap();
        assert_eq!(cases.len(), funcs.len());
        for c in cases {
            let name = c["name"].as_str().unwrap();
            let func = funcs.iter().find(|(n, _)| *n == name).unwrap().1;
            let mut calls = 0;
            let root = brentq(
                |x| {
                    calls += 1;
                    func(x)
                },
                f(c, "a"),
                f(c, "b"),
            )
            .unwrap();
            // The same iteration, so the same root and the same number of evaluations
            // (libm and the C library can differ by an ulp in `exp` and `atan`).
            assert!(
                rel(root, f(c, "root")) < 1e-14,
                "{name}: {root} vs {}",
                f(c, "root")
            );
            assert_eq!(calls, c["function_calls"].as_u64().unwrap(), "{name}");
        }
    }

    #[test]
    fn brentq_errors() {
        assert!(brentq(|x| x * x + 1.0, -1.0, 1.0).is_err()); // same sign
        assert!(brentq(|_| f64::NAN, 0.0, 1.0).is_err());
        assert_eq!(brentq(|x| x, 0.0, 1.0).unwrap(), 0.0); // exact root at an end
    }
}
