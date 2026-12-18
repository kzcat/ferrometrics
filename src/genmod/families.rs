//! Exponential families and link functions, after
//! `statsmodels.genmod.families`.

use statrs::distribution::{Continuous, ContinuousCDF, Normal};
use statrs::function::gamma::ln_gamma;

use crate::error::{Error, Result};

/// Machine epsilon used by statsmodels to clip values away from boundaries
/// (`np.finfo(float).eps`).
const FLOAT_EPS: f64 = f64::EPSILON;

/// Link function `g` with `g(mu) = eta`, after `statsmodels.genmod.families.links`.
///
/// Statsmodels implements `Identity`, `InversePower`, `Sqrt` and `InverseSquared`
/// as subclasses of `Power`. Here they are separate variants so that the
/// family/link compatibility check can tell them apart from a generic
/// [`Link::Power`], exactly as `isinstance` does in statsmodels.
///
/// [`Link::link`], [`Link::inverse`], [`Link::deriv`] and [`Link::deriv2`] are plain
/// math functions: like `f64::ln`, they return NaN or infinity outside the
/// link's domain instead of an error.
///
/// Build a link and pass it to [`Glm::link`](super::Glm::link), which rejects a
/// [`Link::Power`] with a non-finite or zero exponent and a
/// [`Link::NegativeBinomial`] whose `alpha` is not finite and positive.
///
/// # Examples
///
/// ```
/// use ferrometrics::genmod::Link;
///
/// // Python: sm.families.links.Logit()(0.25), then .inverse(...)
/// let eta = Link::Logit.link(0.25);
/// assert!((eta - (0.25_f64 / 0.75).ln()).abs() < 1e-12);
/// assert!((Link::Logit.inverse(eta) - 0.25).abs() < 1e-12);
///
/// // Python: sm.families.links.Power(0.5), the same as Sqrt
/// assert!((Link::Power(0.5).link(4.0) - 2.0).abs() < 1e-12);
/// assert!((Link::Sqrt.link(4.0) - 2.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Link {
    /// `g(mu) = mu` (statsmodels `Identity`, a `Power` link with power 1).
    Identity,
    /// `g(mu) = ln(mu)`.
    Log,
    /// `g(mu) = ln(mu / (1 - mu))`.
    Logit,
    /// `g(mu) = Phi^-1(mu)`, the standard normal quantile function.
    Probit,
    /// `g(mu) = 1 / mu` (statsmodels `InversePower`, power -1).
    InversePower,
    /// `g(mu) = sqrt(mu)` (statsmodels `Sqrt`, power 0.5).
    Sqrt,
    /// `g(mu) = 1 / mu^2` (statsmodels `InverseSquared`, power -2).
    InverseSquared,
    /// `g(mu) = mu^p` for a generic power (statsmodels `Power(p)`).
    Power(f64),
    /// `g(mu) = ln(1 - mu)` (statsmodels `LogC`).
    LogC,
    /// `g(mu)` is the Cauchy quantile function `tan(pi (mu - 1/2))`.
    Cauchy,
    /// `g(mu) = ln(-ln(1 - mu))` (statsmodels `CLogLog`).
    CLogLog,
    /// `g(mu) = -ln(-ln(mu))` (statsmodels `LogLog`).
    LogLog,
    /// `g(mu) = ln(mu / (mu + 1 / alpha))`, the canonical link of the negative
    /// binomial family (statsmodels `NegativeBinomial(alpha)` link).
    NegativeBinomial(f64),
}

impl Link {
    /// Exponent of a `Power`-type link (including the named subclasses).
    fn power(self) -> Option<f64> {
        match self {
            Link::Identity => Some(1.0),
            Link::InversePower => Some(-1.0),
            Link::Sqrt => Some(0.5),
            Link::InverseSquared => Some(-2.0),
            Link::Power(p) => Some(p),
            _ => None,
        }
    }

    /// Exponent of a power-type link; 1 for the other links (never used for them).
    fn power_exponent(self) -> f64 {
        self.power().unwrap_or(1.0)
    }

    /// Check the link parameters: the exponent of [`Link::Power`] must be finite
    /// and non-zero (`mu^0` is constant, so it is not a link), and the `alpha` of
    /// [`Link::NegativeBinomial`] finite and positive.
    pub(crate) fn validate(self) -> Result<()> {
        match self {
            Link::Power(p) if !p.is_finite() || p == 0.0 => Err(Error::InvalidInput(format!(
                "the exponent of a power link must be finite and non-zero, got {p}"
            ))),
            Link::NegativeBinomial(alpha) => {
                crate::validate::check_positive("negative binomial link alpha", alpha)
            }
            _ => Ok(()),
        }
    }

    /// Apply the link: `eta = g(mu)`.
    pub fn link(self, mu: f64) -> f64 {
        match self {
            Link::Identity
            | Link::InversePower
            | Link::Sqrt
            | Link::InverseSquared
            | Link::Power(_) => {
                let p = self.power_exponent();
                if p == 1.0 { mu } else { mu.powf(p) }
            }
            Link::Log => mu.max(FLOAT_EPS).ln(),
            Link::Logit => {
                let p = clip_unit(mu);
                (p / (1.0 - p)).ln()
            }
            Link::Probit => probit_ppf(mu),
            Link::LogC => (1.0 - clip_unit(mu)).ln(),
            Link::Cauchy => cauchy_ppf(clip_unit(mu)),
            Link::CLogLog => (-(1.0 - clip_unit(mu)).ln()).ln(),
            Link::LogLog => -(-clip_unit(mu).ln()).ln(),
            Link::NegativeBinomial(alpha) => {
                let p = mu.max(FLOAT_EPS);
                (p / (p + 1.0 / alpha)).ln()
            }
        }
    }

    /// Inverse link: `mu = g^-1(eta)`.
    pub fn inverse(self, eta: f64) -> f64 {
        match self {
            Link::Identity
            | Link::InversePower
            | Link::Sqrt
            | Link::InverseSquared
            | Link::Power(_) => {
                let p = self.power_exponent();
                if p == 1.0 { eta } else { eta.powf(1.0 / p) }
            }
            Link::Log => eta.exp(),
            Link::Logit => 1.0 / (1.0 + (-eta).exp()),
            Link::Probit => std_normal().cdf(eta),
            Link::LogC => 1.0 - eta.exp(),
            Link::Cauchy => 0.5 + eta.atan() / std::f64::consts::PI,
            Link::CLogLog => 1.0 - (-eta.exp()).exp(),
            Link::LogLog => (-(-eta).exp()).exp(),
            Link::NegativeBinomial(alpha) => -1.0 / (alpha * (1.0 - (-eta).exp())),
        }
    }

    /// Derivative of the link with respect to `mu`: `g'(mu)`.
    pub fn deriv(self, mu: f64) -> f64 {
        match self {
            Link::Identity
            | Link::InversePower
            | Link::Sqrt
            | Link::InverseSquared
            | Link::Power(_) => {
                let p = self.power_exponent();
                if p == 1.0 { 1.0 } else { p * mu.powf(p - 1.0) }
            }
            Link::Log => 1.0 / mu.max(FLOAT_EPS),
            Link::Logit => {
                let p = clip_unit(mu);
                1.0 / (p * (1.0 - p))
            }
            Link::Probit => {
                let n = std_normal();
                1.0 / n.pdf(probit_ppf(mu))
            }
            Link::LogC => -1.0 / (1.0 - clip_unit(mu)),
            Link::Cauchy => {
                let z = cauchy_ppf(clip_unit(mu));
                // 1 / pdf(z) with pdf(z) = 1 / (pi (1 + z^2)).
                std::f64::consts::PI * (1.0 + z * z)
            }
            Link::CLogLog => {
                let p = clip_unit(mu);
                1.0 / ((p - 1.0) * (1.0 - p).ln())
            }
            Link::LogLog => {
                let p = clip_unit(mu);
                -1.0 / (p * p.ln())
            }
            Link::NegativeBinomial(alpha) => 1.0 / (mu + alpha * mu * mu),
        }
    }

    /// Second derivative of the link with respect to `mu`: `g''(mu)`.
    pub fn deriv2(self, mu: f64) -> f64 {
        match self {
            Link::Identity
            | Link::InversePower
            | Link::Sqrt
            | Link::InverseSquared
            | Link::Power(_) => {
                let p = self.power_exponent();
                if p == 1.0 {
                    0.0
                } else {
                    p * (p - 1.0) * mu.powf(p - 2.0)
                }
            }
            Link::Log => {
                let p = mu.max(FLOAT_EPS);
                -1.0 / (p * p)
            }
            Link::Logit => {
                let v = mu * (1.0 - mu);
                (2.0 * mu - 1.0) / (v * v)
            }
            Link::Probit => {
                let n = std_normal();
                let z = probit_ppf(mu);
                z / n.pdf(z).powi(2)
            }
            Link::LogC => {
                let p = clip_unit(mu);
                -(1.0 / (1.0 - p)).powi(2)
            }
            Link::Cauchy => {
                let a = std::f64::consts::PI * (clip_unit(mu) - 0.5);
                2.0 * std::f64::consts::PI.powi(2) * a.sin() / a.cos().powi(3)
            }
            Link::CLogLog => {
                let p = clip_unit(mu);
                let fl = (1.0 - p).ln();
                -1.0 / ((1.0 - p).powi(2) * fl) * (1.0 + 1.0 / fl)
            }
            Link::LogLog => {
                let p = clip_unit(mu);
                let l = p.ln();
                (1.0 + l) / (p * l).powi(2)
            }
            Link::NegativeBinomial(alpha) => {
                let numer = -(1.0 + 2.0 * alpha * mu);
                let denom = (mu + alpha * mu * mu).powi(2);
                numer / denom
            }
        }
    }

    /// Whether this is a power link with power 1 (the identity), which is what
    /// statsmodels tests for the concentrated Gaussian log-likelihood.
    pub(crate) fn is_identity(self) -> bool {
        self.power() == Some(1.0)
    }

    /// Whether this link is an instance of statsmodels' `Power` class
    /// (including `Identity`, `Sqrt`, `InversePower` and `InverseSquared`).
    fn is_power_class(self) -> bool {
        self.power().is_some()
    }
}

fn clip_unit(p: f64) -> f64 {
    p.clamp(FLOAT_EPS, 1.0 - FLOAT_EPS)
}

/// Standard normal quantile of `p` clipped away from 0 and 1. NaN gives NaN
/// (statrs' `inverse_cdf` panics outside `[0, 1]`, NaN included).
fn probit_ppf(p: f64) -> f64 {
    if p.is_nan() {
        f64::NAN
    } else {
        std_normal().inverse_cdf(clip_unit(p))
    }
}

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal parameters are valid")
}

/// Quantile function of the standard Cauchy distribution (scipy: `tan(pi q - pi/2)`).
fn cauchy_ppf(q: f64) -> f64 {
    (std::f64::consts::PI * q - std::f64::consts::FRAC_PI_2).tan()
}

/// Exponential family of the response, after `statsmodels.genmod.families`.
///
/// Parameters (`alpha`, `var_power`) are validated when the model is built with
/// [`Glm::new`](super::Glm::new): the negative binomial `alpha` must be finite
/// and positive and the Tweedie `var_power` finite.
///
/// # Examples
///
/// ```
/// use ferrometrics::genmod::{Family, Link};
///
/// // Python: sm.families.Poisson().link
/// assert_eq!(Family::Poisson.default_link(), Link::Log);
/// assert_eq!(Family::Binomial.default_link(), Link::Logit);
///
/// // Python: sm.families.NegativeBinomial(alpha=0.5)
/// let nb = Family::negative_binomial(0.5);
/// // Variance function mu + alpha * mu^2.
/// assert!((nb.variance(2.0) - 4.0).abs() < 1e-12);
///
/// // Python: sm.families.Tweedie(var_power=1.5)
/// let tweedie = Family::tweedie(1.5);
/// assert_eq!(tweedie.default_link(), Link::Log);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Family {
    /// Gaussian, default link [`Link::Identity`].
    Gaussian,
    /// Binomial, default link [`Link::Logit`].
    Binomial,
    /// Poisson, default link [`Link::Log`].
    Poisson,
    /// Gamma, default link [`Link::InversePower`].
    Gamma,
    /// Inverse Gaussian, default link [`Link::InverseSquared`].
    InverseGaussian,
    /// Negative binomial with a fixed dispersion `alpha` (statsmodels
    /// `NegativeBinomial(alpha=...)`, default 1.0), default link [`Link::Log`].
    /// Variance function `mu + alpha mu^2`.
    NegativeBinomial {
        /// Fixed dispersion parameter of the variance function.
        alpha: f64,
    },
    /// Tweedie with variance function `mu^var_power`, default link [`Link::Log`].
    Tweedie {
        /// Power of the variance function.
        var_power: f64,
        /// Use the extended quasi-likelihood for `llf` (statsmodels `eql=True`).
        /// Without it, `llf` is the exact Tweedie likelihood for
        /// `1 < var_power < 2`, the Poisson / Gamma one for `var_power` 1 / 2, and
        /// NaN otherwise, as in statsmodels 0.14.
        eql: bool,
    },
}

impl Family {
    /// Negative binomial family with the statsmodels default `alpha = 1.0`.
    pub fn negative_binomial_default() -> Self {
        Family::NegativeBinomial { alpha: 1.0 }
    }

    /// Negative binomial family with the given dispersion `alpha`.
    pub fn negative_binomial(alpha: f64) -> Self {
        Family::NegativeBinomial { alpha }
    }

    /// Tweedie family with the exact (non-EQL) likelihood, `eql=False` in statsmodels.
    pub fn tweedie(var_power: f64) -> Self {
        Family::Tweedie {
            var_power,
            eql: false,
        }
    }

    /// Tweedie family using the extended quasi-likelihood, `eql=True` in statsmodels.
    pub fn tweedie_eql(var_power: f64) -> Self {
        Family::Tweedie {
            var_power,
            eql: true,
        }
    }

    /// Check the family parameters: a negative binomial `alpha` must be finite
    /// and positive, a Tweedie `var_power` finite (and between 1 and 2 with
    /// `eql`, as the statsmodels constructor requires).
    pub(crate) fn validate(self) -> Result<()> {
        match self {
            Family::NegativeBinomial { alpha } => {
                crate::validate::check_positive("negative binomial alpha", alpha)
            }
            Family::Tweedie { var_power, eql } => {
                if !var_power.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "Tweedie var_power must be finite, got {var_power}"
                    )));
                }
                if eql && !(1.0..=2.0).contains(&var_power) {
                    return Err(Error::InvalidInput(
                        "Tweedie: if eql is true then var_power must fall between 1 and 2".into(),
                    ));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// The canonical (default) link of the family in statsmodels.
    pub fn default_link(self) -> Link {
        match self {
            Family::Gaussian => Link::Identity,
            Family::Binomial => Link::Logit,
            Family::Poisson => Link::Log,
            Family::Gamma => Link::InversePower,
            Family::InverseGaussian => Link::InverseSquared,
            Family::NegativeBinomial { .. } | Family::Tweedie { .. } => Link::Log,
        }
    }

    /// Whether statsmodels accepts `link` for this family (the `links` class
    /// attribute, tested with `isinstance`).
    fn allows(self, link: Link) -> bool {
        match self {
            Family::Gaussian | Family::Gamma => {
                matches!(link, Link::Log | Link::Identity | Link::InversePower)
            }
            Family::Binomial => matches!(
                link,
                Link::Logit
                    | Link::Probit
                    | Link::Cauchy
                    | Link::Log
                    | Link::LogC
                    | Link::CLogLog
                    | Link::LogLog
                    | Link::Identity
            ),
            Family::Poisson => matches!(link, Link::Log | Link::Identity | Link::Sqrt),
            Family::InverseGaussian => matches!(
                link,
                Link::InverseSquared | Link::InversePower | Link::Identity | Link::Log
            ),
            Family::NegativeBinomial { .. } => {
                matches!(link, Link::Log | Link::CLogLog | Link::NegativeBinomial(_))
                    || link.is_power_class()
            }
            Family::Tweedie { .. } => matches!(link, Link::Log) || link.is_power_class(),
        }
    }

    /// Check that `link` is allowed for this family.
    pub(crate) fn check_link(self, link: Link) -> Result<()> {
        if self.allows(link) {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!(
                "invalid link {link:?} for family {self:?}"
            )))
        }
    }

    /// Whether `y` is inside the support of the family.
    pub(crate) fn check_endog(self, y: f64) -> bool {
        match self {
            Family::Gaussian => true,
            Family::Binomial => (0.0..=1.0).contains(&y),
            Family::Poisson | Family::NegativeBinomial { .. } => y >= 0.0,
            Family::Gamma | Family::InverseGaussian => y > 0.0,
            Family::Tweedie { var_power, .. } => {
                if var_power >= 2.0 {
                    y > 0.0
                } else if var_power >= 1.0 {
                    y >= 0.0
                } else {
                    true
                }
            }
        }
    }

    /// Starting mean for IRLS (`Family.starting_mu`).
    pub(crate) fn starting_mu(self, y: f64, y_mean: f64) -> f64 {
        match self {
            Family::Binomial => (y + 0.5) / 2.0,
            _ => (y + y_mean) / 2.0,
        }
    }

    /// Variance function `V(mu)`.
    pub fn variance(self, mu: f64) -> f64 {
        match self {
            Family::Gaussian => 1.0,
            Family::Poisson => mu.abs(),
            Family::Gamma => mu.abs().powi(2),
            Family::InverseGaussian => mu.abs().powi(3),
            Family::Binomial => {
                let p = clip_unit(mu);
                p * (1.0 - p)
            }
            Family::NegativeBinomial { alpha } => {
                let p = mu.max(FLOAT_EPS);
                p + alpha * p * p
            }
            Family::Tweedie { var_power, .. } => mu.abs().powf(var_power),
        }
    }

    /// Derivative of the variance function, `V'(mu)`.
    pub(crate) fn variance_deriv(self, mu: f64) -> f64 {
        let power_deriv = |power: f64| {
            let d = power * mu.abs().powf(power - 1.0);
            if mu < 0.0 { -d } else { d }
        };
        match self {
            Family::Gaussian => 0.0,
            Family::Poisson => power_deriv(1.0),
            Family::Gamma => power_deriv(2.0),
            Family::InverseGaussian => power_deriv(3.0),
            Family::Binomial => 1.0 - 2.0 * mu,
            Family::NegativeBinomial { alpha } => 1.0 + 2.0 * alpha * mu.max(FLOAT_EPS),
            Family::Tweedie { var_power, .. } => power_deriv(var_power),
        }
    }

    /// IRLS weight `1 / (g'(mu)^2 V(mu))`.
    pub(crate) fn weights(self, link: Link, mu: f64) -> f64 {
        1.0 / (link.deriv(mu).powi(2) * self.variance(mu))
    }

    /// Unit deviance `d(y, mu)` (statsmodels `_resid_dev`), including the number of
    /// trials `n` for the Binomial family.
    pub(crate) fn unit_deviance(self, y: f64, mu: f64, n: f64) -> f64 {
        match self {
            Family::Gaussian => (y - mu).powi(2),
            Family::Poisson => {
                let ratio = (y / mu).max(FLOAT_EPS);
                2.0 * (y * ratio.ln() - (y - mu))
            }
            Family::Gamma => {
                let ratio = (y / mu).max(FLOAT_EPS);
                2.0 * (-ratio.ln() + (y - mu) / mu)
            }
            Family::Binomial => {
                let a = (y / (mu + 1e-20)).max(FLOAT_EPS);
                let b = ((1.0 - y) / (1.0 - mu + 1e-20)).max(FLOAT_EPS);
                2.0 * n * (y * a.ln() + (1.0 - y) * b.ln())
            }
            Family::InverseGaussian => 1.0 / (y * mu * mu) * (y - mu).powi(2),
            Family::NegativeBinomial { alpha } => {
                let endog_mu = (y / mu).max(FLOAT_EPS);
                let endog_alpha = y + 1.0 / alpha;
                let mu_alpha = mu + 1.0 / alpha;
                2.0 * (y * endog_mu.ln() - endog_alpha * (endog_alpha / mu_alpha).ln())
            }
            Family::Tweedie { var_power: p, .. } => {
                let dev = if p == 1.0 {
                    if y == 0.0 {
                        mu
                    } else {
                        y * (y / mu).ln() + (mu - y)
                    }
                } else if p == 2.0 {
                    ((y - mu) / mu) - (y.max(FLOAT_EPS) / mu).ln()
                } else {
                    y.powf(2.0 - p) / ((1.0 - p) * (2.0 - p)) - y * mu.powf(1.0 - p) / (1.0 - p)
                        + mu.powf(2.0 - p) / (2.0 - p)
                };
                2.0 * dev
            }
        }
    }

    /// Log-likelihood contribution of one observation (statsmodels `loglike_obs`).
    /// `n` is the number of binomial trials and `w` the variance weight.
    pub(crate) fn loglike_obs(self, y: f64, mu: f64, scale: f64, n: f64, w: f64) -> f64 {
        use std::f64::consts::PI;
        match self {
            Family::Gaussian => {
                (-w * (y - mu).powi(2) / scale - (scale / w).ln() - (2.0 * PI).ln()) / 2.0
            }
            Family::Poisson => w / scale * (y * mu.ln() - mu - ln_gamma(y + 1.0)),
            Family::Gamma => gamma_loglike_obs(y, mu, scale, w),
            Family::Binomial => {
                let succ = y * n;
                (ln_gamma(n + 1.0) - ln_gamma(succ + 1.0) - ln_gamma(n - succ + 1.0)
                    + succ * (mu / (1.0 - mu + 1e-20)).ln()
                    + n * (1.0 - mu + 1e-20).ln())
                    * w
            }
            Family::InverseGaussian => {
                let ll = -w * (y - mu).powi(2) / (scale * y * mu * mu)
                    - (scale * y.powi(3) / w).ln()
                    - (2.0 * PI).ln();
                ll / 2.0
            }
            Family::NegativeBinomial { alpha } => {
                let mut ll = y * (alpha * mu).ln();
                ll -= (y + 1.0 / alpha) * (1.0 + alpha * mu).ln();
                ll += ln_gamma(y + 1.0 / alpha);
                ll -= ln_gamma(1.0 / alpha);
                ll -= ln_gamma(y + 1.0);
                w / scale * ll
            }
            Family::Tweedie { var_power: p, eql } => {
                if p == 1.0 {
                    return Family::Poisson.loglike_obs(y, mu, scale, n, w);
                }
                if p == 2.0 {
                    return gamma_loglike_obs(y, mu, scale, w);
                }
                if eql {
                    let llf = -((2.0 * PI * scale).ln() + p * y.ln() - w.ln()) / 2.0;
                    let u = (y.powf(2.0 - p) - (2.0 - p) * y * mu.powf(1.0 - p)
                        + (1.0 - p) * mu.powf(2.0 - p))
                        * (w / (scale * (1.0 - p) * (2.0 - p)));
                    return llf - u;
                }
                if !(1.0..=2.0).contains(&p) {
                    // statsmodels has not implemented the exact likelihood here.
                    return f64::NAN;
                }
                // Dunn and Smyth (2004): series evaluation of the Tweedie density.
                let scale = scale / w;
                let theta = mu.powf(1.0 - p) / (1.0 - p);
                let kappa = mu.powf(2.0 - p) / (2.0 - p);
                let alpha = (2.0 - p) / (1.0 - p);
                let mut ll = (y * theta - kappa) / scale;
                if y > 0.0 {
                    let x = ((p - 1.0) * scale / y).powf(alpha) / ((2.0 - p) * scale);
                    ll += ln_wright_bessel(-alpha, x) - y.ln();
                }
                ll
            }
        }
    }

    /// Whether the scale parameter defaults to 1 (Binomial, Poisson and
    /// Negative Binomial) instead of the Pearson estimate.
    pub(crate) fn fixed_scale(self) -> bool {
        matches!(
            self,
            Family::Binomial | Family::Poisson | Family::NegativeBinomial { .. }
        )
    }

    /// Name as printed by statsmodels' `summary()`.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Family::Gaussian => "Gaussian",
            Family::Binomial => "Binomial",
            Family::Poisson => "Poisson",
            Family::Gamma => "Gamma",
            Family::InverseGaussian => "InverseGaussian",
            Family::NegativeBinomial { .. } => "NegativeBinomial",
            Family::Tweedie { .. } => "Tweedie",
        }
    }
}

impl Link {
    /// Name as printed by statsmodels' `summary()` (the link class name).
    pub(crate) fn name(self) -> &'static str {
        match self {
            Link::Identity => "Identity",
            Link::Log => "Log",
            Link::Logit => "Logit",
            Link::Probit => "Probit",
            Link::InversePower => "InversePower",
            Link::Sqrt => "Sqrt",
            Link::InverseSquared => "InverseSquared",
            Link::Power(_) => "Power",
            Link::LogC => "LogC",
            Link::Cauchy => "Cauchy",
            Link::CLogLog => "CLogLog",
            Link::LogLog => "LogLog",
            Link::NegativeBinomial(_) => "NegativeBinomial",
        }
    }
}

fn gamma_loglike_obs(y: f64, mu: f64, scale: f64, w: f64) -> f64 {
    let ratio = (y / mu).max(FLOAT_EPS);
    let ws = w / scale;
    ws * (ws * ratio).ln() - ws * ratio - ln_gamma(ws) - y.ln()
}

/// `ln(Phi(rho, 0; x))` for the Wright generalized Bessel function
/// `Phi(a, b; x) = sum_k x^k / (k! Gamma(a k + b))` with `b = 0`, `a = rho > 0`
/// and `x > 0` (scipy's `wright_bessel(a, 0, x)`).
///
/// The `k = 0` term vanishes because `1 / Gamma(0) = 0`. The terms are summed in
/// log space, starting at `k = 1` and stopping once they are past their maximum
/// and below `exp(-60)` of it. NaN if that does not happen within the term limit.
fn ln_wright_bessel(rho: f64, x: f64) -> f64 {
    const MAX_TERMS: usize = 2_000_000;
    let lx = x.ln();
    let mut terms: Vec<f64> = Vec::new();
    let mut max_term = f64::NEG_INFINITY;
    let mut prev = f64::NEG_INFINITY;
    let mut converged = false;
    for k in 1..=MAX_TERMS {
        let kf = k as f64;
        let t = kf * lx - ln_gamma(kf + 1.0) - ln_gamma(rho * kf);
        if !t.is_finite() {
            return f64::NAN;
        }
        terms.push(t);
        if t > max_term {
            max_term = t;
        }
        if t < prev && t < max_term - 60.0 {
            converged = true;
            break;
        }
        prev = t;
    }
    if !converged {
        // Truncating the series would return a wrong number silently.
        return f64::NAN;
    }
    let sum: f64 = terms.iter().map(|t| (t - max_term).exp()).sum();
    max_term + sum.ln()
}
