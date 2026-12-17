//! Exponential families and link functions, after
//! `statsmodels.genmod.families`.

use statrs::distribution::{Continuous, ContinuousCDF, Normal};
use statrs::function::gamma::ln_gamma;

use crate::error::{Error, Result};

/// Machine epsilon used by statsmodels to clip values away from boundaries
/// (`np.finfo(float).eps`).
const FLOAT_EPS: f64 = f64::EPSILON;

/// Link function `g` with `g(mu) = eta`, after `statsmodels.genmod.families.links`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Link {
    /// `g(mu) = mu`.
    Identity,
    /// `g(mu) = ln(mu)`.
    Log,
    /// `g(mu) = ln(mu / (1 - mu))`.
    Logit,
    /// `g(mu) = Phi^-1(mu)`, the standard normal quantile function.
    Probit,
    /// `g(mu) = 1 / mu` (statsmodels `InversePower`).
    InversePower,
}

impl Link {
    /// Apply the link: `eta = g(mu)`.
    pub fn link(self, mu: f64) -> f64 {
        match self {
            Link::Identity => mu,
            Link::Log => mu.max(FLOAT_EPS).ln(),
            Link::Logit => {
                let p = clip_unit(mu);
                (p / (1.0 - p)).ln()
            }
            Link::Probit => std_normal().inverse_cdf(clip_unit(mu)),
            Link::InversePower => mu.powf(-1.0),
        }
    }

    /// Inverse link: `mu = g^-1(eta)`.
    pub fn inverse(self, eta: f64) -> f64 {
        match self {
            Link::Identity => eta,
            Link::Log => eta.exp(),
            Link::Logit => 1.0 / (1.0 + (-eta).exp()),
            Link::Probit => std_normal().cdf(eta),
            Link::InversePower => eta.powf(-1.0),
        }
    }

    /// Derivative of the link with respect to `mu`: `g'(mu)`.
    pub fn deriv(self, mu: f64) -> f64 {
        match self {
            Link::Identity => 1.0,
            Link::Log => 1.0 / mu.max(FLOAT_EPS),
            Link::Logit => {
                let p = clip_unit(mu);
                1.0 / (p * (1.0 - p))
            }
            Link::Probit => {
                let n = std_normal();
                1.0 / n.pdf(n.inverse_cdf(clip_unit(mu)))
            }
            Link::InversePower => -mu.powf(-2.0),
        }
    }

    /// Whether this is the identity link (statsmodels `Power(power=1)`).
    pub(crate) fn is_identity(self) -> bool {
        self == Link::Identity
    }
}

fn clip_unit(p: f64) -> f64 {
    p.clamp(FLOAT_EPS, 1.0 - FLOAT_EPS)
}

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal parameters are valid")
}

/// Exponential family of the response, after `statsmodels.genmod.families`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Gaussian, default link [`Link::Identity`].
    Gaussian,
    /// Binomial, default link [`Link::Logit`].
    Binomial,
    /// Poisson, default link [`Link::Log`].
    Poisson,
    /// Gamma, default link [`Link::InversePower`].
    Gamma,
}

impl Family {
    /// The canonical (default) link of the family in statsmodels.
    pub fn default_link(self) -> Link {
        match self {
            Family::Gaussian => Link::Identity,
            Family::Binomial => Link::Logit,
            Family::Poisson => Link::Log,
            Family::Gamma => Link::InversePower,
        }
    }

    /// Links statsmodels accepts for this family (restricted to those implemented here).
    fn valid_links(self) -> &'static [Link] {
        match self {
            Family::Gaussian | Family::Gamma => &[Link::Log, Link::Identity, Link::InversePower],
            Family::Binomial => &[Link::Logit, Link::Probit, Link::Log, Link::Identity],
            Family::Poisson => &[Link::Log, Link::Identity],
        }
    }

    /// Check that `link` is allowed for this family.
    pub(crate) fn check_link(self, link: Link) -> Result<()> {
        if self.valid_links().contains(&link) {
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
            Family::Poisson => y >= 0.0,
            Family::Gamma => y > 0.0,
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
            Family::Binomial => {
                let p = clip_unit(mu);
                p * (1.0 - p)
            }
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
        }
    }

    /// Log-likelihood contribution of one observation (statsmodels `loglike_obs`
    /// with unit variance weights). `n` is the number of binomial trials.
    pub(crate) fn loglike_obs(self, y: f64, mu: f64, scale: f64, n: f64) -> f64 {
        match self {
            Family::Gaussian => {
                (-(y - mu).powi(2) / scale - scale.ln() - (2.0 * std::f64::consts::PI).ln()) / 2.0
            }
            Family::Poisson => (y * mu.ln() - mu - ln_gamma(y + 1.0)) / scale,
            Family::Gamma => {
                let ratio = (y / mu).max(FLOAT_EPS);
                let ws = 1.0 / scale;
                ws * (ws * ratio).ln() - ws * ratio - ln_gamma(ws) - y.ln()
            }
            Family::Binomial => {
                let succ = y * n;
                ln_gamma(n + 1.0) - ln_gamma(succ + 1.0) - ln_gamma(n - succ + 1.0)
                    + succ * (mu / (1.0 - mu + 1e-20)).ln()
                    + n * (1.0 - mu + 1e-20).ln()
            }
        }
    }

    /// Whether the scale parameter is fixed at 1 (Binomial and Poisson).
    pub(crate) fn fixed_scale(self) -> bool {
        matches!(self, Family::Binomial | Family::Poisson)
    }
}
