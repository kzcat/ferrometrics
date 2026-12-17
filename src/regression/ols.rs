use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, FisherSnedecor, StudentsT};

use crate::error::{Error, Result};
use crate::tools::k_constant;

/// Ordinary least squares, mirroring `statsmodels.api.OLS(y, X)`.
///
/// `x` must already contain an intercept column if one is wanted
/// (see [`crate::tools::add_constant`]), exactly as in statsmodels.
#[derive(Debug, Clone)]
pub struct Ols {
    y: DVector<f64>,
    x: DMatrix<f64>,
}

/// Fitted OLS model. Field names follow `RegressionResults` in statsmodels.
#[derive(Debug, Clone)]
pub struct OlsResults {
    pub params: DVector<f64>,
    pub bse: DVector<f64>,
    pub tvalues: DVector<f64>,
    pub pvalues: DVector<f64>,
    pub resid: DVector<f64>,
    pub fittedvalues: DVector<f64>,
    pub normalized_cov_params: DMatrix<f64>,
    pub nobs: f64,
    pub df_model: f64,
    pub df_resid: f64,
    pub k_constant: usize,
    pub ssr: f64,
    pub scale: f64,
    pub rsquared: f64,
    pub rsquared_adj: f64,
    pub fvalue: f64,
    pub f_pvalue: f64,
    pub llf: f64,
    pub aic: f64,
    pub bic: f64,
}

impl Ols {
    pub fn new(y: DVector<f64>, x: DMatrix<f64>) -> Result<Self> {
        if y.len() != x.nrows() {
            return Err(Error::DimensionMismatch {
                y: y.len(),
                x: x.nrows(),
            });
        }
        if y.iter().chain(x.iter()).any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(Self { y, x })
    }

    /// Fit with the Moore-Penrose pseudo-inverse, as statsmodels does by default
    /// (`method="pinv"`), so rank-deficient designs still return estimates.
    pub fn fit(&self) -> Result<OlsResults> {
        let (n, _) = self.x.shape();
        let svd = self.x.clone().svd(true, true);
        let max_sv = svd.singular_values.max();
        // numpy.linalg.pinv default: rcond = 1e-15, relative to the largest singular value.
        let tol = 1e-15 * max_sv;
        let rank = svd.rank(tol);
        if n <= rank {
            return Err(Error::InsufficientObservations { nobs: n, rank });
        }
        let pinv_x = svd
            .pseudo_inverse(tol)
            .map_err(|e| Error::LinAlg(e.to_string()))?;

        let params = &pinv_x * &self.y;
        let normalized_cov_params = &pinv_x * pinv_x.transpose();
        let fittedvalues = &self.x * &params;
        let resid = &self.y - &fittedvalues;

        let nobs = n as f64;
        let k_constant = k_constant(&self.x);
        let df_model = (rank - k_constant) as f64;
        let df_resid = nobs - rank as f64;
        let ssr = resid.norm_squared();
        let scale = ssr / df_resid;

        let bse = normalized_cov_params.diagonal().map(|v| (v * scale).sqrt());
        let tvalues = params.component_div(&bse);

        let t = StudentsT::new(0.0, 1.0, df_resid).map_err(|e| Error::LinAlg(e.to_string()))?;
        let pvalues = tvalues.map(|tv| 2.0 * t.sf(tv.abs()));

        let tss = if k_constant > 0 {
            let mean = self.y.mean();
            self.y.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
        } else {
            self.y.norm_squared()
        };
        let ess = tss - ssr;
        let rsquared = 1.0 - ssr / tss;
        let rsquared_adj = 1.0 - (nobs - k_constant as f64) / df_resid * (1.0 - rsquared);

        let (fvalue, f_pvalue) = if df_model > 0.0 {
            let f = (ess / df_model) / scale;
            let dist = FisherSnedecor::new(df_model, df_resid)
                .map_err(|e| Error::LinAlg(e.to_string()))?;
            (f, dist.sf(f))
        } else {
            (f64::NAN, f64::NAN)
        };

        let llf = -nobs / 2.0 * ((2.0 * std::f64::consts::PI).ln() + (ssr / nobs).ln() + 1.0);
        let k_params = df_model + k_constant as f64;
        let aic = -2.0 * llf + 2.0 * k_params;
        let bic = -2.0 * llf + nobs.ln() * k_params;

        Ok(OlsResults {
            params,
            bse,
            tvalues,
            pvalues,
            resid,
            fittedvalues,
            normalized_cov_params,
            nobs,
            df_model,
            df_resid,
            k_constant,
            ssr,
            scale,
            rsquared,
            rsquared_adj,
            fvalue,
            f_pvalue,
            llf,
            aic,
            bic,
        })
    }
}

impl OlsResults {
    /// Confidence intervals for the parameters, like `conf_int(alpha)`.
    /// Returns `(lower, upper)`.
    pub fn conf_int(&self, alpha: f64) -> Result<(DVector<f64>, DVector<f64>)> {
        let t =
            StudentsT::new(0.0, 1.0, self.df_resid).map_err(|e| Error::LinAlg(e.to_string()))?;
        let q = t.inverse_cdf(1.0 - alpha / 2.0);
        let half = &self.bse * q;
        Ok((&self.params - &half, &self.params + &half))
    }
}
