//! Text summary in the style of `RegressionResults.summary()` in statsmodels.

use super::linear_model::{CovType, RegressionResults};
use statrs::distribution::{ChiSquared, ContinuousCDF};

/// Format like C's `%#.5g`-ish: five significant digits, scientific for extreme magnitudes.
pub(crate) fn fmt_g(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    if x == 0.0 {
        return "0.0000".into();
    }
    let e = x.abs().log10().floor() as i32;
    if (-4..5).contains(&e) {
        let decimals = (4 - e).max(0) as usize;
        format!("{x:.decimals$}")
    } else {
        let s = format!("{x:.4e}");
        let (mant, exp) = s
            .split_once('e')
            .expect("scientific format has an exponent");
        let exp: i32 = exp.parse().expect("integer exponent");
        format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

fn pair_line(l: (&str, String), r: (&str, String)) -> String {
    format!("{:<20}{:>18}   {:<21}{:>16}\n", l.0, l.1, r.0, r.1)
}

impl RegressionResults {
    /// Text table resembling `results.summary()` in statsmodels: model header,
    /// coefficient table with confidence intervals, and residual diagnostics
    /// (Durbin-Watson, skew, kurtosis, Jarque-Bera, condition number).
    ///
    /// The date/time rows and the omnibus test of statsmodels are not included.
    /// Variables are named by `endog_name` and `exog_names`: `y`, `const` and
    /// `x1`, `x2`, ... by default, or the names from a formula.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::Ols;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// // Python: print(sm.OLS(y, sm.add_constant(x)).fit().summary())
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    /// let text = res.summary();
    /// println!("{text}");
    /// // The first lines of the output:
    /// //                             OLS Regression Results
    /// // ==============================================================================
    /// // Dep. Variable:                       y   R-squared:                    0.99662
    /// assert!(text.contains("OLS Regression Results"));
    /// assert!(text.contains("R-squared:                    0.99662"));
    /// assert!(text.contains("const      0.13333     0.25509       0.523       0.615"));
    /// # Ok(())
    /// # }
    /// ```
    pub fn summary(&self) -> String {
        // Long parameter names (formulas) widen the coefficient table.
        let name_w = self
            .exog_names
            .iter()
            .map(|n| n.chars().count() + 1)
            .max()
            .unwrap_or(0)
            .max(6);
        let width = 78.max(name_w + 72);
        let rule = "=".repeat(width);
        let dash = "-".repeat(width);
        let title = format!("{} Regression Results", self.model);
        let mut s = format!("{title:^width$}\n{rule}\n");
        let cov_name = self.cov_type.name().to_string();

        s += &pair_line(
            ("Dep. Variable:", self.endog_name.clone()),
            ("R-squared:", fmt_g(self.rsquared)),
        );
        s += &pair_line(
            ("Model:", self.model.into()),
            ("Adj. R-squared:", fmt_g(self.rsquared_adj)),
        );
        s += &pair_line(
            ("Method:", "Least Squares".into()),
            ("F-statistic:", fmt_g(self.fvalue)),
        );
        s += &pair_line(
            ("No. Observations:", format!("{}", self.nobs)),
            ("Prob (F-statistic):", fmt_g(self.f_pvalue)),
        );
        s += &pair_line(
            ("Df Residuals:", format!("{}", self.df_resid)),
            ("Log-Likelihood:", fmt_g(self.llf)),
        );
        s += &pair_line(
            ("Df Model:", format!("{}", self.df_model)),
            ("AIC:", fmt_g(self.aic)),
        );
        s += &pair_line(("Covariance Type:", cov_name), ("BIC:", fmt_g(self.bic)));
        s += &rule;
        s += "\n";

        let (tname, pname) = if self.use_t {
            ("t", "P>|t|")
        } else {
            ("z", "P>|z|")
        };
        s += &format!(
            "{:<name_w$}{:>12}{:>12}{:>12}{:>12}{:>12}{:>12}\n{dash}\n",
            "", "coef", "std err", tname, pname, "[0.025", "0.975]"
        );
        let (lo, hi) = self
            .conf_int(0.05)
            .unwrap_or_else(|_| (self.params.clone(), self.params.clone()));
        for i in 0..self.params.len() {
            let name = &self.exog_names[i];
            s += &format!(
                "{name:<name_w$}{:>12}{:>12}{:>12.3}{:>12.3}{:>12}{:>12}\n",
                fmt_g(self.params[i]),
                fmt_g(self.bse[i]),
                self.tvalues[i],
                self.pvalues[i],
                fmt_g(lo[i]),
                fmt_g(hi[i]),
            );
        }
        s += &rule;
        s += "\n";

        let d = self.diagnostics();
        s += &pair_line(
            ("Durbin-Watson:", fmt_g(d.durbin_watson)),
            ("Jarque-Bera (JB):", fmt_g(d.jarque_bera)),
        );
        s += &pair_line(
            ("Skew:", fmt_g(d.skew)),
            ("Prob(JB):", fmt_g(d.jarque_bera_pvalue)),
        );
        s += &pair_line(
            ("Kurtosis:", fmt_g(d.kurtosis)),
            ("Cond. No.", fmt_g(d.condition_number)),
        );
        s += &rule;
        s += "\n\nNotes:\n";
        s += &format!("[1] {}\n", self.cov_description());
        s
    }

    fn cov_description(&self) -> String {
        match self.cov_type {
            CovType::NonRobust => "Standard Errors assume that the covariance matrix of the \
                                   errors is correctly specified."
                .into(),
            CovType::Hac {
                maxlags,
                use_correction,
            } => format!(
                "Standard Errors are heteroscedasticity and autocorrelation robust (HAC) \
                 using {maxlags} lags and {} small sample correction",
                if use_correction { "with" } else { "without" }
            ),
            CovType::Cluster => {
                "Standard Errors are robust to cluster correlation (cluster)".into()
            }
            other => format!(
                "Standard Errors are heteroscedasticity robust ({})",
                other.name()
            ),
        }
    }

    /// Residual diagnostics computed from the whitened residuals, as in `summary()`.
    fn diagnostics(&self) -> Diagnostics {
        let e = &self.wresid;
        let n = e.len() as f64;
        let dw = e
            .iter()
            .zip(e.iter().skip(1))
            .map(|(a, b)| (b - a).powi(2))
            .sum::<f64>()
            / e.norm_squared();
        let mean = e.mean();
        let m = |p: i32| e.iter().map(|v| (v - mean).powi(p)).sum::<f64>() / n;
        let (m2, m3, m4) = (m(2), m(3), m(4));
        let skew = m3 / m2.powf(1.5);
        let kurtosis = m4 / (m2 * m2);
        let jb = n / 6.0 * (skew * skew + (kurtosis - 3.0).powi(2) / 4.0);
        // statrs panics on NaN (constant residuals give NaN skewness); scipy returns NaN.
        let jb_p = if jb.is_nan() {
            f64::NAN
        } else {
            ChiSquared::new(2.0).map_or(f64::NAN, |c| c.sf(jb))
        };
        let condition_number = crate::linalg::svd(&self.wexog).map_or(f64::NAN, |s| {
            s.singular_values.max() / s.singular_values.min()
        });
        Diagnostics {
            durbin_watson: dw,
            jarque_bera: jb,
            jarque_bera_pvalue: jb_p,
            skew,
            kurtosis,
            condition_number,
        }
    }
}

struct Diagnostics {
    durbin_watson: f64,
    jarque_bera: f64,
    jarque_bera_pvalue: f64,
    skew: f64,
    kurtosis: f64,
    condition_number: f64,
}
