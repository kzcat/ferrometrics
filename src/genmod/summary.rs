//! Text summary in the style of `GLMResults.summary()` in statsmodels.

use super::glm::GlmResults;

/// C's `%#.{prec}g`: `prec` significant digits, trailing zeros and the decimal
/// point kept, scientific notation for exponents below -4 or at least `prec`.
fn fmt_alt_g(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let sci = |digits: usize| {
        let s = format!("{x:.digits$e}");
        let (mant, exp) = s
            .split_once('e')
            .expect("scientific format has an exponent");
        let exp: i32 = exp.parse().expect("integer exponent");
        (mant.to_string(), exp)
    };
    // The exponent after rounding to `prec` significant digits decides the style.
    let (mant, exp) = sci(prec - 1);
    if exp < -4 || exp >= prec as i32 {
        let mant = if mant.contains('.') {
            mant
        } else {
            format!("{mant}.")
        };
        format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        let decimals = (prec as i32 - 1 - exp).max(0) as usize;
        let s = format!("{x:.decimals$}");
        if decimals == 0 { format!("{s}.") } else { s }
    }
}

/// `statsmodels.iolib.summary.forg`: four or three decimals, `%g` for extreme values.
fn forg(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let extreme = x.abs() >= 1e4 || x.abs() < 1e-4;
    if extreme && x != 0.0 {
        let digits = prec - 1;
        let s = format!("{x:.digits$e}");
        // `%.{prec}g`: significant digits without trailing zeros.
        let (mant, exp) = s
            .split_once('e')
            .expect("scientific format has an exponent");
        let mant = if mant.contains('.') {
            mant.trim_end_matches('0').trim_end_matches('.')
        } else {
            mant
        };
        let exp: i32 = exp.parse().expect("integer exponent");
        format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        format!("{x:.prec$}")
    }
}

fn pair_line(l: (&str, String), r: (&str, String)) -> String {
    format!("{:<20}{:>17}   {:<20}{:>18}\n", l.0, l.1, r.0, r.1)
}

impl GlmResults {
    /// Text table resembling `results.summary()` in statsmodels: model header and
    /// coefficient table with confidence intervals.
    ///
    /// The date and time rows are not included. The header numbers use the same
    /// significant digits as statsmodels (`Log-Likelihood`, `Deviance`: 5,
    /// `Pearson chi2`: 3, `Pseudo R-squ. (CS)`: 4).
    ///
    /// Never panics, even if the public fields of the results were edited to
    /// inconsistent lengths (missing entries print as `nan`).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{Family, Glm};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// // Python: print(sm.GLM(y, X, family=sm.families.Binomial()).fit().summary())
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    /// let res = Glm::new(y, add_constant(&x), Family::Binomial)?.fit()?;
    /// let text = res.summary();
    /// println!("{text}");
    /// // Generalized Linear Model Regression Results
    /// // Model Family:                Binomial   Df Model:                            1
    /// // Link Function:                  Logit   Scale:                          1.0000
    /// assert!(text.contains("Generalized Linear Model Regression Results"));
    /// assert!(text.contains("Log-Likelihood:                -4.9014"));
    /// # Ok(())
    /// # }
    /// ```
    pub fn summary(&self) -> String {
        let name_w = self
            .exog_names
            .iter()
            .map(|n| n.chars().count() + 1)
            .max()
            .unwrap_or(0)
            .max(10);
        let width = 78.max(name_w + 68);
        let rule = "=".repeat(width);
        let dash = "-".repeat(width);
        let title = "Generalized Linear Model Regression Results";
        let mut s = format!("{title:^width$}\n{rule}\n");

        let cs = self
            .pseudo_rsquared("cs")
            .map(|v| fmt_alt_g(v, 4))
            .unwrap_or_default();
        let nobs = format!("{}", self.nobs as i64);
        s += &pair_line(
            ("Dep. Variable:", self.endog_name.clone()),
            ("No. Observations:", nobs),
        );
        s += &pair_line(
            ("Model:", "GLM".into()),
            ("Df Residuals:", format!("{}", self.df_resid as i64)),
        );
        s += &pair_line(
            ("Model Family:", self.family.name().into()),
            ("Df Model:", format!("{}", self.df_model as i64)),
        );
        s += &pair_line(
            ("Link Function:", self.link.name().into()),
            ("Scale:", fmt_alt_g(self.scale, 5)),
        );
        s += &pair_line(
            ("Method:", "IRLS".into()),
            ("Log-Likelihood:", fmt_alt_g(self.llf, 5)),
        );
        s += &pair_line(
            ("No. Iterations:", format!("{}", self.iterations)),
            ("Deviance:", fmt_alt_g(self.deviance, 5)),
        );
        s += &pair_line(
            ("Covariance Type:", self.cov_type.name().into()),
            ("Pearson chi2:", fmt_alt_g(self.pearson_chi2, 3)),
        );
        s += &pair_line(("", String::new()), ("Pseudo R-squ. (CS):", cs));
        s += &rule;
        s += "\n";

        s += &format!(
            "{:<name_w$}{:>11}{:>11}{:>11}{:>11}{:>12}{:>12}\n{dash}\n",
            "", "coef", "std err", "z", "P>|z|", "[0.025", "0.975]"
        );
        let (lo, hi) = self
            .conf_int(0.05)
            .unwrap_or_else(|_| (self.params.clone(), self.params.clone()));
        // The result fields are public, so tolerate vectors of unequal length.
        let at = |v: &nalgebra::DVector<f64>, i: usize| v.get(i).copied().unwrap_or(f64::NAN);
        for i in 0..self.params.len() {
            let fallback = format!("x{i}");
            let name = self.exog_names.get(i).unwrap_or(&fallback);
            s += &format!(
                "{name:<name_w$}{:>11}{:>11}{:>11.3}{:>11.3}{:>12}{:>12}\n",
                forg(self.params[i], 4),
                forg(at(&self.bse, i), 3),
                at(&self.tvalues, i),
                at(&self.pvalues, i),
                forg(at(&lo, i), 3),
                forg(at(&hi, i), 3),
            );
        }
        s += &rule;
        s += "\n";
        s
    }
}
