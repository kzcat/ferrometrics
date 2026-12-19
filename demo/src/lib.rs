//! WebAssembly entry points of the ferrometrics browser demo (`demo/www`).
//!
//! The page sends the CSV text and a JSON model spec. [`fit`] returns the fitted
//! results as JSON with full-precision numbers, in the same layout that
//! `www/compare.py` returns for statsmodels, so the page can compare the two
//! value by value.

mod csv;

use ferrometrics::discrete::BinaryResults;
use ferrometrics::formula;
use ferrometrics::genmod::{Family, Link};
use ferrometrics::tsa::Arima;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

/// Largest AR or MA order the page accepts, to keep a fit to a few seconds.
const MAX_ARMA_ORDER: usize = 5;
/// Largest differencing order the page accepts.
const MAX_DIFF_ORDER: usize = 2;
/// Largest number of forecast steps.
const MAX_STEPS: usize = 100;

/// The model the page asks for. `www/compare.py` reads the same JSON.
#[derive(Debug, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
enum Spec {
    Ols {
        formula: String,
    },
    Glm {
        formula: String,
        family: String,
        /// `None` (or an empty string) for the family's default link.
        #[serde(default)]
        link: Option<String>,
    },
    Logit {
        formula: String,
    },
    Probit {
        formula: String,
    },
    Arima {
        column: String,
        order: [usize; 3],
        #[serde(default)]
        steps: usize,
    },
}

/// Fitted results, the same fields as `compare.py` returns.
#[derive(Debug, Serialize)]
struct Output {
    /// Title of the model, for the page.
    model: String,
    names: Vec<String>,
    params: Vec<f64>,
    bse: Vec<f64>,
    pvalues: Vec<f64>,
    /// Model statistics as `[name, value]` pairs, named as the statsmodels
    /// results attributes. Non-finite values become `null`.
    stats: Vec<(&'static str, f64)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    forecast: Option<ForecastOutput>,
    /// The crate's `summary()` text, for the models that have one.
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<String>,
    /// Remarks about the fit, such as no convergence.
    notes: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ForecastOutput {
    mean: Vec<f64>,
    se: Vec<f64>,
}

/// Fit the model described by `spec` (JSON) to `csv` and return the results as
/// JSON. Errors are messages for the page, thrown as JavaScript exceptions.
#[wasm_bindgen]
pub fn fit(spec: &str, csv: &str) -> Result<String, String> {
    let spec: Spec = serde_json::from_str(spec).map_err(|e| format!("bad model spec: {e}"))?;
    let table = csv::parse(csv)?;
    let output = run(spec, &table)?;
    serde_json::to_string(&output).map_err(|e| e.to_string())
}

/// Row count and column types of `csv` as JSON:
/// `{"rows": 16, "columns": [{"name": "x", "kind": "float", "missing": 0}]}`.
#[wasm_bindgen]
pub fn describe(csv: &str) -> Result<String, String> {
    let table = csv::parse(csv)?;
    let columns: Vec<_> = table
        .names
        .iter()
        .zip(&table.columns)
        .map(|(name, values)| {
            serde_json::json!({"name": name, "kind": values.kind(), "missing": values.missing()})
        })
        .collect();
    Ok(serde_json::json!({"rows": table.rows, "columns": columns}).to_string())
}

/// Version of the ferrometrics crate this demo was built from.
#[wasm_bindgen]
pub fn ferrometrics_version() -> String {
    const MANIFEST: &str = include_str!("../../Cargo.toml");
    MANIFEST
        .lines()
        .find_map(|l| l.strip_prefix("version = \"")?.strip_suffix('"'))
        .unwrap_or("unknown")
        .to_string()
}

fn err(e: ferrometrics::Error) -> String {
    e.to_string()
}

fn run(spec: Spec, table: &csv::Table) -> Result<Output, String> {
    match spec {
        Spec::Ols { formula } => {
            let df = table.to_frame()?;
            let r = formula::ols(&formula, &df)
                .map_err(err)?
                .fit()
                .map_err(err)?;
            Ok(Output {
                model: "OLS".into(),
                names: r.exog_names.clone(),
                params: r.params.iter().copied().collect(),
                bse: r.bse.iter().copied().collect(),
                pvalues: r.pvalues.iter().copied().collect(),
                stats: vec![
                    ("nobs", r.nobs),
                    ("df_model", r.df_model),
                    ("df_resid", r.df_resid),
                    ("rsquared", r.rsquared),
                    ("rsquared_adj", r.rsquared_adj),
                    ("fvalue", r.fvalue),
                    ("f_pvalue", r.f_pvalue),
                    ("llf", r.llf),
                    ("aic", r.aic),
                    ("bic", r.bic),
                    ("scale", r.scale),
                ],
                forecast: None,
                summary: Some(r.summary()),
                notes: Vec::new(),
            })
        }
        Spec::Glm {
            formula,
            family,
            link,
        } => {
            let df = table.to_frame()?;
            let mut model = formula::glm(&formula, &df, parse_family(&family)?).map_err(err)?;
            if let Some(link) = link.as_deref().filter(|l| !l.is_empty()) {
                model = model.link(parse_link(link)?).map_err(err)?;
            }
            let r = model.fit().map_err(err)?;
            let mut notes = Vec::new();
            if !r.converged {
                notes.push(format!(
                    "IRLS did not converge in {} iterations",
                    r.iterations
                ));
            }
            Ok(Output {
                model: format!("GLM, {:?} family, {:?} link", r.family, r.link),
                names: r.exog_names.clone(),
                params: r.params.iter().copied().collect(),
                bse: r.bse.iter().copied().collect(),
                pvalues: r.pvalues.iter().copied().collect(),
                stats: vec![
                    ("nobs", r.nobs),
                    ("df_model", r.df_model),
                    ("df_resid", r.df_resid),
                    ("deviance", r.deviance),
                    ("null_deviance", r.null_deviance),
                    ("pearson_chi2", r.pearson_chi2),
                    ("scale", r.scale),
                    ("llf", r.llf),
                    ("aic", r.aic),
                    ("bic_llf", r.bic_llf),
                ],
                forecast: None,
                summary: Some(r.summary()),
                notes,
            })
        }
        Spec::Logit { formula } => {
            let df = table.to_frame()?;
            let r = formula::logit(&formula, &df)
                .map_err(err)?
                .fit()
                .map_err(err)?;
            Ok(binary_output("Logit", &r))
        }
        Spec::Probit { formula } => {
            let df = table.to_frame()?;
            let r = formula::probit(&formula, &df)
                .map_err(err)?
                .fit()
                .map_err(err)?;
            Ok(binary_output("Probit", &r))
        }
        Spec::Arima {
            column,
            order: [p, d, q],
            steps,
        } => {
            if p > MAX_ARMA_ORDER || q > MAX_ARMA_ORDER || d > MAX_DIFF_ORDER {
                return Err(format!(
                    "this page accepts p and q up to {MAX_ARMA_ORDER} and d up to {MAX_DIFF_ORDER}"
                ));
            }
            if steps > MAX_STEPS {
                return Err(format!(
                    "this page forecasts at most {MAX_STEPS} steps ahead"
                ));
            }
            let y = table.numeric(&column)?;
            let r = Arima::new(&y, (p, d, q), (0, 0, 0, 0), None)
                .map_err(err)?
                .fit()
                .map_err(err)?;
            let forecast = if steps == 0 {
                None
            } else {
                let f = r.get_forecast(steps).map_err(err)?;
                Some(ForecastOutput {
                    se: f.var_pred_mean.iter().map(|v| v.sqrt()).collect(),
                    mean: f.predicted_mean,
                })
            };
            let mut notes = Vec::new();
            if !r.converged {
                notes.push(format!(
                    "the optimizer did not converge in {} iterations",
                    r.iterations
                ));
            }
            Ok(Output {
                model: format!("ARIMA({p}, {d}, {q}) of {column}"),
                names: r.param_names.clone(),
                params: r.params.iter().copied().collect(),
                bse: r.bse.iter().copied().collect(),
                pvalues: r.pvalues.iter().copied().collect(),
                stats: vec![
                    ("nobs", r.nobs as f64),
                    ("llf", r.llf),
                    ("aic", r.aic),
                    ("bic", r.bic),
                    ("hqic", r.hqic),
                ],
                forecast,
                summary: None,
                notes,
            })
        }
    }
}

fn binary_output(model: &str, r: &BinaryResults) -> Output {
    let mut notes = Vec::new();
    if !r.converged {
        notes.push(format!(
            "Newton's method did not converge in {} iterations",
            r.iterations
        ));
    }
    if r.perfect_separation {
        notes.push("perfect separation: some estimates are not identified".into());
    }
    Output {
        model: model.into(),
        names: r.exog_names.clone(),
        params: r.params.iter().copied().collect(),
        bse: r.bse.iter().copied().collect(),
        pvalues: r.pvalues.iter().copied().collect(),
        stats: vec![
            ("nobs", r.nobs),
            ("df_model", r.df_model),
            ("df_resid", r.df_resid),
            ("llf", r.llf),
            ("llnull", r.llnull),
            ("prsquared", r.prsquared),
            ("llr", r.llr),
            ("llr_pvalue", r.llr_pvalue),
            ("aic", r.aic),
            ("bic", r.bic),
        ],
        forecast: None,
        summary: None,
        notes,
    }
}

fn parse_family(name: &str) -> Result<Family, String> {
    Ok(match name {
        "gaussian" => Family::Gaussian,
        "binomial" => Family::Binomial,
        "poisson" => Family::Poisson,
        "gamma" => Family::Gamma,
        "inverse_gaussian" => Family::InverseGaussian,
        _ => return Err(format!("unknown family {name:?}")),
    })
}

fn parse_link(name: &str) -> Result<Link, String> {
    Ok(match name {
        "identity" => Link::Identity,
        "log" => Link::Log,
        "logit" => Link::Logit,
        "probit" => Link::Probit,
        "cauchy" => Link::Cauchy,
        "cloglog" => Link::CLogLog,
        "loglog" => Link::LogLog,
        "inverse_power" => Link::InversePower,
        "inverse_squared" => Link::InverseSquared,
        "sqrt" => Link::Sqrt,
        _ => return Err(format!("unknown link {name:?}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const LONGLEY: &str = include_str!("../../examples/data/longley.csv");
    const MACRODATA: &str = include_str!("../../examples/data/macrodata.csv");

    fn fit_json(spec: Value, csv: &str) -> Value {
        serde_json::from_str(&fit(&spec.to_string(), csv).unwrap()).unwrap()
    }

    fn number(v: &Value) -> f64 {
        v.as_f64().unwrap()
    }

    #[test]
    fn ols_longley_matches_statsmodels() {
        let out = fit_json(
            serde_json::json!({"model": "ols", "formula": "TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR"}),
            LONGLEY,
        );
        assert_eq!(out["names"][0], "Intercept");
        assert_eq!(out["names"][6], "YEAR");
        // statsmodels 0.14.6: params Intercept -3482258.634596, YEAR 1829.151465
        assert!((number(&out["params"][0]) / -3_482_258.634_596 - 1.0).abs() < 1e-9);
        assert!((number(&out["params"][6]) / 1_829.151_465 - 1.0).abs() < 1e-9);
        assert_eq!(out["stats"][0], serde_json::json!(["nobs", 16.0]));
        assert!(
            out["summary"]
                .as_str()
                .unwrap()
                .contains("OLS Regression Results")
        );
    }

    #[test]
    fn glm_with_categorical_terms() {
        let dobson = "counts,outcome,treatment\n18,1,1\n17,2,1\n15,3,1\n20,1,2\n10,2,2\n20,3,2\n25,1,3\n13,2,3\n12,3,3\n";
        let out = fit_json(
            serde_json::json!({"model": "glm", "formula": "counts ~ C(outcome) + C(treatment)", "family": "poisson"}),
            dobson,
        );
        assert_eq!(
            out["names"],
            serde_json::json!([
                "Intercept",
                "C(outcome)[T.2]",
                "C(outcome)[T.3]",
                "C(treatment)[T.2]",
                "C(treatment)[T.3]"
            ])
        );
        // R: summary(glm(counts ~ outcome + treatment, family = poisson()))
        assert!((number(&out["params"][0]) - 3.044_522_437_723_423).abs() < 1e-9);
        assert!((number(&out["params"][1]) - -0.454_255_272_847_909_3).abs() < 1e-9);
        let deviance = &out["stats"][3];
        assert_eq!(deviance[0], "deviance");
        assert!((number(&deviance[1]) - 5.129_141).abs() < 1e-6);

        // A non-default link, and a link the family does not allow.
        let sqrt = fit_json(
            serde_json::json!({"model": "glm", "formula": "counts ~ C(outcome)", "family": "poisson", "link": "sqrt"}),
            dobson,
        );
        assert!(sqrt["model"].as_str().unwrap().contains("Sqrt"));
        let spec = serde_json::json!({"model": "glm", "formula": "counts ~ C(outcome)", "family": "poisson", "link": "probit"});
        assert!(
            fit(&spec.to_string(), dobson)
                .unwrap_err()
                .contains("invalid link")
        );
    }

    #[test]
    fn logit_and_probit() {
        let csv = "y,x\n0,1\n0,2\n0,3\n1,4\n0,5\n0,6\n1,7\n0,8\n1,9\n1,10\n1,11\n1,12\n";
        let logit = fit_json(
            serde_json::json!({"model": "logit", "formula": "y ~ x"}),
            csv,
        );
        // The doc example of ferrometrics::formula::logit.
        assert!((number(&logit["params"][1]) - 0.592_559_521_1).abs() < 1e-7);
        assert!(logit["notes"].as_array().unwrap().is_empty());
        let probit = fit_json(
            serde_json::json!({"model": "probit", "formula": "y ~ x"}),
            csv,
        );
        assert!((number(&probit["params"][1]) - 0.358_299_387_7).abs() < 1e-7);
    }

    #[test]
    fn arima_with_forecast() {
        let out = fit_json(
            serde_json::json!({"model": "arima", "column": "infl", "order": [1, 0, 1], "steps": 4}),
            MACRODATA,
        );
        assert_eq!(
            out["names"],
            serde_json::json!(["const", "ar.L1", "ma.L1", "sigma2"])
        );
        // statsmodels 0.14.6: llf -456.0756, forecast 2.2427 2.3385 2.4279 2.5115
        let llf = &out["stats"][1];
        assert_eq!(llf[0], "llf");
        assert!((number(&llf[1]) - -456.0756).abs() < 1e-3);
        assert!((number(&out["forecast"]["mean"][0]) - 2.2427).abs() < 1e-3);
        assert_eq!(out["forecast"]["se"].as_array().unwrap().len(), 4);
        assert!(out.get("summary").is_none());
    }

    #[test]
    fn errors_are_messages() {
        let message = |spec: Value, csv: &str| fit(&spec.to_string(), csv).unwrap_err();
        assert!(
            message(
                serde_json::json!({"model": "ols", "formula": "TOTEMP ~ nosuch"}),
                LONGLEY
            )
            .contains("nosuch")
        );
        assert!(message(serde_json::json!({"model": "lasso"}), LONGLEY).contains("bad model spec"));
        assert!(
            message(
                serde_json::json!({"model": "glm", "formula": "TOTEMP ~ GNP", "family": "tweedie"}),
                LONGLEY
            )
            .contains("unknown family")
        );
        assert!(
            message(
                serde_json::json!({"model": "arima", "column": "infl", "order": [9, 0, 0]}),
                MACRODATA
            )
            .contains("up to 5")
        );
        assert!(
            message(serde_json::json!({"model": "arima", "column": "infl", "order": [1, 0, 0], "steps": 1000}), MACRODATA)
                .contains("at most 100")
        );
        assert!(
            message(
                serde_json::json!({"model": "ols", "formula": "y ~ x"}),
                "y,x\n"
            )
            .contains("no data rows")
        );
    }

    #[test]
    fn describe_and_version() {
        let d: Value = serde_json::from_str(&describe("x,s\n1.5,a\nNA,b\n").unwrap()).unwrap();
        assert_eq!(
            d,
            serde_json::json!({"rows": 2, "columns": [
                {"name": "x", "kind": "float", "missing": 1},
                {"name": "s", "kind": "text", "missing": 0}
            ]})
        );
        let v = ferrometrics_version();
        assert!(
            v.split('.').count() == 3 && v.split('.').all(|p| p.parse::<u32>().is_ok()),
            "{v}"
        );
    }
}
