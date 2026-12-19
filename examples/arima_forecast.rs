//! ARIMA(1,0,1) on US quarterly inflation, then a 4-quarter forecast with 95%
//! intervals.
//!
//! ```sh
//! cargo run --release --example arima_forecast
//! ```
//!
//! The same model in Python:
//!
//! ```python
//! import statsmodels.api as sm
//! from statsmodels.tsa.arima.model import ARIMA
//! infl = sm.datasets.macrodata.load_pandas().data["infl"]
//! res = ARIMA(infl, order=(1, 0, 1)).fit()
//! print(res.params, res.llf, res.forecast(4))
//! # const 3.6931, ar.L1 0.9340, ma.L1 -0.5754, sigma2 5.2119; llf -456.0756
//! # forecast 2.2427 2.3385 2.4279 2.5115
//! ```
//!
//! The estimates come from this crate's own optimizer, so they agree with
//! statsmodels to the optimizer tolerance (about 1e-4 here), not to every digit.
//! The macro data (Federal Reserve Bank of St. Louis) are public domain.

#[path = "support/csv.rs"]
mod csv;

use ferrometrics::tsa::Arima;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let columns = csv::read_numeric_csv(&csv::data_path("macrodata.csv"))?;
    let infl = &columns["infl"];

    let res = Arima::new(infl, (1, 0, 1), (0, 0, 0, 0), None)?.fit()?;
    println!("{:<8} {:>10} {:>10} {:>8}", "", "coef", "std err", "P>|z|");
    for (i, name) in res.param_names.iter().enumerate() {
        println!(
            "{name:<8} {:>10.4} {:>10.4} {:>8.3}",
            res.params[i], res.bse[i], res.pvalues[i]
        );
    }
    println!("log-likelihood {:.4}, AIC {:.2}", res.llf, res.aic);

    let fc = res.get_forecast(4)?;
    let (lower, upper) = fc.conf_int(0.05)?;
    println!("\nquarter  forecast   95% interval");
    for h in 0..4 {
        println!(
            "t+{}     {:>8.4}   [{:.4}, {:.4}]",
            h + 1,
            fc.predicted_mean[h],
            lower[h],
            upper[h]
        );
    }
    Ok(())
}
