//! Regression test for issue #79, found by the differential harness (`tools/differential`):
//! `Sarimax::fit` returned "the log-likelihood is not finite" on a series that statsmodels
//! fits, because the doubling algorithm of the stationary initialization overflowed at a nearly
//! defective transition matrix (eigenvalues within 2e-7 of the unit circle, system condition
//! number 4e21). The Lyapunov equation is now solved in double-double arithmetic when doubling
//! does not converge.
//! Fixture: `uv run tools/gen_fixtures.py tsa_diff_sarimax_near_defective`.
//!
//! statsmodels' own numbers at this point are not a reference (see the fixture's docstring):
//! its bilinear solver is 12% off the exact solution, its log-likelihood is about 90 above the
//! value of an exactly initialized filter, and its forecast variances are negative. So the test
//! does not compare the log-likelihood, the residuals or the forecasts with statsmodels. It
//! asserts what is well defined: `fit()` returns a result, the numbers are finite, the forecast
//! variances are positive, the forecast means sit at the level of the series, and the fit
//! stays at the parameters where statsmodels' fit stopped (neither optimizer moves).
//!
//! `fit()` is compared with statsmodels' parameters only; `results_at` is not compared with
//! statsmodels: `serde_json` reads `-0.26171876209222233` one ulp away from the exact double,
//! and at this point the covariance of the first state (7.6e17) changes with the last bit of a
//! parameter.
//!
//! Issue #94: at neighbouring bit patterns the `f64` Kalman filter lost all digits of the
//! forecast error variance at t = 4 (it subtracts numbers of size 1e18; rounding the exact
//! initial covariance to `f64` alone already makes `F_4` negative) and returned "the
//! log-likelihood is not finite", or a log-likelihood about 2.4 too low. Where the initial
//! covariance is huge the filter now runs in double-double arithmetic
//! (`HUGE_INIT_RATIO` in src/tsa/sarimax.rs); `loglikeobs_matches_a_100_digit_filter` checks it
//! against a 100-digit filter (`tools/differential/kalman_mpref.py`) on 18 parameter vectors.

use ferrometrics::tsa::{Sarimax, Trend};
use serde::Deserialize;

/// `fit()` ends at statsmodels' parameters to the default relative tolerance (measured: 2e-12).
const PARAM_TOL: f64 = 1e-7;

#[derive(Deserialize)]
struct Case {
    x: Vec<f64>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: String,
    sm_params: Vec<f64>,
    sm_converged: bool,
    sm_forecast_var: Vec<f64>,
    steps: usize,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

fn load() -> Case {
    let path = format!(
        "{}/tests/fixtures/tsa_diff_sarimax_near_defective.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(f.cases.len(), 1);
    f.cases.into_iter().next().unwrap()
}

fn model(c: &Case) -> Sarimax {
    Sarimax::new(&c.x, c.order, c.seasonal_order, Trend::N).unwrap()
}

#[test]
fn fixture_is_the_documented_point() {
    let c = load();
    // statsmodels did not move from its start, and its forecast variances are unusable.
    assert_eq!(c.trend, "n", "the model below is built without a trend");
    assert!(!c.sm_converged);
    assert!(c.sm_forecast_var.iter().all(|v| *v < 0.0));
}

#[test]
fn fit_returns_finite_numbers_with_positive_forecast_variances() {
    let c = load();
    let r = model(&c)
        .fit()
        .expect("fit returned an error where statsmodels returns a result");
    assert!(r.llf.is_finite() && r.aic.is_finite() && r.bic.is_finite() && r.hqic.is_finite());
    assert!(r.llf_obs.iter().all(|v| v.is_finite()));
    assert!(r.resid.iter().all(|v| v.is_finite()));
    let fc = r.get_forecast(c.steps).unwrap();
    let mean = c.x.iter().sum::<f64>() / c.x.len() as f64;
    let sd = (c.x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / c.x.len() as f64).sqrt();
    for i in 0..c.steps {
        assert!(
            fc.var_pred_mean[i].is_finite() && fc.var_pred_mean[i] > 0.0,
            "forecast var[{i}] = {}",
            fc.var_pred_mean[i]
        );
        assert!(
            (fc.predicted_mean[i] - mean).abs() < 5.0 * sd,
            "forecast mean[{i}] = {} for a series at {mean} (sd {sd})",
            fc.predicted_mean[i]
        );
    }
    // The complex-step scores of the covariance do not exist here (the fallback of the
    // initialization serves real evaluations only), so the covariance is NaN, as at a unit root.
    assert!(r.cov_params.iter().all(|v| v.is_nan()));
    assert!(r.bse.iter().all(|v| v.is_nan()));
    // The point is where statsmodels' fit stopped: neither optimizer leaves it.
    for (i, (a, b)) in r.params.iter().zip(&c.sm_params).enumerate() {
        let rel = (a - b).abs() / b.abs().max(1.0);
        assert!(
            rel < PARAM_TOL,
            "param {i}: {a} against {b} (relative {rel:e})"
        );
    }
}

/// `ar.L2` from four ulps below to four above statsmodels' value, for `sigma2` of this fixture
/// and of issue #79 (`-0.0` for `ma.L1`, the other two parameters as statsmodels'), with the
/// log-likelihood and its first six terms from a 100-digit Kalman filter started from the exact
/// stationary initialization:
/// `uv run tools/differential/kalman_mpref.py tests/fixtures/tsa_diff_sarimax_near_defective.json
/// 1.2617187345221268 <ar.L2> -0.0 0.9999993214594909 <sigma2>`.
#[allow(clippy::excessive_precision)]
#[rustfmt::skip]
const NEIGHBOURS: [(f64, f64, f64, [f64; 6]); 18] = [
    (
        -0.26171876209222256,
        0.01669250974523664,
        -131.520982963114025519915402963,
        [
            -21.5063884877345792081559539361,
            -5.64049366665753130863036228787,
            -5.60341723866113383672176282436,
            -5.5806583072128553916338941322,
            0.880371743238107085343788360817,
            0.764972327676336106681390438787,
        ],
    ),
    (
        -0.2617187620922225,
        0.01669250974523664,
        -131.520982963399347219592226172,
        [
            -21.5063884878772413067500178812,
            -5.64049366673051125765697100477,
            -5.60341723870332439560274930529,
            -5.58065830724034687943680900983,
            0.880371743238107060983906033407,
            0.764972327676336049609948355571,
        ],
    ),
    (
        -0.26171876209222245,
        0.01669250974523664,
        -131.520982963684668919350459279,
        [
            -21.506388488019903405384786775,
            -5.64049366680349120671457346574,
            -5.6034172387455149544919354152,
            -5.58065830726783836724123546318,
            0.880371743238107036624023705997,
            0.764972327676335992538506272354,
        ],
    ),
    (
        -0.2617187620922224,
        0.01669250974523664,
        -131.520982963969990619190102283,
        [
            -21.5063884881625655040602606175,
            -5.64049366687647115580316967078,
            -5.6034172387877055133893211541,
            -5.58065830729532985504717349224,
            0.880371743238107012264141378586,
            0.764972327676335935467064189137,
        ],
    ),
    (
        -0.26171876209222233,
        0.01669250974523664,
        -131.520982964255312319111155185,
        [
            -21.5063884883052276027764394089,
            -5.64049366694945110492275961994,
            -5.60341723882989607229490652198,
            -5.58065830732282134285462309703,
            0.880371743238106987904259051176,
            0.764972327676335878395622105921,
        ],
    ),
    (
        -0.2617187620922223,
        0.01669250974523664,
        -131.520982964540634019113617984,
        [
            -21.5063884884478897015333231492,
            -5.64049366702243105407334331322,
            -5.60341723887208663120869151885,
            -5.58065830735031283066358427753,
            0.880371743238106963544376723765,
            0.764972327676335821324180022704,
        ],
    ),
    (
        -0.2617187620922222,
        0.01669250974523664,
        -131.520982964825955719197490682,
        [
            -21.5063884885905518003309118382,
            -5.64049366709541100325492075064,
            -5.60341723891427719013067614472,
            -5.58065830737780431847405703375,
            0.880371743238106939184494396355,
            0.764972327676335764252737939488,
        ],
    ),
    (
        -0.26171876209222217,
        0.01669250974523664,
        -131.520982965111277419362773276,
        [
            -21.5063884887332138991692054762,
            -5.64049366716839095246749193223,
            -5.60341723895646774906086039957,
            -5.58065830740529580628604136569,
            0.880371743238106914824612068944,
            0.764972327676335707181295856271,
        ],
    ),
    (
        -0.2617187620922221,
        0.01669250974523664,
        -131.520982965396599119609465769,
        [
            -21.5063884888758759980482040631,
            -5.64049366724137090171105685801,
            -5.60341723899865830799924428343,
            -5.58065830743278729409953727334,
            0.880371743238106890464729741534,
            0.764972327676335650109853773054,
        ],
    ),
    (
        -0.26171876209222256,
        0.01669250975330082,
        -131.520982881186312104058388024,
        [
            -21.5063884879761299970653559989,
            -5.6404936668990819197485107759,
            -5.6034172389026846181678680861,
            -5.58065830745440615963352391116,
            0.880371743098785220284924803179,
            0.764972327609903228123539640278,
        ],
    ),
    (
        -0.2617187620922225,
        0.01669250975330082,
        -131.520982881471633803735212411,
        [
            -21.5063884881187920956594199439,
            -5.64049366697206186877511951875,
            -5.60341723894487517704885455957,
            -5.58065830748189764743643879916,
            0.880371743098785195925042495071,
            0.764972327609903171052097584632,
        ],
    ),
    (
        -0.26171876209222245,
        0.01669250975330082,
        -131.520982881756955503493446696,
        [
            -21.5063884882614541942941888377,
            -5.64049366704504181783272200566,
            -5.60341723898706573593804066203,
            -5.58065830750938913524086526288,
            0.880371743098785171565160186964,
            0.764972327609903113980655528987,
        ],
    ),
    (
        -0.2617187620922224,
        0.01669250975330082,
        -131.520982882042277203333090878,
        [
            -21.5063884884041162929696626803,
            -5.64049366711802176692131823666,
            -5.60341723902925629483542639346,
            -5.58065830753688062304680330232,
            0.880371743098785147205277878856,
            0.764972327609903056909213473342,
        ],
    ),
    (
        -0.26171876209222233,
        0.01669250975330082,
        -131.520982882327598903254144958,
        [
            -21.5063884885467783916858414717,
            -5.64049366719100171604090821177,
            -5.60341723907144685374101175389,
            -5.58065830756437211085425291747,
            0.880371743098785122845395570749,
            0.764972327609902999837771417696,
        ],
    ),
    (
        -0.2617187620922223,
        0.01669250975330082,
        -131.520982882612920603256608936,
        [
            -21.5063884886894404904427252119,
            -5.64049366726398166519149193099,
            -5.6034172391136374126547967433,
            -5.58065830759186359866321410835,
            0.880371743098785098485513262641,
            0.764972327609902942766329362051,
        ],
    ),
    (
        -0.2617187620922222,
        0.01669250975330082,
        -131.520982882898242303340482811,
        [
            -21.506388488832102589240313901,
            -5.64049366733696161437306939437,
            -5.60341723915582797157678136171,
            -5.58065830761935508647368687494,
            0.880371743098785074125630954534,
            0.764972327609902885694887306406,
        ],
    ),
    (
        -0.26171876209222217,
        0.01669250975330082,
        -131.520982883183564003505766584,
        [
            -21.506388488974764688078607539,
            -5.64049366740994156358564060191,
            -5.60341723919801853050696560911,
            -5.58065830764684657428567121725,
            0.880371743098785049765748646426,
            0.76497232760990282862344525076,
        ],
    ),
    (
        -0.2617187620922221,
        0.01669250975330082,
        -131.520982883468885703752460255,
        [
            -21.5063884891174267869576061258,
            -5.64049366748292151282920555364,
            -5.60341723924020908944534948551,
            -5.58065830767433806209916713528,
            0.880371743098785025405866338319,
            0.764972327609902771552003195115,
        ],
    ),
];

/// Measured: 1.9e-14 at most (relative), against 1.7e-2 to 2.3e-2 or an error before the fix.
const LLF_TOL: f64 = 1e-12;
/// Absolute, on terms of up to 21.5 in size (the first one has `ln(7.6e17)`): measured 1.9e-12
/// at most.
const TERM_TOL: f64 = 1e-10;

#[test]
fn loglikeobs_matches_a_100_digit_filter() {
    let c = load();
    let m = model(&c);
    for (ar2, sigma2, llf, terms) in NEIGHBOURS {
        let p = [1.2617187345221268, ar2, -0.0, 0.9999993214594909, sigma2];
        let obs = m
            .loglikeobs(&p)
            .unwrap_or_else(|e| panic!("ar.L2 = {ar2}, sigma2 = {sigma2}: {e}"));
        let total: f64 = obs.iter().sum();
        let rel = ((total - llf) / llf).abs();
        assert!(
            rel < LLF_TOL,
            "ar.L2 = {ar2}, sigma2 = {sigma2}: llf {total} against {llf} ({rel:e})"
        );
        for (t, (a, b)) in obs.iter().zip(&terms).enumerate() {
            assert!(
                (a - b).abs() < TERM_TOL,
                "ar.L2 = {ar2}, sigma2 = {sigma2}, t = {t}: {a} against {b}"
            );
        }
        let r = m.results_at(&p).unwrap();
        assert_eq!(r.llf, total);
        let fc = r.get_forecast(c.steps).unwrap();
        assert!(fc.var_pred_mean.iter().all(|v| v.is_finite() && *v > 0.0));
    }
}
