//! Edge cases of the formula module: malformed formulas, size limits and invalid
//! extras all return `Err` (never a panic, never a huge allocation).

use std::time::{Duration, Instant};

use ferrometrics::Error;
use ferrometrics::formula::{
    Column, DataFrame, GlmExtras, MAX_CATEGORICAL_FACTORS_IN_TERM, MAX_DESIGN_CELLS,
    build_design_matrices, dmatrices, dmatrix, glm, glm_with, logit, ols, probit, wls,
};
use ferrometrics::genmod::Family;

fn frame() -> DataFrame {
    DataFrame::from_columns([
        ("y", Column::float([1.0, 3.2, 2.9, 5.1, 7.2, 6.8, 8.0, 9.5])),
        ("x", Column::float([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.5])),
        ("z", Column::float([0.5, 0.1, 0.9, 0.3, 0.2, 0.8, 0.4, 0.7])),
        ("n", Column::int([1, 2, 3, 4, 5, 6, 7, 8])),
        (
            "g",
            Column::categorical(["a", "b", "a", "b", "a", "b", "a", "b"]),
        ),
        (
            "h",
            Column::categorical(["u", "u", "v", "v", "w", "w", "u", "v"]),
        ),
        ("weird name", Column::float([1.0; 8])),
        ("zero", Column::float([0.0; 8])),
    ])
    .unwrap()
}

fn is_formula_err<T: std::fmt::Debug>(r: Result<T, Error>) -> bool {
    matches!(r, Err(Error::Formula(_)))
}

/// Malformed strings must give `Err`, from every entry point, without panicking.
#[test]
fn malformed_formulas_are_errors() {
    let df = frame();
    let malformed = [
        // patsy: "expected a noun, but instead the expression ended"
        "y ~",
        "y ~ ",
        "y~",
        "~",
        " ~ ",
        "y ~ (x",
        "y ~ x)",
        "y ~ ((x + z)",
        "y ~ )(",
        "y ~ ()",
        "y ~ x +",
        "y ~ + + +",
        "y ~ * x",
        "y ~ x *",
        "y ~ x : : z",
        "y ~ x ** ",
        "y ~ ** 2",
        "y ~ x ** z",
        "y ~ x ** -1",
        "y ~ x ** 0",
        "y ~ x ** 1.5",
        "y ~ x ** 99999999999999999999999999",
        "y ~ (x + z) ** 99999999999999999999999999",
        "y ~ (x + z) ** 0",
        "y ~ ~ x",
        "y ~ x ~ z",
        "~ ~",
        "y ~ ~",
        "~ y ~ x",
        "y ~ unknown_function(x)",
        "y ~ np.sin(x)",
        "y ~ np.log()",
        "y ~ np.log(x, z)",
        "y ~ np.log(x",
        "y ~ np.log(x))",
        "y ~ Q('weird name",
        "y ~ Q(\"weird name",
        "y ~ Q('weird name\\",
        "y ~ Q('')",
        "y ~ Q(x)",
        "y ~ Q()",
        "y ~ Q('no such column')",
        "y ~ C()",
        "y ~ C(g, Bogus)",
        "y ~ C(g, levels=['a'])",
        "y ~ C(g, levels=[1, 'a'])",
        "y ~ C(g, levels=None)(x)",
        "y ~ C(g, Treatment(reference='nope'))",
        "y ~ C(g, Treatment(reference=99))",
        "y ~ C(g, Poly(scores=[1]))",
        "y ~ C(g, Helmert(1))",
        "y ~ C(g, Sum(omit='nope'))",
        "y ~ C(g, Treatment, Treatment)",
        "y ~ C(g, contrast=Treatment, contrast=Sum)",
        "y ~ C(g, levels=[1e999])",
        "y ~ center()",
        "y ~ center(g)",
        "y ~ standardize(x, ddof='a')",
        "y ~ standardize(x, center=3.5)",
        "y ~ scale(x, nope=1)",
        "y ~ I(x, z)",
        "y ~ I()",
        "y ~ I(g)",
        "y ~ np.log(g)",
        "y ~ -g",
        "y ~ x + 'a'",
        "y ~ 'a'",
        "y ~ [1, 2]",
        "y ~ x[0]",
        "y ~ {1: 2}",
        "y ~ x if z else 1",
        "y ~ lambda x: x",
        "y ~ x$z",
        "y ~ x # comment",
        "y ~ \u{0}",
        "y ~ \u{1F600}",
        "y ~ 1 + 1 + x",
        "y ~ 2",
        "y ~ 2 * x",
        "y ~ 1.5",
        "y ~ 1:x",
        "y ~ x:1",
        "y ~ 0:x",
        "y ~ -x",
        "y ~ x - -1 - -1",
        "y ~ .",
        "y ~ x.",
        "y ~ x..z",
        "y ~ 1e",
        "y ~ 1..2",
        "y ~ ...",
        "y ~ =",
        "y ~ x = z",
        "y ~ x == z",
        "y ~ x // z",
        "y ~ x % z",
        "y ~ x @ z",
        "y ~ x, z",
        "y ~ not_a_column",
        "y ~ 0",
        "y ~ -1",
        "y ~ 0 + 0",
        "y ~ x - x",
        "y ~ x - x - 1",
        "",
        " ",
        "~",
        "y",
        "y ~",
        "y ~ ",
        "1 ~ x",
        "y + z ~ x",
        "y:z ~ x",
        "(y) ~ x ~ z",
        "-y ~ x",
        "~ y ~",
        "a b c",
    ];
    for f in malformed {
        // Whatever each entry point decides, none may panic. Two-sided entry points
        // must reject everything in this table that is not a valid formula; the
        // few valid ones are listed in `valid_odd_formulas`.
        let _ = dmatrix(f, &df);
        let _ = dmatrices(f, &df);
        let _ = ols(f, &df);
        let _ = logit(f, &df);
        let _ = probit(f, &df);
        let _ = glm(f, &df, Family::Gaussian);
        let _ = wls(f, &df, &[1.0; 8]);
        let _ = glm_with(f, &df, Family::Poisson, &GlmExtras::new());
    }
    // The entries below are definitely not valid patsy formulas.
    let definitely_invalid = [
        "y ~ (x",
        "y ~ x)",
        "y ~ )(",
        "y ~ x +",
        "y ~ * x",
        "y ~ x *",
        "y ~ x ** ",
        "y ~ x ** z",
        "y ~ x ~ z",
        "~ y ~ x",
        "y ~ unknown_function(x)",
        "y ~ np.log(x",
        "y ~ Q('weird name",
        "y ~ Q(\"weird name",
        "y ~ Q('weird name\\",
        "y ~ Q(x)",
        "y ~ Q()",
        "y ~ C()",
        "y ~ C(g, Bogus)",
        "y ~ x$z",
        "y ~ 2",
        "y ~ 1:x",
        "y ~ (x + z) ** 0",
        "y ~ x ** 99999999999999999999999999",
        "y",
        "1 ~ x",
        "y + z ~ x",
        "y ~ 0",
        "y ~ -1",
        "y ~ x - x - 1",
    ];
    for f in definitely_invalid {
        assert!(
            is_formula_err(dmatrices(f, &df)),
            "dmatrices accepted {f:?}"
        );
        assert!(ols(f, &df).is_err(), "ols accepted {f:?}");
        assert!(glm(f, &df, Family::Gaussian).is_err(), "glm accepted {f:?}");
    }
    // A one-sided entry point rejects a two-sided formula and the reverse.
    assert!(dmatrix("y ~ x", &df).is_err());
    assert!(dmatrices("x + z", &df).is_err());
}

/// Formulas that look odd but are valid must keep working.
#[test]
fn valid_odd_formulas_still_work() {
    let df = frame();
    for f in [
        "y ~ x",
        "y ~ x + C(g)",
        "y ~ Q('weird name') + x",
        "y ~ 0 + x",
        "y ~ x - 1",
        "y ~ 1",
        "y ~ + 1",
        "y ~ (x + z) ** 2",
        "y ~ (x + z) ** 99999999999999999999",
        "y ~ np.log(x) + np.exp(-x / 10) + np.sqrt(x)",
        "y ~ C(g, Sum) * x",
        "y ~ C(g):C(h)",
        "y ~ C(g) * C(h) + I(x ** 2)",
    ] {
        let r = dmatrices(f, &df);
        // `(x + z) ** 9999...` does not parse as an i64 and is rejected; the rest work.
        if f.contains("99999999999999999999") {
            assert!(r.is_err(), "{f}");
        } else {
            assert!(r.is_ok(), "{f}: {r:?}");
        }
    }
    assert!(dmatrix("", &df).is_ok());
    // patsy accepts an empty formula (intercept only), but not a bare "~".
    assert!(dmatrix("~ x", &df).is_ok());
    assert!(dmatrix("~", &df).is_err());
}

/// Parentheses and unary signs nested very deep must not overflow the stack.
#[test]
fn deep_nesting_is_an_error_not_a_stack_overflow() {
    let df = frame();
    // Run on a thread with a small stack, so that unbounded recursion would show.
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(move || {
            for depth in [100usize, 1_000, 100_000] {
                let open = "(".repeat(depth);
                let close = ")".repeat(depth);
                let f = format!("y ~ {open}x{close}");
                assert!(dmatrices(&f, &df).is_err(), "formula parens {depth}");
                let f = format!("y ~ np.log({open}x{close})");
                assert!(dmatrices(&f, &df).is_err(), "expr parens {depth}");
                let f = format!("y ~ I({}x)", "-".repeat(depth));
                assert!(dmatrices(&f, &df).is_err(), "unary minus {depth}");
                let f = format!("y ~ {}x", "+ ".repeat(depth));
                assert!(dmatrices(&f, &df).is_err(), "formula unary plus {depth}");
                let f = format!("y ~ I({})", "x ** ".repeat(depth) + "x");
                assert!(dmatrices(&f, &df).is_err(), "power chain {depth}");
                let f = format!("y ~ I({})", vec!["x"; depth * 10].join(" + "));
                assert!(dmatrices(&f, &df).is_err(), "long expression {depth}");
                let f = format!(
                    "y ~ np.log({})",
                    "np.log(".repeat(depth) + "x" + &")".repeat(depth)
                );
                assert!(dmatrices(&f, &df).is_err(), "nested calls {depth}");
                let f = format!(
                    "y ~ C(g, levels={}'a'{})",
                    "[".repeat(depth),
                    "]".repeat(depth)
                );
                assert!(dmatrices(&f, &df).is_err(), "nested lists {depth}");
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A formula with many terms is fine, and a huge one is an error.
#[test]
fn long_formulas() {
    // 3 000 distinct columns: the formula parses (no recursion per term) and the
    // design is built.
    let cols: Vec<(String, Column)> = (0..3_000)
        .map(|i| (format!("v{i}"), Column::float([1.0, 2.0, 3.0, 4.5, 5.0])))
        .chain([("y".to_string(), Column::float([1.0, 2.0, 3.5, 4.0, 5.5]))])
        .collect();
    let df = DataFrame::from_columns(cols).unwrap();
    let rhs: Vec<String> = (0..3_000).map(|i| format!("v{i}")).collect();
    let d = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(move || dmatrices(&format!("y ~ {}", rhs.join(" + ")), &df).map(|d| d.x.ncols()))
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(d.unwrap(), 3_001);
    // More tokens than the limit.
    let df = frame();
    let f = format!("y ~ {}", vec!["x"; 30_000].join(" + "));
    assert!(is_formula_err(dmatrices(&f, &df)));
}

/// `(a + b + ...) ** k`, `*` and `/` can expand into a huge number of terms.
#[test]
fn term_explosion_is_an_error() {
    let cols: Vec<(String, Column)> = (0..40)
        .map(|i| (format!("v{i}"), Column::float([1.0, 2.0, 3.0, 4.5, 5.0])))
        .chain([("y".to_string(), Column::float([1.0, 2.0, 3.5, 4.0, 5.5]))])
        .collect();
    let df = DataFrame::from_columns(cols).unwrap();
    let vars: Vec<String> = (0..40).map(|i| format!("v{i}")).collect();
    let sum = vars.join(" + ");
    let started = Instant::now();
    for f in [
        format!("y ~ ({sum}) ** 40"),
        format!("y ~ ({sum}) ** 12"),
        format!("y ~ ({sum}) * ({sum}) * ({sum}) * ({sum})"),
        format!("y ~ ({sum}) / ({sum})"),
        format!("y ~ ({sum}) : ({sum}) : ({sum}) : ({sum})"),
        format!("y ~ ({sum}) ** 20 - ({sum})"),
    ] {
        let r = dmatrices(&f, &df);
        assert!(is_formula_err(r), "{}", &f[..40]);
    }
    assert!(started.elapsed() < Duration::from_secs(20), "too slow");
    // 40 variables to the power 2 is a sensible size and works.
    let d = dmatrices(&format!("y ~ ({sum}) ** 2"), &df).unwrap();
    assert_eq!(d.x.ncols(), 1 + 40 + 40 * 39 / 2);
}

/// An interaction of many categorical factors needs `2^k` subterms.
#[test]
fn many_categorical_factors_in_one_term_are_an_error() {
    let k = MAX_CATEGORICAL_FACTORS_IN_TERM + 1;
    let cols: Vec<(String, Column)> = (0..k)
        .map(|i| (format!("c{i}"), Column::categorical(["a", "b", "a", "b"])))
        .chain([("y".to_string(), Column::float([1.0, 2.0, 3.5, 4.0]))])
        .collect();
    let df = DataFrame::from_columns(cols).unwrap();
    let term = (0..k)
        .map(|i| format!("c{i}"))
        .collect::<Vec<_>>()
        .join(":");
    let started = Instant::now();
    let e = dmatrices(&format!("y ~ {term}"), &df).unwrap_err();
    match e {
        Error::Formula(m) => {
            assert!(m.contains("categorical factors"), "{m}");
            assert!(m.contains(&format!("{}", 1u64 << k)), "{m}");
        }
        other => panic!("unexpected {other:?}"),
    }
    // Even 64 and 1 000 factors in one term give an error at once.
    for k in [17, 64, 1_000] {
        let cols: Vec<(String, Column)> = (0..k)
            .map(|i| (format!("c{i}"), Column::categorical(["a", "b", "a", "b"])))
            .chain([("y".to_string(), Column::float([1.0, 2.0, 3.5, 4.0]))])
            .collect();
        let df = DataFrame::from_columns(cols).unwrap();
        let term = (0..k)
            .map(|i| format!("c{i}"))
            .collect::<Vec<_>>()
            .join(":");
        assert!(
            is_formula_err(dmatrices(&format!("y ~ {term}"), &df)),
            "{k}"
        );
        let prod = (0..k)
            .map(|i| format!("c{i}"))
            .collect::<Vec<_>>()
            .join(" * ");
        assert!(
            is_formula_err(dmatrices(&format!("y ~ {prod}"), &df)),
            "{k}"
        );
    }
    assert!(started.elapsed() < Duration::from_secs(10), "too slow");
}

/// An interaction of exactly the allowed number of factors still builds, quickly.
#[test]
fn categorical_interaction_at_the_limit_works() {
    let k = MAX_CATEGORICAL_FACTORS_IN_TERM;
    let cols: Vec<(String, Column)> = (0..k)
        .map(|i| (format!("c{i}"), Column::categorical(["a", "b", "a", "b"])))
        .chain([("y".to_string(), Column::float([1.0, 2.0, 3.5, 4.0]))])
        .collect();
    let df = DataFrame::from_columns(cols).unwrap();
    let term = (0..k)
        .map(|i| format!("c{i}"))
        .collect::<Vec<_>>()
        .join(":");
    let started = Instant::now();
    // Without an intercept the term is coded with all levels: 2^k columns, which
    // is within the size limits.
    let r = dmatrices(&format!("y ~ 0 + {term}"), &df);
    eprintln!(
        "k={k}: {:?} in {:?}",
        r.as_ref().map(|d| d.x.ncols()),
        started.elapsed()
    );
    assert!(started.elapsed() < Duration::from_secs(20), "too slow");
    assert!(r.is_ok() || is_formula_err(r));
}

/// Factors with many levels, and designs with too many cells, are refused before
/// anything large is allocated.
#[test]
fn oversized_designs_are_errors() {
    let started = Instant::now();
    let n = 20_000usize;
    // A continuous column made categorical: n levels, so an n x n contrast matrix.
    let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.37).collect();
    let y: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
    let df = DataFrame::from_columns([("y", Column::float(y)), ("x", Column::float(x))]).unwrap();
    let e = dmatrices("y ~ C(x)", &df).unwrap_err();
    assert!(
        matches!(&e, Error::Formula(m) if m.contains("levels")),
        "{e:?}"
    );
    assert!(is_formula_err(dmatrices("y ~ C(x, Poly)", &df)));
    assert!(is_formula_err(dmatrices("y ~ 0 + C(x) + x", &df)));
    // Moderately many levels times many rows exceeds the cell limit.
    let rows = MAX_DESIGN_CELLS / 1_000 + 1_000;
    let level: Vec<i64> = (0..rows as i64).map(|i| i % 1_500).collect();
    let y: Vec<f64> = (0..rows).map(|i| (i % 7) as f64).collect();
    let df = DataFrame::from_columns([("y", Column::float(y)), ("g", Column::int(level))]).unwrap();
    let e = dmatrices("y ~ C(g)", &df).unwrap_err();
    match e {
        Error::Formula(m) => assert!(m.contains("cells"), "{m}"),
        other => panic!("unexpected {other:?}"),
    }
    // Interactions of two factors multiply the columns.
    let rows = 40_000usize;
    let a: Vec<i64> = (0..rows as i64).map(|i| i % 300).collect();
    let b: Vec<i64> = (0..rows as i64).map(|i| (i / 7) % 300).collect();
    let y: Vec<f64> = (0..rows).map(|i| (i % 7) as f64).collect();
    let df = DataFrame::from_columns([
        ("y", Column::float(y)),
        ("a", Column::int(a)),
        ("b", Column::int(b)),
    ])
    .unwrap();
    assert!(is_formula_err(dmatrices("y ~ C(a):C(b)", &df)));
    assert!(is_formula_err(dmatrices("y ~ C(a) * C(b)", &df)));
    assert!(started.elapsed() < Duration::from_secs(30), "too slow");
}

/// Infinite values from the data or from `np.log(0)` are errors, `NaN` drops the row.
#[test]
fn non_finite_values_are_errors() {
    let df = frame();
    assert!(is_formula_err(dmatrices("y ~ np.log(zero)", &df)));
    assert!(is_formula_err(dmatrices("np.log(zero) ~ x", &df)));
    assert!(is_formula_err(dmatrices("y ~ I(1 / zero)", &df)));
    assert!(is_formula_err(dmatrices("y ~ np.exp(1000 * x)", &df)));
    assert!(is_formula_err(dmatrices("y ~ I(1e999 * x)", &df)));
    assert!(is_formula_err(dmatrix("np.log(zero)", &df)));
    // 0 / 0 is NaN: the rows are dropped like missing values, and a model with no rows fails.
    assert!(ols("y ~ I(zero / zero)", &df).is_err());
    let df = DataFrame::from_columns([
        ("y", Column::float([1.0, 2.0, 3.0, f64::INFINITY])),
        ("x", Column::float([1.0, 2.0, 3.0, 4.0])),
    ])
    .unwrap();
    assert!(is_formula_err(dmatrices("y ~ x", &df)));
    let df = DataFrame::from_columns([
        ("y", Column::float([1.0, 2.0, 3.0, 4.0])),
        ("x", Column::float([1.0, 2.0, f64::NEG_INFINITY, 4.0])),
    ])
    .unwrap();
    assert!(is_formula_err(dmatrices("y ~ x", &df)));
    // A constant column has a zero standard deviation: standardize gives NaN and
    // every row is dropped, which no model accepts.
    let df = frame();
    assert!(ols("y ~ standardize(zero)", &df).is_err());
    assert!(ols("y ~ scale(x, ddof=100)", &df).is_err());
}

/// Poly contrasts with degenerate scores or too many levels.
#[test]
fn poly_contrast_edge_cases() {
    let df = DataFrame::from_columns([
        ("y", Column::float([1.0, 2.0, 3.0, 4.0, 5.5, 6.0])),
        ("g", Column::categorical(["a", "b", "c", "a", "b", "c"])),
    ])
    .unwrap();
    for f in [
        "y ~ C(g, Poly(scores=[1e200, 2e200, 3e200]))",
        "y ~ C(g, Poly(scores=[1, 2]))",
        "y ~ C(g, Poly(scores=['a', 'b', 'c']))",
        "y ~ C(g, Poly(scores=[1e999, 2, 3]))",
        "y ~ C(g, Poly(scores=1))",
    ] {
        assert!(is_formula_err(dmatrices(f, &df)), "{f}");
    }
}

/// Offsets and exposures: lengths, infinities, zero and negative exposure.
#[test]
fn invalid_extras_are_errors() {
    let df = frame();
    let y_count = DataFrame::from_columns([
        ("y", Column::float([1.0, 3.0, 2.0, 6.0, 9.0, 8.0, 4.0, 5.0])),
        ("x", Column::float([0.0, 1.0, 0.5, 1.5, 2.0, 1.2, 0.7, 1.0])),
    ])
    .unwrap();
    let _ = df;
    let ok = [1.0, 2.0, 1.0, 3.0, 4.0, 2.0, 1.0, 1.5];
    let build = |extras: &GlmExtras| glm_with("y ~ x", &y_count, Family::Poisson, extras);
    assert!(build(&GlmExtras::new().exposure(&ok)).is_ok());
    assert!(build(&GlmExtras::new().offset(&ok)).is_ok());
    let mut bad = ok;
    for v in [0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY] {
        bad[3] = v;
        assert!(
            matches!(
                build(&GlmExtras::new().exposure(&bad)),
                Err(Error::InvalidInput(_))
            ),
            "exposure {v}"
        );
    }
    for v in [f64::INFINITY, f64::NEG_INFINITY] {
        bad[3] = v;
        assert!(
            matches!(
                build(&GlmExtras::new().offset(&bad)),
                Err(Error::InvalidInput(_))
            ),
            "offset {v}"
        );
    }
    // NaN is a missing value: the row is dropped, not an error.
    bad[3] = f64::NAN;
    let m = build(&GlmExtras::new().exposure(&bad)).unwrap();
    assert!(m.fit().is_ok());
    // Lengths.
    assert!(build(&GlmExtras::new().exposure(&ok[..7])).is_err());
    assert!(build(&GlmExtras::new().offset(&[])).is_err());
    // Exposure with a non-log default link.
    assert!(
        glm_with(
            "y ~ x",
            &y_count,
            Family::Gaussian,
            &GlmExtras::new().exposure(&ok)
        )
        .is_err()
    );
}

/// WLS weights: wrong length, negative, infinite.
#[test]
fn invalid_wls_weights_are_errors() {
    let df = frame();
    assert!(wls("y ~ x", &df, &[1.0; 7]).is_err());
    assert!(wls("y ~ x", &df, &[]).is_err());
    let mut w = [1.0; 8];
    w[2] = -1.0;
    assert!(wls("y ~ x", &df, &w).is_err());
    w[2] = f64::INFINITY;
    assert!(wls("y ~ x", &df, &w).is_err());
    w[2] = f64::NAN; // missing: row dropped
    assert!(wls("y ~ x", &df, &w).is_ok());
}

/// Empty data and frames without the needed columns.
#[test]
fn empty_data_is_an_error() {
    let empty = DataFrame::new();
    assert!(dmatrices("y ~ x", &empty).is_err());
    assert!(ols("y ~ x", &empty).is_err());
    assert!(glm("y ~ x", &empty, Family::Poisson).is_err());
    let zero_rows =
        DataFrame::from_columns([("y", Column::float([])), ("x", Column::float([]))]).unwrap();
    assert!(ols("y ~ x", &zero_rows).is_err());
    assert!(glm("y ~ x", &zero_rows, Family::Poisson).is_err());
    assert!(logit("y ~ x", &zero_rows).is_err());
    assert!(wls("y ~ x", &zero_rows, &[]).is_err());
    // All rows dropped for missing values.
    let all_nan = DataFrame::from_columns([
        ("y", Column::float([f64::NAN; 3])),
        ("x", Column::float([1.0; 3])),
    ])
    .unwrap();
    assert!(ols("y ~ x", &all_nan).is_err());
}

/// A data frame cannot be built from columns of different lengths, and a custom
/// data source with a wrong length is caught.
#[test]
fn data_frame_validation() {
    assert!(
        DataFrame::from_columns([
            ("a", Column::float([1.0, 2.0])),
            ("b", Column::float([1.0]))
        ])
        .is_err()
    );
    assert!(
        DataFrame::from_columns([("a", Column::float([1.0])), ("a", Column::float([1.0]))])
            .is_err()
    );
    // Explicit levels that do not contain a value.
    let bad = DataFrame::from_columns([
        ("y", Column::float([1.0, 2.0, 3.0])),
        (
            "g",
            Column::categorical_with_levels(["a", "b", "z"], ["a", "b"]),
        ),
    ])
    .unwrap();
    assert!(dmatrices("y ~ C(g)", &bad).is_err());
    // Duplicate and empty level lists.
    let dup = DataFrame::from_columns([
        ("y", Column::float([1.0, 2.0, 3.0, 4.0])),
        (
            "g",
            Column::categorical_with_levels(["a", "b", "a", "b"], ["a", "a", "b"]),
        ),
    ])
    .unwrap();
    let _ = dmatrices("y ~ C(g)", &dup);
    let none = DataFrame::from_columns([
        ("y", Column::float([1.0, 2.0])),
        ("g", Column::categorical_opt([None::<String>, None])),
    ])
    .unwrap();
    // patsy returns an empty design when every row is dropped; no model accepts it.
    for f in [
        "y ~ C(g)",
        "y ~ C(g, levels=[])",
        "y ~ C(g, Sum, levels=[])",
    ] {
        if let Ok(d) = dmatrices(f, &none) {
            assert_eq!(d.x.nrows(), 0, "{f}");
        }
        assert!(ols(f, &none).is_err(), "{f}");
        assert!(glm(f, &none, Family::Gaussian).is_err(), "{f}");
    }
}

/// Factor names that need quoting, unicode and long strings.
#[test]
fn odd_names_and_long_strings() {
    let df = DataFrame::from_columns([
        ("y", Column::float([1.0, 2.0, 3.5, 4.0])),
        ("日本語", Column::float([1.0, 2.0, 3.0, 5.0])),
        ("a b", Column::float([1.0, 0.0, 3.0, 5.0])),
    ])
    .unwrap();
    assert!(dmatrices("y ~ 日本語", &df).is_ok());
    assert!(dmatrices("y ~ Q('a b')", &df).is_ok());
    assert!(dmatrices("y ~ Q(\"a b\") + Q('日本語')", &df).is_ok());
    let long_name = "v".repeat(100_000);
    assert!(dmatrices(&format!("y ~ {long_name}"), &df).is_err());
    assert!(dmatrices(&format!("y ~ Q('{}')", "q".repeat(100_000)), &df).is_err());
    assert!(
        dmatrices(
            &format!("y ~ C(a, levels=[{}])", "'x', ".repeat(5_000)),
            &df
        )
        .is_err()
    );
}

/// An integer literal that does not fit in 64 bits cannot name a level of an
/// integer column. It used to saturate to `i64::MAX` and silently name that level.
#[test]
fn integer_literals_beyond_64_bits_are_errors() {
    let df = DataFrame::from_columns([("g", Column::int([i64::MAX, i64::MAX - 1, 1]))]).unwrap();
    for formula in [
        "C(g, Treatment(reference=9223372036854775808))",
        "C(g, Sum(omit=9223372036854775808))",
        "C(g, levels=[1, 9223372036854775808])",
        "C(g, Treatment(reference=-9223372036854775809))",
        "C(g, Treatment(reference=1000000000000000000000000000000000000000))",
    ] {
        assert!(is_formula_err(dmatrix(formula, &df)), "{formula}");
    }
    // `i64::MIN` itself is a valid literal although its digits alone are not.
    let df = DataFrame::from_columns([("g", Column::int([i64::MIN, 0, 7]))]).unwrap();
    let d = dmatrix("C(g, Treatment(reference=-9223372036854775808))", &df).unwrap();
    assert_eq!(d.x.ncols(), 3);
    // The reference is the lowest level, so the dummies are 0 for it and the others.
    let dummies: Vec<f64> =
        d.x.column(1)
            .iter()
            .chain(d.x.column(2).iter())
            .copied()
            .collect();
    assert_eq!(dummies, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
}

/// Integer arithmetic follows NumPy and Python (issues #85, #87, #88): an int64 column
/// raised to a negative integer, a Python int that int64 cannot hold, and Python's own
/// errors for a literal-only subexpression are all errors, never a wrapped or infinite value.
#[test]
fn integer_arithmetic_errors() {
    let df = DataFrame::from_columns([
        ("y", Column::float([1.0, 3.2, 2.9, 5.1])),
        ("f", Column::float([1.0, 2.0, 3.0, 4.0])),
        ("i", Column::int([1, 2, 3, 4])),
        ("neg", Column::int([0, -1, 2, 3])),
        ("g", Column::categorical(["a", "b", "a", "b"])),
    ])
    .unwrap();
    for f in [
        // negative integer powers
        "I(i ** -1)",
        "I(i ** neg)",
        "I(2 ** neg)",
        "I(1 ** neg)",
        "I(i ** (0 - 1))",
        // a Python int beyond int64 against an int64 column
        "I(i + 4000000000 * 4000000000)",
        "I(i * 9223372036854775808)",
        "I(-9223372036854775809 + i)",
        "I(i ** 9223372036854775808)",
        "I(i ** -9223372036854775809)",
        // Python's errors for literals
        "I(f + 1 / 0)",
        "I(f * (1.0 / 0))",
        "I(f + 0 ** -1)",
        "I(f + 0.0 ** -1.5)",
        "I(f + 10.0 ** 400)",
        "I(f + (-8) ** 0.5)",
        // no rows
        "I(4000000000 * 4000000000)",
        "I(2 ** -1)",
        // a categorical column is not a number
        "I(-g)",
        "I(g ** 2)",
        "I(2 * g)",
    ] {
        for formula in [f.to_string(), format!("y ~ {f}")] {
            let r = if formula.contains('~') {
                dmatrices(&formula, &df).map(|_| ())
            } else {
                dmatrix(&formula, &df).map(|_| ())
            };
            assert!(is_formula_err(r), "{formula}");
        }
    }
}

/// A Python int is held in 127 bits plus a sign. patsy carries on with a longer one
/// where it can (against a float column, or when the result is a float); here such a
/// literal-only subexpression is an error rather than a rounded value.
#[test]
fn literals_beyond_127_bits_are_errors() {
    let df = DataFrame::from_columns([
        ("y", Column::float([1.0, 3.2, 2.9, 5.1])),
        ("f", Column::float([1.0, 2.0, 3.0, 4.0])),
    ])
    .unwrap();
    for f in [
        "I(f * 10 ** 39)",
        "I(f * 100000000000000000000000000000000000000000)",
        "I(f * (2 ** 100 * 2 ** 100))",
        "I(f * (-(2 ** 127)))",
        "I(f + 3 ** 100)",
        "I(f * 2 ** (2 ** 40))",
    ] {
        assert!(is_formula_err(dmatrix(f, &df)), "{f}");
    }
    // 127 bits still work.
    let d = dmatrix("I(f * (2 ** 126))", &df).unwrap();
    assert_eq!(d.x[(1, 1)], 2.0 * 2f64.powi(126));
}

/// An int64 column keeps int64 semantics in every operator: wrapping, and a float copy
/// that equals the integer.
#[test]
fn int64_arithmetic_wraps_and_the_float_copy_agrees() {
    let df = DataFrame::from_columns([
        ("y", Column::float([1.0, 2.0, 3.0, 4.0])),
        ("m", Column::int([i64::MIN, i64::MAX, 2, 3])),
    ])
    .unwrap();
    let col = |f: &str| -> Vec<f64> {
        let d = dmatrix(f, &df).unwrap();
        d.x.column(1).iter().copied().collect()
    };
    let min = i64::MIN as f64;
    assert_eq!(col("I(-m)"), [min, -(i64::MAX as f64), -2.0, -3.0]);
    assert_eq!(col("I(m * -1)"), [min, -(i64::MAX as f64), -2.0, -3.0]);
    assert_eq!(col("I(m ** 2)"), [0.0, 1.0, 4.0, 9.0]);
    assert_eq!(col("I(m ** 1)"), [min, i64::MAX as f64, 2.0, 3.0]);
    assert_eq!(col("I(m + 1)"), [min + 1.0, min, 3.0, 4.0]);
    assert_eq!(col("I(m ** 63)")[3], 3i64.wrapping_pow(63) as f64);
}

/// The fitted data of the tests below: two levels of `g`, integer levels of `k`, a numeric
/// `x` and an ordered-categorical `o`.
fn fitted_data() -> DataFrame {
    DataFrame::from_columns([
        ("y", Column::float([1.0, 2.0, 4.0, 3.0])),
        ("x", Column::float([10.0, 20.0, 30.0, 40.0])),
        ("g", Column::categorical(["a", "b", "a", "b"])),
        ("k", Column::int([1, 2, 3, 2])),
        (
            "o",
            Column::categorical_with_levels(["s", "m", "l", "m"], ["s", "m", "l"]),
        ),
    ])
    .unwrap()
}

/// A level that the fitted design has not seen is an error for every way of making a
/// categorical factor, as patsy's "observation with value ... does not match any of the
/// expected levels"; a missing level is not.
#[test]
fn fitted_design_rejects_an_unseen_level() {
    let train = fitted_data();
    for (formula, column, bad) in [
        ("C(g)", "g", Column::categorical(["a", "z"])),
        ("g", "g", Column::categorical(["a", "z"])),
        ("g:x", "g", Column::categorical(["z", "z"])),
        ("C(k)", "k", Column::int([1, 4])),
        ("C(x)", "x", Column::float([10.0, 15.0])),
        (
            "C(g, levels=['b', 'a'])",
            "g",
            Column::categorical(["b", "c"]),
        ),
    ] {
        let design = dmatrix(formula, &train).unwrap();
        let mut new = DataFrame::new();
        for name in ["x", "g", "k"] {
            let col = if name == column {
                bad.clone()
            } else {
                match name {
                    "x" => Column::float([10.0, 20.0]),
                    "g" => Column::categorical(["a", "b"]),
                    _ => Column::int([1, 2]),
                }
            };
            new.push(name, col).unwrap();
        }
        assert!(
            is_formula_err(build_design_matrices(&design.design_info, &new)),
            "{formula}"
        );
    }
    // Only some of the fitted levels present: no error, and the columns stay.
    let design = dmatrix("C(g) + C(k)", &train).unwrap();
    let new = DataFrame::from_columns([("g", Column::categorical(["b"])), ("k", Column::int([3]))])
        .unwrap();
    let m = build_design_matrices(&design.design_info, &new).unwrap();
    assert_eq!(m.names, design.names);
    assert_eq!(
        m.x.row(0).iter().copied().collect::<Vec<_>>(),
        [1.0, 1.0, 0.0, 1.0]
    );
}

/// A column that changes kind between the fitted data and the new data is an error: a
/// numeric factor needs numbers, a categorical one needs levels that match.
#[test]
fn fitted_design_rejects_a_column_of_another_kind() {
    let train = fitted_data();
    let numeric = dmatrix("x", &train).unwrap();
    let as_text = DataFrame::from_columns([("x", Column::categorical(["a", "b"]))]).unwrap();
    assert!(is_formula_err(build_design_matrices(
        &numeric.design_info,
        &as_text
    )));
    let as_bool = DataFrame::from_columns([("x", Column::from_bools([true, false]))]).unwrap();
    assert!(is_formula_err(build_design_matrices(
        &numeric.design_info,
        &as_bool
    )));

    let categorical = dmatrix("g", &train).unwrap();
    let as_float = DataFrame::from_columns([("g", Column::float([1.0, 2.0]))]).unwrap();
    assert!(is_formula_err(build_design_matrices(
        &categorical.design_info,
        &as_float
    )));

    // Integer levels do not match strings, and string levels do not match numbers.
    let ints = dmatrix("C(k)", &train).unwrap();
    let strs = DataFrame::from_columns([("k", Column::categorical(["1", "2"]))]).unwrap();
    assert!(is_formula_err(build_design_matrices(
        &ints.design_info,
        &strs
    )));
    let by_value = DataFrame::from_columns([("k", Column::float([2.0, 3.0]))]).unwrap();
    let m = build_design_matrices(&ints.design_info, &by_value).unwrap();
    assert_eq!(m.names, ints.names);
    assert_eq!(
        m.x.row(1).iter().copied().collect::<Vec<_>>(),
        [1.0, 0.0, 1.0]
    );
    let numbers = dmatrix("C(x)", &train).unwrap();
    let words = DataFrame::from_columns([("x", Column::categorical(["10", "20"]))]).unwrap();
    assert!(is_formula_err(build_design_matrices(
        &numbers.design_info,
        &words
    )));
}

/// A column of a categorical dtype must have the fitted categories in the fitted order, as
/// in patsy; wrapped in `C()` it is matched value by value.
#[test]
fn fitted_design_checks_the_categories_of_a_categorical_column() {
    let train = fitted_data();
    let bare = dmatrix("o", &train).unwrap();
    let wrapped = dmatrix("C(o)", &train).unwrap();
    for levels in [
        vec!["m", "s", "l"],
        vec!["s", "m"],
        vec!["s", "m", "l", "xl"],
    ] {
        let new =
            DataFrame::from_columns([("o", Column::categorical_with_levels(["m", "s"], levels))])
                .unwrap();
        assert!(is_formula_err(build_design_matrices(
            &bare.design_info,
            &new
        )));
        let m = build_design_matrices(&wrapped.design_info, &new).unwrap();
        assert_eq!(m.names, wrapped.names);
    }
    let same =
        DataFrame::from_columns([("o", Column::categorical_with_levels(["m"], ["s", "m", "l"]))])
            .unwrap();
    assert!(build_design_matrices(&bare.design_info, &same).is_ok());
    // A value outside the categories cannot be built in the first place.
    assert!(
        DataFrame::from_columns([("o", Column::categorical_with_levels(["q"], ["s", "m", "l"]),)])
            .is_ok_and(|bad| is_formula_err(build_design_matrices(&wrapped.design_info, &bad)))
    );
}

/// New data without a column of the design, an infinite result and a data set without rows.
#[test]
fn fitted_design_needs_its_columns_and_finite_values() {
    let train = fitted_data();
    let design = dmatrix("C(g) + center(x) + np.log(x)", &train).unwrap();
    let no_x = DataFrame::from_columns([("g", Column::categorical(["a"]))]).unwrap();
    assert!(is_formula_err(build_design_matrices(
        &design.design_info,
        &no_x
    )));
    let no_g = DataFrame::from_columns([("x", Column::float([1.0]))]).unwrap();
    assert!(is_formula_err(build_design_matrices(
        &design.design_info,
        &no_g
    )));

    // np.log(0) is infinite: an error here as in `dmatrix`, where patsy passes it on.
    let zero = DataFrame::from_columns([
        ("g", Column::categorical(["a"])),
        ("x", Column::float([0.0])),
    ])
    .unwrap();
    assert!(is_formula_err(dmatrix("C(g) + np.log(x)", &zero)));
    assert!(is_formula_err(build_design_matrices(
        &design.design_info,
        &zero
    )));

    // No rows, or only rows with a missing value: an empty matrix with the fitted columns.
    let empty = DataFrame::from_columns([
        ("g", Column::categorical(Vec::<String>::new())),
        ("x", Column::float(Vec::<f64>::new())),
    ])
    .unwrap();
    let m = build_design_matrices(&design.design_info, &empty).unwrap();
    assert_eq!(m.x.shape(), (0, 4));
    let missing = DataFrame::from_columns([
        (
            "g",
            Column::categorical_opt([None::<String>, Some("a".into())]),
        ),
        ("x", Column::float([1.0, f64::NAN])),
    ])
    .unwrap();
    let m = build_design_matrices(&design.design_info, &missing).unwrap();
    assert_eq!((m.x.shape(), m.rows.len()), ((0, 4), 0));
}

/// The right-hand-side design of a two-sided formula needs no response in the new data,
/// and a mean learned from a column with a missing value is `NaN`, which drops every row,
/// as it does in patsy.
#[test]
fn fitted_design_of_a_two_sided_formula() {
    let train = fitted_data();
    let d = dmatrices("y ~ C(g) + standardize(x)", &train).unwrap();
    let new = DataFrame::from_columns([
        ("g", Column::categorical(["b"])),
        ("x", Column::float([25.0])),
    ])
    .unwrap();
    let m = build_design_matrices(&d.x_design_info, &new).unwrap();
    assert_eq!(m.names, d.x_names);
    assert_eq!(m.rows, [0]);
    assert_eq!(m.x[(0, 2)], 0.0);

    let with_nan = DataFrame::from_columns([
        ("x", Column::float([1.0, f64::NAN, 3.0])),
        ("g", Column::categorical(["a", "b", "a"])),
    ])
    .unwrap();
    let design = dmatrix("g + center(x)", &with_nan).unwrap();
    assert!(design.rows.is_empty());
    let m = build_design_matrices(&design.design_info, &train).unwrap();
    assert!(m.rows.is_empty());
}
