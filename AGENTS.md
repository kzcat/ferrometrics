# ferrometrics development conventions

ferrometrics reimplements Python statsmodels in pure Rust. Numbers must match statsmodels.

## Parity testing (required for every feature)

1. Add a fixture module `tools/fixtures/<area>_<topic>.py` that defines `cases()`,
   yielding `(name, dict)` pairs built by running real statsmodels.
   Use deterministic data: statsmodels built-in datasets or `np.random.default_rng(<seed>)`.
2. Generate: `uv run tools/gen_fixtures.py <module>` writes `tests/fixtures/<name>.json`.
   The Python environment is pinned (`tools/pinned_env.py`, script metadata and `.lock`
   files); never generate with other versions. Changing a pin is its own change: update
   both generators and their lock files, regenerate everything, and review the diff.
   Commit the JSON files.
3. Add `tests/parity_<area>_<topic>.rs` comparing Rust output to the fixtures.
   Default tolerance: relative 1e-7. Iterative estimators (IRLS, MLE, ARIMA) may use
   a looser tolerance, but document why next to the constant.
4. Never edit fixture JSON by hand, and never loosen a tolerance just to make a test pass
   without finding the cause.

## Code

- Linear algebra: `nalgebra` (`DMatrix<f64>`, `DVector<f64>`). Distributions: `statrs`.
- Public names follow statsmodels (`params`, `bse`, `pvalues`, `conf_int`, `llf`, ...).
- Return `crate::Result`; add variants to `crate::Error` when needed.
- Every public item has a doc comment (`#![warn(missing_docs)]` is on).
- Add a dependency only when clearly needed; prefer pure-Rust crates.

## Input validation (no panics, no silent non-finite results)

- No public function may panic on any input. Invalid input returns `Err`.
- Validate with the shared helpers in `src/validate.rs` (`check_design`, `check_alpha`,
  `check_finite`, `check_positive`); add a helper there only if several modules need it.
- A result returned as `Ok` must not contain NaN/inf caused by invalid input. NaN is
  allowed only where statsmodels itself returns NaN for valid input (for example the
  F statistic of a constant-only model); document such cases on the field.
- When statsmodels accepts an input but produces a degenerate result (for example
  `-inf` llf), either reject it with a clear message or define the behavior, and
  document the divergence from statsmodels in the doc comment.
- Edge-case tests live in `tests/edge_<area>.rs` and assert `Err` (never `catch_unwind`).

## API conventions

- Public enums and public result structs with public fields are `#[non_exhaustive]`.
- Acronyms in type and variant names use Rust casing: `Hc0`, `Hac`, `Ols`, not `HC0`.
- Every `conf_int(alpha)` returns `Result` and validates `alpha` with `check_alpha`.

## Checks before every commit

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## Layout

| Path | statsmodels counterpart |
|---|---|
| `src/regression/` | `statsmodels.regression` (OLS, WLS, GLS, robust covariance, summary) |
| `src/stats/` | `statsmodels.stats` (diagnostics, tests, ANOVA) |
| `src/genmod/` | `statsmodels.genmod` (GLM) |
| `src/discrete/` | `statsmodels.discrete` (Logit, Probit) |
| `src/tsa/` | `statsmodels.tsa` (ACF, unit-root tests, AR, ARIMA) |
| `src/tools.rs` | `statsmodels.tools` |
