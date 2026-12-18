//! Randomized differential tests against statsmodels.
//!
//! Inactive unless `FERROMETRICS_DIFF_DIR` points at a directory of `<model>.jsonl`
//! files written by `tools/differential/gen.py`, so plain `cargo test` and CI are
//! unaffected:
//!
//! ```sh
//! uv run tools/differential/gen.py --seed 1 --cases 500 --out /tmp/diff
//! FERROMETRICS_DIFF_DIR=/tmp/diff cargo test --release --test differential -- --nocapture
//! ```
//!
//! The full report (every mismatch, with a reproducer) goes to
//! `$FERROMETRICS_DIFF_REPORT` (default `<dir>/report.txt`); the console shows the
//! first `FERROMETRICS_DIFF_MAX_PRINT` (15) per model and a summary table.
//! See `tools/differential/README.md`.

#[allow(dead_code)]
mod differential {
    pub mod common;
    pub mod discrete;
    pub mod formula;
    pub mod genmod;
    pub mod regression;
    pub mod stats;
    pub mod tsa;
}

use differential::common::{Handler, run_dir};

/// Every handler: `(file stem of <model>.jsonl, function)`. Each area module keeps its own list.
fn handlers() -> Vec<(&'static str, Handler)> {
    [
        differential::regression::HANDLERS,
        differential::genmod::HANDLERS,
        differential::discrete::HANDLERS,
        differential::stats::HANDLERS,
        differential::tsa::HANDLERS,
        differential::formula::HANDLERS,
    ]
    .concat()
}

#[test]
fn differential() {
    let Some(dir) = std::env::var_os("FERROMETRICS_DIFF_DIR") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let (summary, report, failures) = run_dir(&dir, &handlers());
    let report_path = std::env::var_os("FERROMETRICS_DIFF_REPORT")
        .map_or_else(|| dir.join("report.txt"), std::path::PathBuf::from);
    std::fs::write(&report_path, &report).expect("write report");
    println!("{summary}");
    println!("full report: {}", report_path.display());
    assert_eq!(failures, 0, "{failures} differential failure(s), see above");
}
