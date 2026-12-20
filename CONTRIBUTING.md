# Contributing to ferrometrics

Thanks for your interest. ferrometrics reimplements Python statsmodels in Rust,
and the one rule that matters most is: **numbers must match statsmodels**.
The full conventions are in [AGENTS.md](AGENTS.md); this page is the short version.

## Reporting a bug

Open an issue with:

- the ferrometrics version and Rust version,
- a minimal Rust snippet that shows the problem,
- the equivalent statsmodels call and its output (statsmodels version too),
  if the issue is a numerical mismatch.

Security issues: see [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Development setup

You need a stable Rust toolchain (MSRV 1.90) and [uv](https://docs.astral.sh/uv/)
to regenerate reference values from statsmodels.

```sh
cargo test                              # unit, parity, edge and doc tests
uv run tools/gen_fixtures.py <module>   # regenerate fixtures for tools/fixtures/<module>.py
```

The generators pin Python and every numeric package (`tools/pinned_env.py`) and refuse
to run with other versions, because statsmodels' results depend on numpy and SciPy.
The crate's tests need `tests/fixtures/`, which is only in the repository, so run
`cargo test` from a clone rather than from the crates.io package.

## Adding or changing a feature

1. Write a fixture module `tools/fixtures/<area>_<topic>.py` that runs real
   statsmodels on deterministic data and yields reference values.
2. Generate the JSON with `uv run tools/gen_fixtures.py <module>` and commit it.
   Never edit fixture JSON by hand.
3. Add `tests/parity_<area>_<topic>.rs` comparing against the fixtures. The default
   tolerance is relative 1e-7. A looser tolerance needs a comment explaining why.
4. Invalid input must return `Err`, never panic, and never return NaN or
   infinite statistics as `Ok` (unless statsmodels does the same for valid
   input, documented on the item). Add cases to `tests/edge_<area>.rs`.
5. Public items need doc comments; public enums and result structs are
   `#[non_exhaustive]`.

## Before opening a pull request

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

## What to work on

[ROADMAP.md](ROADMAP.md) lists what is done and the order of the planned work.
Issues labeled [good first issue](https://github.com/kzcat/ferrometrics/labels/good%20first%20issue)
are small and kept for new contributors. To take another issue, say so in a comment
on it first.

## Automated maintenance

The maintainer runs an AI maintenance agent that works through the roadmap one
item at a time. Its issues and pull requests carry the
[`automated`](https://github.com/kzcat/ferrometrics/labels/automated) label and a
note at the end saying so. They follow the rules on this page like any other
contribution: reference values from statsmodels in the pinned environment, CI, and
a review by models from other vendors before merge. It leaves `good first issue`
issues alone, and it skips any issue that someone else has commented on in the last
30 days. Anything it cannot decide on its own is labeled `needs-human` and waits for
the maintainer.

## License

By contributing, you agree that your contributions are licensed under the
same terms as the project: MIT or Apache-2.0, at the user's option.
