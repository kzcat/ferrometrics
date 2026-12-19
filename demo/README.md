# Browser demo

The page at <https://kzcat.github.io/ferrometrics/> fits models with
ferrometrics compiled to WebAssembly and, on request, with statsmodels running
in [Pyodide](https://pyodide.org/), then compares the two results value by
value. The GitHub Actions workflow `.github/workflows/pages.yml` builds and
deploys it on every push to `main` that touches the library or the demo.

This directory is a separate crate (`ferrometrics-demo`, its own workspace,
`publish = false`) and is not part of the published `ferrometrics` package.

| Path | Contents |
|---|---|
| `src/lib.rs` | wasm entry points: `fit(spec_json, csv)`, `describe(csv)`, `ferrometrics_version()` |
| `src/csv.rs` | small CSV reader whose column types follow `pandas.read_csv` |
| `www/` | the static page: `index.html`, `app.js`, `presets.js`, `style.css` |
| `www/compare.py` | the statsmodels side; takes the same JSON spec and returns the same layout |
| `www/data/` | example data that is not in `examples/data/` (sources below) |
| `build.sh` | builds the site into `demo/dist` |
| `third_party_licenses.py` | lists the licenses of the crates compiled into the wasm module |

## Build and run locally

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked   # must match Cargo.toml
demo/build.sh                                               # writes demo/dist
python3 -m http.server 8000 --bind 127.0.0.1 --directory demo/dist
```

Then open <http://127.0.0.1:8000/>. The statsmodels comparison downloads
Pyodide 314.0.8 (about 42 MB) from cdn.jsdelivr.net.

## Checks

```sh
cd demo
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --target wasm32-unknown-unknown -- -D warnings
cargo test
```

`www/compare.py` imports with plain CPython as well, so the spec handling can be
checked against the pinned reference environment of `tools/` (Python 3.11,
statsmodels 0.14.6, SciPy 1.17.1, ...). Pyodide 314.0.8 has statsmodels 0.14.6
and NumPy 2.4.6 too, but SciPy 1.18.0, pandas 3.0.2 and patsy 1.0.2.

When you upgrade Pyodide, update `PYODIDE_URL` and the Subresource Integrity
hash `PYODIDE_SRI` in `www/app.js` (the hash of `pyodide.js`:
`openssl dgst -sha384 -binary pyodide.js | openssl base64 -A`), and the
versions named in `www/index.html`.

## Example data

| File | Source |
|---|---|
| `examples/data/longley.csv` | J. W. Longley (1967), JASA 62, 819-841. Public domain. |
| `examples/data/macrodata.csv` | Federal Reserve Bank of St. Louis and US Bureau of Labor Statistics, via statsmodels' `macrodata`. Public domain. |
| `www/data/dobson.csv` | A. J. Dobson (1990), *An Introduction to Generalized Linear Models*, p. 93 (the first example of `glm()` in R). |
| `www/data/clotting.csv` | P. McCullagh and J. A. Nelder (1989), *Generalized Linear Models*, 2nd ed., pp. 300-302 (an example of `glm()` in R). |
| `www/data/challenger.csv` | D. Draper (1993), Challenger USA Space Shuttle O-Ring [Dataset], UCI Machine Learning Repository, <https://doi.org/10.24432/C5PW2T>, CC BY 4.0. Converted from `o-ring-erosion-or-blowby.data` to CSV (`flight` is the temporal order, `distress` the number of the six O-rings with erosion or blowby), with the column `any_distress` added. |
