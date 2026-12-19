#!/usr/bin/env bash
# Build the browser demo into a static site directory (default: demo/dist).
#
# Needs the wasm32-unknown-unknown Rust target, wasm-bindgen-cli at the version
# pinned in Cargo.toml, and python3 (for the third-party license file).
#
#   demo/build.sh [output-dir]
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
out="${1:-$here/dist}"
target_dir="${CARGO_TARGET_DIR:-$here/target}"

want="$(sed -n 's/^wasm-bindgen = "=\(.*\)"$/\1/p' "$here/Cargo.toml")"
have="$(wasm-bindgen --version 2>/dev/null | awk '{print $2}' || true)"
if [ "$have" != "$want" ]; then
    echo "wasm-bindgen-cli $want is required (found: ${have:-none})." >&2
    echo "Install it with: cargo install wasm-bindgen-cli --version $want --locked" >&2
    exit 1
fi

cargo build --manifest-path "$here/Cargo.toml" --release --locked --target wasm32-unknown-unknown

rm -rf "$out"
mkdir -p "$out/pkg" "$out/data"
wasm-bindgen --target web --no-typescript --out-dir "$out/pkg" \
    "$target_dir/wasm32-unknown-unknown/release/ferrometrics_demo.wasm"
cp -R "$here/www/." "$out/"
cp "$root/examples/data/longley.csv" "$root/examples/data/macrodata.csv" "$out/data/"
# The wasm module contains ferrometrics and its dependencies: ship their notices.
# (.txt, so that the browser shows them instead of downloading them.)
cp "$root/NOTICE" "$out/NOTICE.txt"
cp "$root/LICENSE-MIT" "$out/LICENSE-MIT.txt"
cp "$root/LICENSE-APACHE" "$out/LICENSE-APACHE.txt"
python3 "$here/third_party_licenses.py" "$here/Cargo.toml" > "$out/THIRD-PARTY-LICENSES.txt"

echo "Built the demo in $out"
