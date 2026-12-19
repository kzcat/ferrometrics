"""Print the licenses of the Rust crates compiled into the demo's wasm module.

Usage: python3 third_party_licenses.py path/to/demo/Cargo.toml

Takes the normal (non-dev, non-build) dependencies of the demo crate for the
wasm32 target from `cargo tree`, which applies the feature resolver (the
`cargo metadata` graph also lists optional crates that are not built), and
prints a table of the crates followed by the license files shipped in each
crate, with identical texts printed once. ferrometrics itself is covered by
NOTICE.txt and the LICENSE files of the site.
"""

import json
import os
import re
import subprocess
import sys

LICENSE_FILE = re.compile(r"^(licen[cs]e|copying|notice|copyright)", re.IGNORECASE)
OWN_CRATES = {"ferrometrics", "ferrometrics-demo"}


def cargo(*args):
    return subprocess.run(["cargo", *args], check=True, capture_output=True, text=True).stdout


def main(manifest):
    tree = cargo(
        "tree", "--locked", "--manifest-path", manifest, "-e", "normal",
        "--target", "wasm32-unknown-unknown", "--prefix", "none", "--format", "{p}",
    )
    built = set()
    for line in tree.splitlines():
        m = re.match(r"^(\S+) v(\S+)", line)
        if m and m.group(1) not in OWN_CRATES:
            built.add((m.group(1), m.group(2)))

    meta = json.loads(cargo("metadata", "--format-version", "1", "--locked",
                            "--manifest-path", manifest))
    crates = sorted(
        (p for p in meta["packages"] if (p["name"], p["version"]) in built),
        key=lambda p: (p["name"], p["version"]),
    )
    missing = built - {(p["name"], p["version"]) for p in crates}
    if missing:
        sys.exit(f"cargo metadata has no entry for {sorted(missing)}")
    texts = {}  # license text -> list of "name version (file)"
    rows = []
    for p in crates:
        crate_dir = os.path.dirname(p["manifest_path"])
        files = sorted(f for f in os.listdir(crate_dir) if LICENSE_FILE.match(f))
        if p.get("license_file"):
            files.append(os.path.relpath(os.path.join(crate_dir, p["license_file"]), crate_dir))
        for f in dict.fromkeys(files):
            with open(os.path.join(crate_dir, f), encoding="utf-8", errors="replace") as fh:
                texts.setdefault(fh.read().strip(), []).append(f"{p['name']} {p['version']} ({f})")
        macro = any("proc-macro" in t["kind"] for t in p["targets"])
        rows.append((p["name"], p["version"], p.get("license") or "see license file",
                     " (code generator, runs at build time)" if macro else "",
                     "" if files else " (no license file in the published crate)"))

    out = sys.stdout
    out.write("Third-party software in the WebAssembly module of the ferrometrics demo\n")
    out.write("=" * 72 + "\n\n")
    out.write("The module is built from ferrometrics (see NOTICE.txt, LICENSE-MIT.txt\n"
              "and LICENSE-APACHE.txt) and the Rust crates listed here.\n\n")
    for name, version, lic, macro, missing in rows:
        out.write(f"{name} {version}: {lic}{macro}{missing}\n")
    out.write("\n\nLicense texts, as shipped in the crates\n" + "=" * 72 + "\n")
    for text, users in texts.items():
        out.write("\n" + "-" * 72 + "\n")
        out.write("Used by: " + ", ".join(users) + "\n")
        out.write("-" * 72 + "\n\n" + text + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
