"""The Python environment that produces the reference values.

Results of statsmodels depend on numpy and scipy (and their BLAS/LAPACK), so
every generator pins all of them in its inline script metadata and checks
here that it really runs with those versions. A version change is a
deliberate step: bump the pins in tools/gen_fixtures.py and
tools/differential/gen.py together, regenerate, and review the fixture diff.
"""
import platform

import numpy
import pandas
import patsy
import scipy
import statsmodels

PINNED = {
    "python": "3.11",
    "statsmodels": "0.14.6",
    "numpy": "2.4.6",
    "scipy": "1.17.1",
    "pandas": "3.1.2",
    "patsy": "1.0.3",
}


def environment():
    """Versions actually in use, as recorded in every fixture."""
    return {
        "python": platform.python_version(),
        "statsmodels": statsmodels.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "patsy": patsy.__version__,
    }


def check():
    """Fail unless the running environment matches PINNED."""
    env = environment()
    bad = {
        k: (env[k], want)
        for k, want in PINNED.items()
        if not (env[k] == want or (k == "python" and env[k].startswith(want + ".")))
    }
    if bad:
        details = ", ".join(f"{k} {got} (pinned {want})" for k, (got, want) in bad.items())
        raise SystemExit(f"unpinned environment: {details}. Run the script with `uv run`.")
    return env
