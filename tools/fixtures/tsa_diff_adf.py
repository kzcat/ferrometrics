"""adfuller fixture for a bug found by the differential harness (tools/differential).

With `autolag="t-stat"` a candidate lag whose regression fits the data exactly has no t statistic
(NaN in statsmodels, never "significant"), and the search moves on to the next smaller lag.
ferrometrics returned an error for the whole call. Series: draw (seed=1, model="adfuller",
index=229), n = 8, regression "n".
"""
import sys
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import adfuller

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "differential"))
import gen as diffgen  # noqa: E402

from fixtures.tsa_acf import clean  # noqa: E402


def cases():
    c = diffgen.make_case(diffgen.load_models()["adfuller"], 1, "adfuller", 229)["input"]
    x = np.asarray(c["x"], float)
    out = []
    for reg in ("n", "c"):
        r = adfuller(x, maxlag=c["maxlag"], regression=reg, autolag="t-stat")
        stat, pval, usedlag, nobs, crit = r[:5]
        out.append({"regression": reg, "maxlag": c["maxlag"], "adfstat": stat, "pvalue": pval,
                    "usedlag": usedlag, "nobs": nobs, "crit": [crit["1%"], crit["5%"], crit["10%"]], "icbest": r[5]})
    yield "tsa_diff_adfuller_tstat_saturated", clean({"x": x, "cases": out})
