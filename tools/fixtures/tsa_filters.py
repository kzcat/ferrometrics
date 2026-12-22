"""Hodrick-Prescott filter reference values. See tools/gen_fixtures.py."""
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.filters.hp_filter import hpfilter

from fixtures.tsa_acf import clean, series

# Quarterly, monthly (Ravn-Uhlig: 1600 * 3^4) and annual (1600 / 4^4) values.
QUARTERLY, MONTHLY, ANNUAL = 1600.0, 129600.0, 6.25
# A very small and a very large lamb. The matrix I + lamb K'K has a condition number of
# about 1 + 16 lamb, so statsmodels' own sparse solve is accurate to roughly 1.6e-16 * lamb
# (tools/differential/hpfilter_precision.py measures it against a 60-digit solution); the
# parity test allows for that. 1e10 is the largest value where statsmodels still has
# 6 or more correct digits.
SMALL, LARGE, VERY_LARGE = 1e-6, 1e8, 1e10


def case(name, x, lamb):
    cycle, trend = hpfilter(np.asarray(x, float), lamb)
    return {"name": name, "x": np.asarray(x, float), "lamb": lamb, "cycle": cycle, "trend": trend}


def cases():
    macro = sm.datasets.macrodata.load_pandas().data
    realgdp = np.asarray(macro["realgdp"], float)
    out = []
    # The series of the statsmodels documentation example, with every lamb.
    for lamb in [QUARTERLY, MONTHLY, ANNUAL, 0.0, SMALL, 1.0, 1e6, LARGE, VERY_LARGE]:
        out.append(case("realgdp", realgdp, lamb))
    # The other series of the tsa fixtures, with the three conventional values.
    for sname, x in series().items():
        for lamb in [QUARTERLY, MONTHLY, ANNUAL]:
            out.append(case(sname, x, lamb))
    # Short series: K has one row for n = 3 and two rows for n = 4. (statsmodels also accepts n = 2,
    # where K has no row and the trend is x; hpfilter rejects it, as the issue asks.)
    for name, x in [("n3", [1.0, 3.0, 2.0]), ("n4", [1.0, 3.0, 2.0, 5.0]),
                    ("n5", [2.0, -1.0, 4.0, 0.5, 3.0])]:
        for lamb in [QUARTERLY, 1.0, 0.0, VERY_LARGE]:
            out.append(case(name, x, lamb))
    # A constant series and a straight line are their own trend; a large offset stresses the cycle.
    out.append(case("constant", np.full(30, 7.0), QUARTERLY))
    out.append(case("line", 2.0 + 0.5 * np.arange(30), QUARTERLY))
    rng = np.random.default_rng(11)
    out.append(case("offset", 1e6 + rng.normal(size=60), QUARTERLY))
    yield "tsa_filters_hpfilter", clean({"cases": out})
