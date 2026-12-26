"""seasonal_decompose reference values. See tools/gen_fixtures.py."""
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose

from fixtures.tsa_acf import clean


def synthetic(n, period, seed, level=20.0, slope=0.05, amp=3.0, noise=0.5):
    """Trend plus a fixed seasonal pattern plus noise, strictly positive."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    pattern = rng.normal(size=period)
    pattern -= pattern.mean()
    return level + slope * t + amp * pattern[t % period] + noise * rng.normal(size=n)


def case(name, x, period, model="additive", filt=None, two_sided=True, extrapolate_trend=0):
    x = np.asarray(x, float)
    kwargs = {"model": model, "period": period, "two_sided": two_sided,
              "extrapolate_trend": extrapolate_trend}
    if filt is not None:
        filt = np.asarray(filt, float)
        kwargs["filt"] = filt
    res = seasonal_decompose(x, **kwargs)
    return {
        "name": name, "period": period, "model": model,
        "filt": filt, "two_sided": two_sided, "extrapolate_trend": extrapolate_trend,
        "x": x, "trend": res.trend, "seasonal": res.seasonal,
        "resid": res.resid, "nobs": int(res.nobs[0]),
        # The weights are ones and observed is x; the test checks both without storing them.
        "weights_all_ones": bool(np.all(np.asarray(res.weights) == 1.0)),
        "observed_is_x": bool(np.array_equal(res.observed, x)),
    }


def cases():
    macro = sm.datasets.macrodata.load_pandas().data
    realgdp = np.asarray(macro["realgdp"], float)
    series = {
        "q4": (synthetic(40, 4, 1), 4),
        "w7": (synthetic(70, 7, 2), 7),
        "m12": (synthetic(96, 12, 3), 12),
        "m12_odd_n": (synthetic(103, 12, 4), 12),
        "realgdp": (realgdp, 4),
    }
    out = []
    # Every model, side and extrapolation with the default filter. 1000 asks for more points
    # than the series has.
    for sname, (x, period) in series.items():
        for model in ["additive", "multiplicative"]:
            for two_sided in [True, False]:
                # The 203 values of realgdp take the most space, so it gets fewer options.
                extras = [0, "freq"] if sname in ("realgdp", "m12_odd_n") else [0, 1, 3, "freq", 1000]
                for extra in extras:
                    out.append(case(sname, x, period, model, None, two_sided, extra))
    # The shortest series (2 complete cycles) and the shortest periods.
    for n, period in [(4, 2), (6, 3), (8, 4), (10, 5), (14, 7), (24, 12)]:
        x = synthetic(n, period, 10 + n)
        for model in ["additive", "multiplicative"]:
            for two_sided in [True, False]:
                for extra in [0, 1, "freq", 1000]:
                    out.append(case(f"short_n{n}_p{period}", x, period, model, None,
                                    two_sided, extra))
    # User filters: odd and even lengths, asymmetric coefficients (the filter is reversed by the
    # convolution), longer than the period, and length 1.
    x, period = series["m12"]
    filts = {
        "odd_sym": np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0,
        "odd_asym": np.array([0.1, 0.2, 0.3, 0.25, 0.15]),
        "even_asym": np.array([0.4, 0.3, 0.2, 0.1]),
        "even_2": np.array([0.5, 0.5]),
        "len1": np.array([1.0]),
        "len13": np.ones(13) / 13.0,
        "len20": np.ones(20) / 20.0,
        "neg": np.array([-0.1, 0.3, 0.6, 0.3, -0.1]),
    }
    for fname, f in filts.items():
        for model in ["additive", "multiplicative"]:
            for two_sided in [True, False]:
                for extra in [0, 2, "freq"]:
                    out.append(case(f"filt_{fname}", x, period, model, f, two_sided, extra))
    # Filters that leave few trend values. 12 valid values is the series length n = 24 minus
    # 12; a filter of 13 on 24 leaves 12; a filter of 23 leaves 2 (a line through one point
    # when extrapolated); 24 leaves 1, and with a period of 3 two values cover only two of the
    # three phases.
    x24 = synthetic(24, 12, 77)
    # Without extrapolation, fewer than 12 valid values leave a phase empty and statsmodels
    # returns NaN for the whole seasonal and residual, which ferrometrics rejects (edge test).
    for flen in [13, 17, 22]:
        for extra in ([0, 3] if flen == 13 else [3]):
            out.append(case(f"filt_len{flen}_n24", x24, 12, "additive", np.ones(flen) / flen,
                            True, extra))
    out.append(case("filt_len23_n24_extrap", x24, 12, "additive", np.ones(23) / 23, True, 2))
    out.append(case("filt_len23_n24_onesided_extrap", x24, 12, "additive", np.ones(23) / 23,
                    False, 2))
    x12 = synthetic(12, 4, 78)
    out.append(case("filt_len9_n12_exact_period", x12, 4, "additive", np.ones(9) / 9, True, 0))
    out.append(case("filt_len10_n12_extrap", x12, 4, "additive", np.ones(10) / 10, True, 2))
    out.append(case("filt_len11_n12_extrap", x12, 4, "additive", np.ones(11) / 11, True, 2))
    out.append(case("filt_len11_n12_onesided_extrap", x12, 4, "additive", np.ones(11) / 11,
                    False, 3))
    # A large offset: the residual is a small difference of large numbers.
    rng = np.random.default_rng(5)
    big = 1e6 + synthetic(48, 12, 6) + rng.normal(size=48)
    for model in ["additive", "multiplicative"]:
        out.append(case("offset", big, 12, model, None, True, "freq"))
    # A series that is exactly seasonal plus a line: the residual is rounding noise, so the
    # parity test compares it with an absolute tolerance.
    t = np.arange(48)
    out.append(case("exact", 5.0 + 0.25 * t + np.tile([1.0, -2.0, 0.5, 0.5], 12), 4,
                    "additive", None, True, 0))
    yield "tsa_seasonal_decompose", clean({"cases": out})
