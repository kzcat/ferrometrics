"""anova_lm(m1, m2, ...) nested-model F tests."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm


def nan_to_none(v):
    v = float(v)
    return None if np.isnan(v) else v


def comparison_case(name, fits, scale=None):
    kwargs = {} if scale is None else {"scale": scale}
    table = anova_lm(*fits, **kwargs)
    return name, {
        "models": [
            {
                "y": np.asarray(f.model.endog, float).tolist(),
                "x": np.asarray(f.model.exog, float).tolist(),
                "weights": (
                    np.asarray(f.model.weights, float).tolist()
                    if hasattr(f.model, "weights") and f.model.__class__.__name__ == "WLS"
                    else None
                ),
            }
            for f in fits
        ],
        "scale": scale,
        "table": {
            col: [nan_to_none(v) for v in table[col]]
            for col in ["df_resid", "ssr", "df_diff", "ss_diff", "F", "Pr(>F)"]
        },
    }


def cases():
    rng = np.random.default_rng(31)
    n = 100
    df = pd.DataFrame(
        {
            "A": rng.choice(["a1", "a2", "a3"], size=n),
            "B": rng.choice(["b1", "b2"], size=n),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
        }
    )
    df["y"] = 1 + 0.5 * df["x"] + 0.3 * df["z"] + df["A"].map({"a1": 0, "a2": 1, "a3": 0.4}) + rng.normal(size=n)
    forms = ["y ~ x", "y ~ x + z", "y ~ x + z + C(A)", "y ~ x + z + C(A) * C(B)"]
    fits = [smf.ols(f, df).fit() for f in forms]
    yield comparison_case("stats_anova_models_four", fits)
    yield comparison_case("stats_anova_models_two", fits[:2])
    yield comparison_case("stats_anova_models_scale", fits[1:3], scale=1.3)
    # WLS fits are accepted too (anova_lm only reads ssr, df_resid, scale)
    w = rng.uniform(0.5, 2.0, size=n)
    wfits = [smf.wls(f, df, weights=w).fit() for f in forms[:3]]
    yield comparison_case("stats_anova_models_wls", wfits)
