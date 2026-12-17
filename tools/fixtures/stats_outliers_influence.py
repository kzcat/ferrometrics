"""variance_inflation_factor reference values."""
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def vif_case(name, X):
    X = np.asarray(X, float)
    return name, {
        "x": X.tolist(),
        "vif": [float(variance_inflation_factor(X, i)) for i in range(X.shape[1])],
    }


def cases():
    d = sm.datasets.longley.load_pandas()
    yield vif_case("stats_vif_longley", sm.add_constant(d.exog))
    rng = np.random.default_rng(5)
    z = rng.normal(size=(150, 3))
    z[:, 2] = 0.8 * z[:, 0] + 0.2 * z[:, 2]
    yield vif_case("stats_vif_synthetic_noconst", z)
