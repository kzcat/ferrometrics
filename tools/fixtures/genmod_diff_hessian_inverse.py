"""GLM fixture for a bug found by the differential harness (tools/differential).

Inverse Gaussian with the identity link, freq_weights and `cov_type="HC2"` (for GLM the White
sandwich `H^-1 S H^-1`, as HC0), four parameters. The observed Hessian has condition 2.9e6. For
matrices of 2 to 4 rows nalgebra's `try_inverse` uses the explicit cofactor formulas, which gave
`H^-1 H - I` of 2.4e-4 here, and every `bse` came out 3.4e-6 too large (relative). statsmodels
inverts with `numpy.linalg.inv` (LU), and so does ferrometrics now. Draw (seed=407, model="glm",
index=383) of the harness; tools/differential/findings/README.md (q).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "differential"))
import gen as diffgen  # noqa: E402

from fixtures.genmod_glm_ext import case  # noqa: E402


def cases():
    c = diffgen.make_case(diffgen.load_models()["glm"], 407, "glm", 383)["input"]
    assert c["family"]["name"] == "inversegaussian" and c["cov_type"] == "HC2"
    fam = {"name": "inversegaussian", "link": {"name": c["link"]["name"]}}
    yield case("glm_diff_inversegaussian_identity_hc2", np.asarray(c["y"], float), np.asarray(c["x"], float),
               fam, freq_weights=np.asarray(c["freq_weights"], float), cov_type="HC2")
