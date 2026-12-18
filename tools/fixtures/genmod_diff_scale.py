"""GLM fixture for a bug found by the differential harness (tools/differential).

Poisson with the identity link, freq_weights, an offset and `scale="dev"`: an intermediate IRLS
iterate leaves the mean's domain, so its estimated scale is negative. statsmodels carries on and
converges; ferrometrics rejected the intermediate scale with an error. Only the scale of the
final iterate is checked now. Draw (seed=1, model="glm", index=922) of the harness.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "differential"))
import gen as diffgen  # noqa: E402

from fixtures.genmod_glm_ext import case  # noqa: E402


def cases():
    c = diffgen.make_case(diffgen.load_models()["glm"], 1, "glm", 922)["input"]
    fam = {"name": "poisson", "link": {"name": c["link"]["name"]}}
    yield case("glm_diff_poisson_identity_dev_scale", np.asarray(c["y"], float), np.asarray(c["x"], float),
               fam, offset=np.asarray(c["offset"], float), freq_weights=np.asarray(c["freq_weights"], float),
               cov_type="HC1", scale="dev")
