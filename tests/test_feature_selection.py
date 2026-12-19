"""Checks of the three steps of the choice of the spectral indices. Run: python -m pytest tests/ -q."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import feature_selection as fs  # noqa: E402

CLASSES = {10: "forest", 30: "grassland"}


def synthetic(n=4000, seed=0):
    """Fires and pseudo-fires in two classes (forest 20%). NBR separates them everywhere; NBR_COPY is NBR with little noise;
    RISE rises with fire (separation through 1 - AUC); NOISE does not separate; FOREST_ONLY separates in forest only;
    MIX is a linear mix of NBR and RISE (high VIF, low redundancy with either)."""
    rng = np.random.default_rng(seed)
    is_fire = rng.random(n) < 0.5
    lc = np.where(rng.random(n) < 0.2, 10, 30)
    nbr = rng.normal(0, 1, n) + 2.0 * is_fire
    rise = rng.normal(0, 1, n) - 1.5 * is_fire
    d = pd.DataFrame({"NBR": nbr, "NBR_COPY": nbr + rng.normal(0, 0.05, n), "RISE": rise,
                      "NOISE": rng.normal(0, 1, n),
                      "FOREST_ONLY": rng.normal(0, 1, n) + 4.0 * (is_fire & (lc == 10)),
                      "MIX": 0.7 * nbr - 0.7 * rise + rng.normal(0, 0.05, n)})
    d["is_fire"], d["lc"] = is_fire, lc
    values = d.drop(columns=["is_fire", "lc"])
    return d, values


def test_auc_direction_and_relevance():
    d, _ = synthetic()
    rel = fs.relevance(d, ["NBR", "RISE", "NOISE", "FOREST_ONLY"], CLASSES, 100)
    assert rel.at["NBR", "responds_to_fire"] == "falls" and rel.at["RISE", "responds_to_fire"] == "rises"
    assert rel.at["RISE", "separation"] > 0.8 and abs(rel.at["NOISE", "separation"] - 0.5) < 0.05
    assert rel.at["FOREST_ONLY", "best_class"] == "forest"
    overall, by_class = fs.relevant(rel, 0.7)
    assert set(overall) == {"NBR", "RISE"} and by_class == ["FOREST_ONLY"]


def test_select_drops_redundant_and_inflated_indices():
    d, values = synthetic()
    names = ["NBR", "NBR_COPY", "RISE", "NOISE", "FOREST_ONLY", "MIX"]
    out = fs.select(d, values, names, CLASSES, 0.7, 0.9, 10, 100)
    assert out["selected"][0] == "NBR"
    assert "NBR_COPY" not in out["selected"] and "NOISE" not in out["selected"]
    assert "FOREST_ONLY" in out["selected"]
    assert (out["vif"].drop("NBR") <= 10).all()
    assert any("NBR_COPY dropped (step 2)" in s for s in out["log"])


def test_vif_of_independent_columns_is_one():
    rng = np.random.default_rng(1)
    v = fs.vif(pd.DataFrame(rng.normal(size=(20000, 3)), columns=list("abc")))
    assert np.allclose(v, 1, atol=0.02)


def test_neighbour_departure():
    import spectral
    pid = np.array([1, 1, 1, 1, 2, 2])
    date = np.array(["2020-01-01", "2020-01-06", "2020-01-11", "2020-02-20", "2020-01-01", "2020-01-06"], "datetime64[D]")
    v = np.array([0.5, 0.2, 0.5, 0.5, 0.3, 0.3])
    dep = spectral.neighbour_departure(pid[::-1], date[::-1], v[::-1], 12)[::-1]
    assert np.isnan(dep[0]) and np.isclose(dep[1], 0.3)
    assert np.isnan(dep[2])            # next acquisition 40 days later
    assert np.isnan(dep[4:]).all()     # first and last acquisition of pixel 2
