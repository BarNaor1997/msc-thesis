import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
import ris  # noqa: E402


def test_percentile_rank_ties_bounds_and_groups():
    r = ris.percentile_rank([3.0, 1.0, 2.0, 2.0])
    assert np.allclose(r, [1.0, 0.0, 0.5, 0.5])
    g = np.array([1, 1, 1, 2, 2])
    v = np.array([5.0, 1.0, 3.0, 100.0, -100.0])
    r = ris.percentile_rank(v, g)
    assert np.allclose(r, [1.0, 0.0, 0.5, 1.0, 0.0])
    assert np.allclose(r[g == 1], ris.percentile_rank(v[g == 1]))      # within a class, other classes do not matter
    assert ris.percentile_rank([7.0])[0] == 0.5


def test_profiles_of_config_are_valid():
    ris.check_weights(C.RIS_PROFILES)
    with pytest.raises(ValueError):
        ris.check_weights({"bad": (0.5, 0.5, 0.5, 0.0)})


def test_direction_of_recovery_and_scope():
    f = pd.DataFrame({"severity_pred": [1, 2, 3.0], "persistence_pred": [1, 2, 3.0], "recovery_pred": [3, 2, 1.0],
                      "n_fires": [1, 2, 3], "lc": [10, 10, 20]})
    r_all = ris.ranks(f, "pred", "all")
    assert np.allclose(r_all[:, 2], [0.0, 0.5, 1.0])                   # lower recovery = more need
    r_cls = ris.ranks(f, "pred", "class")
    assert np.allclose(r_cls[:, 0], [0.0, 1.0, 0.5])
    assert ((r_cls >= 0) & (r_cls <= 1)).all()


def test_identical_scores_agree_exactly_and_top_set_ties():
    rng = np.random.default_rng(0)
    s, ids = rng.random(200), np.arange(200)
    a = ris.agreement(s, s.copy(), ids, 0.1)
    assert a["spearman"] == pytest.approx(1.0) and a["top_jaccard"] == 1.0
    assert ris.top_set([1.0, 1.0, 0.0], [5, 3, 1], 0.34) == {3, 5}
    assert ris.top_set([1.0, 1.0, 0.0], [5, 3, 1], 0.2) == {3}
    assert ris.jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)


def _pred(seed_shift):
    # two burned pixels (positions 0, 1); pixel 0 has two fires, pixel 1 one; the last-fire samples are 1 and 2
    return {"pixel_id": np.array([100, 101]), "reg_pixel": np.array([0, 0, 1]), "reg_end_day": np.array([20, 60, 30]),
            "reg_last_fire": np.array([False, True, True]), "sev_pixel": np.array([0, 0, 1]),
            "sev_step": np.array([4, 12, 6]), "sev_pred": np.array([0.1, 0.2, 0.3]) + seed_shift,
            "sev_true": np.array([1.0, 2.0, 3.0]),
            "persistence_pred": np.array([0.0, 1.0, 2.0]) + seed_shift, "persistence_true": np.array([0, 5.0, 6.0]),
            "persistence_mask": np.array([False, True, True]), "persistence_censored": np.array([False, True, False]),
            "recovery_pred": np.array([[0, 0], [1, 1], [2, 2.0]]) + seed_shift,
            "recovery_true": np.array([[0, 0], [7, 8], [9, 10.0]]),
            "recovery_mask": np.array([[False, False], [True, False], [True, True]])}


def test_population_matches_last_fire_and_averages_seeds():
    lc = pd.Series({100: 20, 101: 30})
    nf = pd.Series({100: 2, 101: 1})
    f, dropped = ris.population([_pred(0.0), _pred(0.2)], lc, nf, 0, 5)
    assert list(f.pixel_id) == [100, 101]
    assert np.allclose(f.severity_true, [2.0, 3.0])                     # severity of the last fire (step 60 // 5)
    assert np.allclose(f.severity_pred, [0.3, 0.4])                     # mean over the two seeds
    assert list(f.n_fires) == [2, 1] and bool(f.persistence_censored[0])
    f24, dropped24 = ris.population([_pred(0.0)], lc, nf, 1, 5)
    assert list(f24.pixel_id) == [101] and dropped24["no recovery target at the horizon"] == 1
    f_ex, d_ex = ris.population([_pred(0.0)], lc, nf, 0, 5, excluded_classes=[30])
    assert list(f_ex.pixel_id) == [100] and d_ex["class not prioritized"] == 1
    bad = _pred(0.0)
    bad["reg_pixel"] = np.array([0, 1, 1])
    with pytest.raises(ValueError):
        ris.population([_pred(0.0), bad], lc, nf, 0, 5)


def test_composition_and_bins():
    f = pd.DataFrame({"pixel_id": [1, 2, 3, 4], "lc": [10, 10, 20, 30]})
    c = ris.composition(f, {1, 3}, "lc").set_index("value")
    assert c.loc[10, "share_top"] == 0.5 and c.loc[30, "share_top"] == 0.0 and c.loc[10, "share_population"] == 0.5
    assert list(ris.fire_count_bin([1, 2, 4, 7], (1, 2, 3, 4))) == ["1", "2", "4+", "4+"]


def test_last_fire_table_units_and_pixel_scores():
    pa, pb = _pred(0.0), _pred(0.2)
    for p in (pa, pb):
        p.update({"stats_severity": np.array([1.0, 2.0]), "stats_persistence_log_days": np.array([4.0, 1.0]),
                  "stats_recovery_12m": np.array([0.0, 0.5]), "stats_recovery_24m": np.array([0.1, 0.5])})
    t = ris.last_fire_table([pa, pb], 5, (12, 24))
    assert list(t.pixel_id) == [100, 101]
    assert np.allclose(t.severity_pred, np.array([0.3, 0.4]) * 2 + 1)            # seed mean, then target units
    assert np.allclose(t.severity_true, np.array([2.0, 3.0]) * 2 + 1)
    assert np.allclose(t.persistence_pred, np.array([1.1, 2.1]) + 4)
    assert np.isnan(t.recovery_24m_true[0]) and np.isclose(t.recovery_24m_true[1], 10 * 0.5 + 0.1)
    bad = _pred(0.2)
    bad.update({k: v for k, v in pa.items() if k.startswith("stats_")})
    bad["stats_severity"] = np.array([0.0, 1.0])
    with pytest.raises(ValueError):
        ris.last_fire_table([pa, bad], 5, (12, 24))
    f = t.assign(lc=[20, 20], n_fires=[2, 1])
    f.loc[1, "severity_pred"] = np.nan
    s = ris.pixel_scores(f, 24, C.RIS_PROFILES)
    assert list(s.scored) == [True, False] and np.isnan(s.ris_equal[1])
    f2 = t.assign(lc=[20, 30], n_fires=[2, 1])
    s2 = ris.pixel_scores(f2, 24, C.RIS_PROFILES, excluded_classes=[30])
    assert list(s2.scored) == [True, False] and s2.rank_severity[0] == 0.5          # one pixel in its class
