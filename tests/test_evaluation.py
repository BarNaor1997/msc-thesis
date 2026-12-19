import sys
from pathlib import Path

import numpy as np
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluation as E  # noqa: E402


def test_corrected_interval_matches_formula():
    v = np.array([0.50, 0.55, 0.52, 0.58, 0.54])
    r = E.corrected_interval(v)
    se = np.sqrt((1 / 5 + 1 / 4) * v.var(ddof=1))
    assert np.isclose(r["se"], se) and r["k"] == 5
    assert np.isclose(r["high"] - r["mean"], st.t.ppf(0.975, 4) * se)
    assert np.isnan(E.corrected_interval([0.5])["se"])
    assert E.corrected_interval([0.5, np.nan, 0.6])["k"] == 2


def test_paired_comparison_and_holm():
    a, b = np.array([0.6, 0.62, 0.58, 0.61, 0.63]), np.array([0.5, 0.55, 0.52, 0.51, 0.54])
    r = E.paired_comparison(a, b)
    t = r["mean"] / r["se"]
    assert np.isclose(r["p"], 2 * st.t.sf(abs(t), 4)) and r["low"] > 0
    adj = E.holm([0.01, 0.04, np.nan, 0.03])
    assert np.isclose(adj[0], 0.03) and np.isclose(adj[3], 0.06) and np.isclose(adj[1], 0.06) and np.isnan(adj[2])


def test_threshold_metrics():
    m = E.threshold_metrics([0.9, 0.8, 0.2, 0.7], [1, 0, 0, 1], 0.75)
    assert np.isclose(m["precision"], 0.5) and np.isclose(m["recall"], 0.5) and np.isclose(m["f1"], 0.5)


def test_regional_weights_reach_regional_share():
    burned = np.array([True, False, False, True])        # frame: 2 burned, 2 unburned
    w = E.regional_weights(np.array([0, 1, 2, 3]), burned, regional_odds=9.0)
    assert np.allclose(w, [1, 9, 9, 1])                  # weighted unburned:burned = 18:2 = 9
    wt = E.best_f1_threshold_weighted([0.9, 0.8, 0.1, 0.7], [1, 0, 0, 1], w)
    assert np.isclose(wt["threshold"], 0.9) and np.isclose(wt["recall"], 0.5)   # unweighted best F1: 0.7


def test_baseline_scores_and_skill_identity():
    rng = np.random.default_rng(0)
    t = rng.normal(size=200)
    pred = {"sev_true": t, "sev_pred": t + rng.normal(scale=0.3, size=200), "sev_base": t + rng.normal(scale=0.6, size=200),
            "recovery_true": np.c_[t, t], "recovery_pred": np.c_[t, t] + 0.1, "recovery_base": np.c_[t, t] * 0,
            "recovery_mask": np.ones((200, 2), bool)}
    pred["sev_base"][0] = np.nan
    r = E.baseline_scores(pred)
    ok = np.isfinite(pred["sev_base"])
    mse_m = np.mean((pred["sev_pred"][ok] - t[ok]) ** 2)
    mse_b = np.mean((pred["sev_base"][ok] - t[ok]) ** 2)
    assert np.isclose(E.skill_from_r2(r["r2_severity_paired"], r["r2_severity_baseline"]), 1 - mse_m / mse_b)


def test_subset_and_load_predictions(tmp_path):
    pred = {"det_prob": np.arange(4.0), "det_pixel": np.arange(4), "sev_true": np.arange(3.0),
            "reg_pixel": np.arange(2), "recovery_mask": np.ones((2, 2), bool), "pixel_id": np.arange(10, 14)}
    s = E.subset(pred, det=np.array([1, 0, 1, 0], bool), reg=np.array([0, 1], bool))
    assert s["det_prob"].tolist() == [0, 2] and len(s["sev_true"]) == 3 and s["recovery_mask"].shape == (1, 2)
    assert len(s["pixel_id"]) == 4
    np.savez(tmp_path / "p.npz", **pred, stats_severity=np.array([0.1, 0.05]))
    p, stats_ = E.load_predictions(tmp_path / "p.npz")
    assert "stats_severity" not in p and stats_["severity"] == (0.1, 0.05)
    assert np.allclose(E.unstandardize([1.0], stats_["severity"]), 0.15)


def test_regression_summary():
    r = E.regression_summary([1.0, 2.0, 3.0, np.nan], [1.5, 2.5, 3.5, 1.0])
    assert r["n"] == 3 and np.isclose(r["bias"], 0.5) and np.isclose(r["mae"], 0.5) and np.isclose(r["rmse"], 0.5)


def _synthetic_pred(rng, n_pix=40, n_steps=30, n_reg=30):
    det_pixel = np.repeat(np.arange(n_pix), n_steps)
    lab = ((rng.random(len(det_pixel)) < 0.08) & (det_pixel < n_pix // 2)).astype(np.float32)
    prob = np.clip(lab * 0.6 + rng.random(len(lab)) * 0.5, 0, 1).astype(np.float16)
    t = rng.normal(size=n_reg)
    rec_t = rng.normal(size=(n_reg, 2))
    pers_t = rng.normal(size=n_reg)
    return {"det_prob": prob, "det_label": lab, "det_drop_d": rng.normal(size=len(lab)),
            "det_drop_nbr": rng.normal(size=len(lab)), "det_pixel": det_pixel,
            "det_step": np.tile(np.arange(n_steps), n_pix),
            "sev_true": t, "sev_pred": t + rng.normal(scale=0.3, size=n_reg), "sev_base": t + 0.1,
            "sev_pixel": np.arange(n_reg), "sev_step": np.full(n_reg, 5),
            "reg_pixel": np.arange(n_reg), "reg_end_day": np.full(n_reg, 100), "reg_last_fire": np.ones(n_reg, bool),
            "recovery_true": rec_t, "recovery_pred": rec_t + rng.normal(scale=0.5, size=(n_reg, 2)),
            "recovery_base": rec_t + rng.normal(scale=0.8, size=(n_reg, 2)),
            "recovery_mask": np.ones((n_reg, 2), bool),
            "persistence_true": pers_t, "persistence_pred": pers_t + rng.normal(scale=0.5, size=n_reg),
            "persistence_base": pers_t + rng.normal(scale=0.9, size=n_reg),
            "persistence_mask": np.ones(n_reg, bool), "persistence_censored": rng.random(n_reg) < 0.1}


def test_score_run_and_thresholds():
    rng = np.random.default_rng(5)
    pred = _synthetic_pred(rng)
    stats_ = {"severity": (0.1, 0.05), "recovery_12m": (0.0, 0.1), "recovery_24m": (0.0, 0.1),
              "persistence_log_days": (4.0, 1.0)}
    burned = np.arange(40) < 20
    th = E.validation_thresholds(pred, burned, 60.0)
    res = E.score_run(pred, stats_, True, th, burned, 60.0)
    for k in ("pr_auc", "roc_auc", "f1", "f1_drop_d", "pr_auc_regional", "f1_regional", "r2_severity",
              "r2_severity_baseline", "mae_severity", "rmse_recovery_12m", "bias_persistence_log_days",
              "c_persistence"):
        assert k in res and np.isfinite(res[k]), k
    assert "threshold" not in res
    assert res["prevalence_regional"] < res["prevalence"]
    # MAE in days on the returned pixels: exp of the unstandardized log-day values
    msk = pred["persistence_mask"] & ~pred["persistence_censored"]
    m, sd = stats_["persistence_log_days"]
    days_true = np.exp(pred["persistence_true"][msk] * sd + m)
    days_pred = np.exp(pred["persistence_pred"][msk] * sd + m)
    assert np.isclose(res["mae_persistence_days"], np.mean(np.abs(days_pred - days_true)))
    det_only = E.score_run(pred, stats_, False, th, burned, 60.0)
    assert "r2_severity" not in det_only
