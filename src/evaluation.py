"""Test scores of the final runs, intervals over the folds and comparisons between models (notebooks 08a and 08b).

Intervals over the K spatial folds use the corrected resampled t statistic of Nadeau & Bengio (2003): the variance of
the fold values is multiplied by (1/K + n_test/n_train) instead of 1/K, because the training sets of the folds overlap,
and the interval uses t with K - 1 degrees of freedom (Bouckaert & Frank 2004). In a cell, one fold is the test set,
the next the validation set and the other three the training set, so n_test/n_train is about 1/3 (the notebooks pass
the mean ratio of the pixel counts of the folds). Paired comparisons use the fold differences of two models; families
of comparisons are adjusted with the Holm (1979) step-down procedure.

Regional prevalence: the sample holds every burned pixel and as many unburned pixels, so burned pixels are far more
common in it than in the region. Weighting the detection steps of unburned pixels by the regional ratio of unburned to
burned pixels (relative to the ratio in the frame) gives PR-AUC, precision and F1 at the regional share of burned
pixels (Saito & Rehmsmeier 2015 for the dependence of precision on prevalence).
"""
import numpy as np
from scipy import stats as st


# ------------------------------------------------------------------ intervals and tests over folds
def corrected_interval(values, confidence=0.95, test_train_ratio=None):
    """Mean of the fold values and its corrected t interval (Nadeau & Bengio 2003). test_train_ratio: n_test/n_train
    of a fold (default 1/(K-1): all other folds in training). NaN values are left out. Returns mean, se, low, high, k."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    k = len(v)
    if k < 2:
        return {"mean": float(np.mean(v)) if k else float("nan"), "se": float("nan"), "low": float("nan"),
                "high": float("nan"), "k": k}
    ratio = 1.0 / (k - 1) if test_train_ratio is None else float(test_train_ratio)
    se = float(np.sqrt((1.0 / k + ratio) * np.var(v, ddof=1)))
    half = float(st.t.ppf(0.5 + confidence / 2, k - 1)) * se
    m = float(np.mean(v))
    return {"mean": m, "se": se, "low": m - half, "high": m + half, "k": k}


def paired_comparison(a, b, confidence=0.95, test_train_ratio=None):
    """Fold differences a - b: corrected interval of the mean difference and the two-sided p value of the corrected
    t statistic (folds where either value is missing are left out)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    res = corrected_interval(d, confidence, test_train_ratio)
    if res["k"] < 2 or not np.isfinite(res["se"]):
        res["p"] = float("nan")
    elif res["se"] == 0:
        res["p"] = 0.0 if res["mean"] != 0 else 1.0
    else:
        res["p"] = float(2 * st.t.sf(abs(res["mean"] / res["se"]), res["k"] - 1))
    return res


def holm(pvalues):
    """Holm-adjusted p values of one family (NaN values are not counted and stay NaN)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if m == 0:
        return out.tolist()
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


# ------------------------------------------------------------------ detection at a fixed threshold
def threshold_metrics(score, label, threshold):
    """Precision, recall and F1 of score >= threshold (threshold chosen on other pixels)."""
    score, label = np.asarray(score, dtype=np.float64), np.asarray(label, dtype=bool)
    if not np.isfinite(threshold):
        return {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")}
    pred = score >= threshold
    tp = float((pred & label).sum())
    n_pred, n_pos = float(pred.sum()), float(label.sum())
    precision = tp / n_pred if n_pred else float("nan")
    recall = tp / n_pos if n_pos else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0 else 0.0 if n_pos else float("nan"))
    return {"precision": precision, "recall": recall, "f1": f1}


def regional_weights(det_pixel, burned_frame, regional_odds):
    """Weight of every detection step: 1 for steps of burned pixels; for steps of unburned pixels, the regional ratio of
    unburned to burned pixels divided by that ratio in the frame (positions det_pixel in burned_frame)."""
    burned_frame = np.asarray(burned_frame, dtype=bool)
    n_b, n_u = int(burned_frame.sum()), int((~burned_frame).sum())
    w_u = regional_odds * n_b / n_u if n_u and n_b else 1.0
    return np.where(burned_frame[np.asarray(det_pixel, dtype=np.int64)], 1.0, w_u)


def best_f1_threshold_weighted(score, label, weight):
    """Threshold of the highest weighted F1 (score >= threshold), with the weighted F1, precision and recall."""
    score, label = np.asarray(score, dtype=np.float64), np.asarray(label, dtype=bool)
    weight = np.asarray(weight, dtype=np.float64)
    if label.sum() == 0:
        return {"threshold": np.nan, "f1": np.nan, "precision": np.nan, "recall": np.nan}
    order = np.argsort(-score, kind="stable")
    s, y, w = score[order], label[order], weight[order]
    tp, fp = np.cumsum(w * y), np.cumsum(w * ~y)
    last = np.r_[s[1:] != s[:-1], True]
    tp, fp, s = tp[last], fp[last], s[last]
    precision, recall = tp / (tp + fp), tp / (weight * label).sum()
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = int(np.argmax(f1))
    return {"threshold": float(s[i]), "f1": float(f1[i]), "precision": float(precision[i]),
            "recall": float(recall[i])}


def weighted_threshold_metrics(score, label, weight, threshold):
    """Weighted precision, recall and F1 of score >= threshold."""
    score, label = np.asarray(score, dtype=np.float64), np.asarray(label, dtype=bool)
    weight = np.asarray(weight, dtype=np.float64)
    if not np.isfinite(threshold):
        return {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")}
    pred = score >= threshold
    tp, n_pred, n_pos = (weight * (pred & label)).sum(), (weight * pred).sum(), (weight * label).sum()
    precision = tp / n_pred if n_pred else float("nan")
    recall = tp / n_pos if n_pos else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0 else 0.0 if n_pos else float("nan"))
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


# ------------------------------------------------------------------ regression
def _r2(true, pred):
    true, pred = np.asarray(true, dtype=float), np.asarray(pred, dtype=float)
    if len(true) < 2:
        return float("nan")
    ss = float(np.sum((true - true.mean()) ** 2))
    return 1.0 - float(np.sum((true - pred) ** 2)) / ss if ss > 0 else float("nan")


def skill_from_r2(r2_model, r2_baseline):
    """(R2_model - R2_baseline) / (1 - R2_baseline): equal to 1 - MSE_model / MSE_baseline on the same samples."""
    return (r2_model - r2_baseline) / (1 - r2_baseline) if np.isfinite(r2_baseline) and r2_baseline < 1 else float("nan")


def baseline_scores(pred, horizons_months=(12, 24)):
    """R2 of the model and of the baseline of each regression head on the samples where both are defined (severity:
    dNBR; recovery: group median), so that the two numbers are paired."""
    res = {}
    t, p, b = (np.asarray(pred[k], dtype=float) for k in ("sev_true", "sev_pred", "sev_base"))
    ok = np.isfinite(t) & np.isfinite(p) & np.isfinite(b)
    res["r2_severity_paired"], res["r2_severity_baseline"] = _r2(t[ok], p[ok]), _r2(t[ok], b[ok])
    for k, h in enumerate(horizons_months):
        m = np.asarray(pred["recovery_mask"][:, k], dtype=bool)
        t, p, b = (np.asarray(pred[f"recovery_{x}"][:, k], dtype=float)[m] for x in ("true", "pred", "base"))
        ok = np.isfinite(t) & np.isfinite(p) & np.isfinite(b)
        res[f"r2_recovery_{h}m_paired"], res[f"r2_recovery_{h}m_baseline"] = _r2(t[ok], p[ok]), _r2(t[ok], b[ok])
    return res


def unstandardize(values, stats_):
    """Values in the units of the target from standardized values; stats_ = (mean, sd)."""
    m, sd = stats_
    return np.asarray(values, dtype=float) * sd + m


def regression_summary(true, pred):
    """R2, MAE, RMSE, bias (mean of pred - true) and n of one regression target (finite pairs)."""
    true, pred = np.asarray(true, dtype=float), np.asarray(pred, dtype=float)
    ok = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[ok], pred[ok]
    if len(true) == 0:
        return {"r2": float("nan"), "mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "n": 0}
    e = pred - true
    return {"r2": _r2(true, pred), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "bias": float(np.mean(e)), "n": int(len(true))}


# ------------------------------------------------------------------ prediction files
DET_KEYS = ("det_prob", "det_label", "det_drop_d", "det_drop_nbr", "det_pixel", "det_step")
SEV_KEYS = ("sev_pred", "sev_true", "sev_base", "sev_pixel", "sev_step")
REG_PREFIXES = ("reg_", "recovery_", "persistence_")


def load_predictions(path):
    """Predictions saved by training.save_predictions: (arrays, standardization of the targets {name: (mean, sd)})."""
    with np.load(path, allow_pickle=False) as z:
        pred = {k: z[k] for k in z.files if not k.startswith("stats_")}
        target_stats = {k[len("stats_"):]: (float(z[k][0]), float(z[k][1])) for k in z.files if k.startswith("stats_")}
    return pred, target_stats


def subset(pred, det=None, sev=None, reg=None):
    """Predictions restricted by boolean masks over the detection steps, the severity targets and the regression
    samples (None: unchanged). Positions in the frame (det_pixel, sev_pixel, reg_pixel) and pixel_id are kept."""
    out = dict(pred)
    if det is not None:
        for k in DET_KEYS:
            if k in out:
                out[k] = out[k][det]
    if sev is not None:
        for k in SEV_KEYS:
            if k in out:
                out[k] = out[k][sev]
    if reg is not None:
        for k in list(out):
            if k.startswith(REG_PREFIXES):
                out[k] = out[k][reg]
    return out


# ------------------------------------------------------------------ scores of one run
HEAD_STATS = {"severity": "severity", "recovery_12m": "recovery_12m", "recovery_24m": "recovery_24m",
              "persistence": "persistence_log_days"}


def validation_thresholds(val_pred, burned_frame, regional_odds):
    """Thresholds of the highest F1 on the validation steps of a run: the model, the two drop baselines, and the
    model with the steps of unburned pixels weighted to the regional share."""
    import baselines
    lab = val_pred["det_label"] > 0.5
    out = {"model": baselines.best_f1_threshold(val_pred["det_prob"], lab)["threshold"]}
    for key in ("drop_d", "drop_nbr"):
        out[key] = baselines.best_f1_threshold(np.nan_to_num(val_pred[f"det_{key}"], nan=-np.inf), lab)["threshold"]
    w = regional_weights(val_pred["det_pixel"], burned_frame, regional_odds)
    out["model_regional"] = best_f1_threshold_weighted(val_pred["det_prob"], lab, w)["threshold"]
    return out


def score_run(pred, target_stats, with_heads, thresholds, burned_frame, regional_odds, horizons_months=(12, 24)):
    """Test scores of one run (predictions of notebook 07, already restricted to the steps and samples to score).

    thresholds: chosen on the validation pixels of the same run (validation_thresholds). burned_frame: burned flag of
    every pixel of the frame of the role (det_pixel indexes it). The best-F1 values that training.scores computes on
    the labels it is given are not kept: on test pixels they would use the test labels."""
    from sklearn.metrics import average_precision_score
    import training
    res = training.scores(pred, target_stats, with_heads, horizons_months)
    for k in ("f1", "threshold", "precision", "recall"):
        res.pop(k, None)
    lab = pred["det_label"] > 0.5
    prob = pred["det_prob"].astype(np.float64)
    for name, score, key in (("", prob, "model"), ("_drop_d", pred["det_drop_d"], "drop_d"),
                             ("_drop_nbr", pred["det_drop_nbr"], "drop_nbr")):
        m = threshold_metrics(np.nan_to_num(score, nan=-np.inf), lab, thresholds[key])
        res.update({f"precision{name}": m["precision"], f"recall{name}": m["recall"], f"f1{name}": m["f1"]})
    res["prevalence"] = float(lab.mean()) if len(lab) else float("nan")
    w = regional_weights(pred["det_pixel"], burned_frame, regional_odds)
    two = 0 < lab.sum() < len(lab)
    res["pr_auc_regional"] = float(average_precision_score(lab, prob, sample_weight=w)) if two else float("nan")
    res["prevalence_regional"] = float((w * lab).sum() / w.sum()) if len(lab) else float("nan")
    m = weighted_threshold_metrics(prob, lab, w, thresholds["model_regional"])
    res.update({f"{k}_regional": v for k, v in m.items()})
    if not with_heads or "sev_true" not in pred:
        return res
    res.update(baseline_scores(pred, horizons_months))
    s = regression_summary(unstandardize(pred["sev_true"], target_stats[HEAD_STATS["severity"]]),
                           unstandardize(pred["sev_pred"], target_stats[HEAD_STATS["severity"]]))
    res.update({f"{k}_severity": v for k, v in s.items() if k != "r2"})
    for k, h in enumerate(horizons_months):
        msk = pred["recovery_mask"][:, k].astype(bool)
        sts = target_stats[HEAD_STATS[f"recovery_{h}m"]]
        s = regression_summary(unstandardize(pred["recovery_true"][msk, k], sts),
                               unstandardize(pred["recovery_pred"][msk, k], sts))
        res.update({f"{kk}_recovery_{h}m": v for kk, v in s.items() if kk not in ("r2", "n")})
    msk = pred["persistence_mask"].astype(bool) & ~pred["persistence_censored"].astype(bool)
    sts = target_stats[HEAD_STATS["persistence"]]
    log_true = unstandardize(pred["persistence_true"][msk], sts)
    log_pred = unstandardize(pred["persistence_pred"][msk], sts)
    s = regression_summary(log_true, log_pred)
    res.update({f"{k}_persistence_log_days": v for k, v in s.items() if k not in ("r2", "n")})
    # the same returned pixels in days: exp of the log-day values (the prediction back-transformed without a bias
    # correction, i.e. on the scale of the median of a log-normal error rather than of its mean)
    res["mae_persistence_days"] = regression_summary(np.exp(log_true), np.exp(log_pred))["mae"]
    return res
