"""Restoration Indicator Score (RIS) demonstration: the four indicators of the burned test pixels combined under
alternative weight profiles (notebook 08a, section 10).

One row per pixel, from the regression sample of its last fire. Every indicator is oriented so that a higher value
means more need, converted to a percentile rank among the population pixels of the same land-cover class (or of all
classes), and the RIS of a profile is the weighted sum of the four ranks. The same score is computed from the model
predictions (mean over the seeds) and from the analytical targets of the same pixels; recurrence is a count from the
fire records and is identical in both. Censored persistence targets enter the analytical score as the observed
follow-up, a lower bound of the time to return.

The out-of-fold table scores every burned pixel from the test predictions of the spatial cell whose test fold holds
it, in target units, with percentile ranks within the land-cover class over the pixels of all folds together.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats as st

SOURCES = ("pred", "true")


def percentile_rank(values, groups=None):
    """Percentile rank in [0, 1] of every value within its group (all values one group if groups is None): average
    rank of ties, (rank - 1) / (n - 1); 0.5 for a group of one."""
    v = pd.Series(np.asarray(values, dtype=float))
    g = pd.Series(np.zeros(len(v), dtype=np.int64) if groups is None else np.asarray(groups))
    r = v.groupby(g).rank(method="average")
    n = g.map(g.value_counts())
    out = np.where(n > 1, (r - 1) / (n - 1).clip(lower=1), 0.5)
    return out.astype(float)


def check_weights(profiles):
    """Every profile has one weight per indicator, all non-negative, summing to 1."""
    for name, w in profiles.items():
        w = np.asarray(w, dtype=float)
        if len(w) != 4 or (w < 0).any() or not np.isclose(w.sum(), 1.0):
            raise ValueError(f"weights of profile {name} must be 4 non-negative values summing to 1: {w}")


def need_values(frame, source):
    """(n, 4) indicator values of a population frame, oriented so that higher = more need: severity, persistence,
    recovery with the sign reversed, recurrence."""
    return np.column_stack([frame[f"severity_{source}"], frame[f"persistence_{source}"],
                            -frame[f"recovery_{source}"], frame["n_fires"]]).astype(float)


def ranks(frame, source, scope):
    """(n, 4) percentile ranks of the four indicators; scope "class" ranks within the land-cover class, "all" over
    the whole population."""
    vals = need_values(frame, source)
    groups = frame["lc"].to_numpy() if scope == "class" else None
    return np.column_stack([percentile_rank(vals[:, j], groups) for j in range(vals.shape[1])])


def score(rank_matrix, weights):
    """RIS: weighted sum of the percentile ranks."""
    return np.asarray(rank_matrix, dtype=float) @ np.asarray(weights, dtype=float)


def top_set(scores, ids, share):
    """Ids of the ceil(share * n) highest scores; ties broken by the smaller id."""
    scores, ids = np.asarray(scores, dtype=float), np.asarray(ids)
    k = int(math.ceil(share * len(scores)))
    order = np.lexsort((ids, -scores))
    return set(ids[order[:k]].tolist())


def jaccard(a, b):
    """Overlap of two sets: |a & b| / |a | b| (1 for two empty sets)."""
    u = len(a | b)
    return len(a & b) / u if u else 1.0


def agreement(score_a, score_b, ids, share):
    """Spearman correlation of two scores of the same pixels and the Jaccard overlap of their top shares."""
    rho = st.spearmanr(score_a, score_b).statistic if len(ids) > 1 else float("nan")
    return {"spearman": float(rho), "top_jaccard": jaccard(top_set(score_a, ids, share), top_set(score_b, ids, share))}


def fire_count_bin(n_fires, bins):
    """Label of the bin of every fire count; the last bin is open ("4+" for bins ending at 4)."""
    n = np.asarray(n_fires)
    last = bins[-1]
    return np.where(n >= last, f"{last}+", n.astype(str))


def composition(frame, top_ids, column):
    """Share of every value of `column` among the top pixels and in the whole population."""
    top = frame[frame.pixel_id.isin(top_ids)][column].value_counts(normalize=True)
    pop = frame[column].value_counts(normalize=True)
    return pd.DataFrame({"share_top": top, "share_population": pop}).fillna(0.0).rename_axis("value").reset_index()


RANK_NAMES = ("severity", "persistence", "recovery", "recurrence")


def check_seeds(preds):
    """The prediction dicts of the seeds hold the same regression samples in the same order and the same target
    standardization."""
    p0 = preds[0]
    for p in preds[1:]:
        for k in ("reg_pixel", "reg_end_day", "reg_last_fire", "sev_pixel", "sev_step"):
            if not np.array_equal(p[k], p0[k]):
                raise ValueError(f"the seeds do not share the regression samples ({k})")
        for k in p0:
            if k.startswith("stats_") and not np.allclose(p[k], p0[k]):
                raise ValueError(f"the seeds do not share the target standardization ({k})")


def _last_fire(p0, step_days):
    # positions of the last-fire samples, their pixel positions and the index of their severity sample (-1: none)
    last = np.asarray(p0["reg_last_fire"], dtype=bool)
    pos = np.asarray(p0["reg_pixel"], dtype=np.int64)[last]
    end_step = (np.asarray(p0["reg_end_day"], dtype=np.int64) // step_days)[last]
    sev_key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(p0["sev_pixel"], p0["sev_step"]))}
    sev_i = np.array([sev_key.get((int(a), int(b)), -1) for a, b in zip(pos, end_step)], dtype=np.int64)
    return last, pos, sev_i


def last_fire_table(preds, step_days, horizons):
    """One row per last-fire sample of a cell and model: predictions averaged over the seeds and targets, both in
    the units of the targets (severity and recovery in NBR units of D, persistence in log days), using the
    standardization of the cell (stats_<target>). Targets are NaN where undefined. The severity prediction is NaN
    where the severity target is undefined, because predictions are saved only at defined severity targets."""
    check_seeds(preds)
    p0 = preds[0]
    stats_ = {k[len("stats_"):]: np.asarray(v, dtype=float) for k, v in p0.items() if k.startswith("stats_")}
    un = lambda v, key: np.asarray(v, dtype=float) * stats_[key][1] + stats_[key][0]
    mean = lambda k: np.mean([np.asarray(p[k], dtype=float) for p in preds], axis=0)
    last, pos, sev_i = _last_fire(p0, step_days)
    has_sev = sev_i >= 0
    j = np.maximum(sev_i, 0)
    per_mask = np.asarray(p0["persistence_mask"], dtype=bool)[last]
    rec_mask = np.asarray(p0["recovery_mask"], dtype=bool)[last]
    out = {"pixel_id": np.asarray(p0["pixel_id"])[pos],
           "severity_pred": np.where(has_sev, un(mean("sev_pred")[j], "severity"), np.nan),
           "severity_true": np.where(has_sev, un(np.asarray(p0["sev_true"])[j], "severity"), np.nan),
           "persistence_pred": un(mean("persistence_pred")[last], "persistence_log_days"),
           "persistence_true": np.where(per_mask, un(np.asarray(p0["persistence_true"])[last],
                                                     "persistence_log_days"), np.nan),
           "persistence_censored": np.asarray(p0["persistence_censored"], dtype=bool)[last] & per_mask}
    rec_pred, rec_true = mean("recovery_pred")[last], np.asarray(p0["recovery_true"], dtype=float)[last]
    for i, h in enumerate(horizons):
        out[f"recovery_{h}m_pred"] = un(rec_pred[:, i], f"recovery_{h}m")
        out[f"recovery_{h}m_true"] = np.where(rec_mask[:, i], un(rec_true[:, i], f"recovery_{h}m"), np.nan)
    return pd.DataFrame(out)


def pixel_scores(frame, horizon, profiles, excluded_classes=()):
    """Out-of-fold score of every pixel of a per-pixel table (columns of last_fire_table, lc and n_fires): a pixel
    is scored when its four predicted indicators are defined and its class is not excluded; the percentile ranks are
    computed within the land-cover class over all scored pixels, and the RIS of every profile is the weighted sum of
    the ranks (NaN for pixels not scored)."""
    vals = np.column_stack([frame["severity_pred"], frame["persistence_pred"], -frame[f"recovery_{horizon}m_pred"],
                            frame["n_fires"]]).astype(float)
    scored = np.isfinite(vals).all(axis=1) & frame["lc"].notna().to_numpy() & \
        ~frame["lc"].isin(list(excluded_classes)).to_numpy()
    out = frame.copy()
    out["scored"] = scored
    rk = np.full(vals.shape, np.nan)
    lc = frame["lc"].to_numpy()[scored]
    for i in range(vals.shape[1]):
        rk[scored, i] = percentile_rank(vals[scored, i], lc)
    for i, name in enumerate(RANK_NAMES):
        out[f"rank_{name}"] = rk[:, i]
    for name, w in profiles.items():
        out[f"ris_{name}"] = rk @ np.asarray(w, dtype=float)
    return out


def population(preds, pixel_lc, pixel_fires, horizon_index, step_days, excluded_classes=()):
    """Population of one cell and model: one row per burned pixel (sample of its last fire) with every indicator
    defined, predictions averaged over the seeds.

    preds: prediction dicts of the seeds (keys of training.predict and pixel_id), the same samples in the same order;
    pixel_lc: Series pixel_id -> land-cover class of the year of the last fire; pixel_fires: Series pixel_id -> number
    of recorded fires; horizon_index: column of the recovery horizon. Returns the frame and the number of last-fire
    samples dropped for each reason, in the order applied."""
    check_seeds(preds)
    p0 = preds[0]
    mean = lambda k: np.mean([np.asarray(p[k], dtype=float) for p in preds], axis=0)
    last, pos, sev_i = _last_fire(p0, step_days)
    sev_pred, sev_true = mean("sev_pred"), np.asarray(p0["sev_true"], dtype=float)
    rec_mask = np.asarray(p0["recovery_mask"], dtype=bool)[last, horizon_index]
    per_mask = np.asarray(p0["persistence_mask"], dtype=bool)[last]
    f = pd.DataFrame({
        "pixel_id": np.asarray(p0["pixel_id"])[pos],
        "severity_pred": np.where(sev_i >= 0, sev_pred[np.maximum(sev_i, 0)], np.nan),
        "severity_true": np.where(sev_i >= 0, sev_true[np.maximum(sev_i, 0)], np.nan),
        "persistence_pred": mean("persistence_pred")[last],
        "persistence_true": np.asarray(p0["persistence_true"], dtype=float)[last],
        "persistence_censored": np.asarray(p0["persistence_censored"], dtype=bool)[last],
        "recovery_pred": mean("recovery_pred")[last, horizon_index],
        "recovery_true": np.asarray(p0["recovery_true"], dtype=float)[last, horizon_index]})
    f["lc"] = f.pixel_id.map(pixel_lc)
    f["n_fires"] = f.pixel_id.map(pixel_fires)
    dropped = {}
    rules = [("no severity target", sev_i < 0),
             ("no recovery target at the horizon", ~rec_mask),
             ("no persistence target", ~per_mask),
             ("no land-cover class", f.lc.isna().to_numpy()),
             ("class not prioritized", f.lc.isin(list(excluded_classes)).to_numpy())]
    keep = np.ones(len(f), dtype=bool)
    for reason, bad in rules:
        dropped[reason] = int((keep & bad).sum())
        keep &= ~bad
    f = f[keep].reset_index(drop=True)
    f["lc"] = f.lc.astype(int)
    f["n_fires"] = f.n_fires.astype(int)
    return f, dropped
