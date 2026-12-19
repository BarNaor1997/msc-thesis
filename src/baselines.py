"""Baselines of every head, against which the models are scored (notebooks 06-08).

Every baseline uses only what is known at the end of the sample, and its parameters are fitted on the training
pixels of the evaluation cell:
    detection    the drop of D (on the controls of the date) or of the NBR of the pixel between two consecutive clear
                 acquisitions; the PR-AUC of the drop as a score, and a threshold chosen on the validation pixels.
                 The two versions show what the normalization by the controls adds.
    severity     dNBR: the same change without the controls, NBR(t_pre) - NBR(t_post), computed directly from the
                 two acquisitions of the input.
    recovery,    the median of the training pixels of the same land-cover class (of the first fire) and quartile of
    persistence  the severity of the last fire (quartiles of the training pixels); a group with fewer than
                 MIN_GROUP pixels takes the median of its class, and a class without training pixels the median of
                 every training pixel. Persistence is right-censored: its median is the Kaplan-Meier median.
Scores relative to a baseline (training.scores): 1 - MSE / MSE_baseline for severity and recovery (R^2 is this score
with the training mean as the baseline), (C - C_baseline) / (1 - C_baseline) for persistence.
"""
import numpy as np
import pandas as pd
import torch

MIN_GROUP = 50
LOW_SCORE = -1e3          # score of a step without a previous clear acquisition


# ------------------------------------------------------------------ detection
def detection_drop(values, observed):
    """Drop between the previous clear step and every step, value(previous) - value(step), for a (B, T) tensor of
    values on the clear steps; LOW_SCORE where there is no previous clear step or a value is missing."""
    b, t = observed.shape
    steps = torch.arange(t, device=observed.device).expand(b, t)
    pos = torch.where(observed, steps, torch.full_like(steps, -1))
    last = torch.cummax(pos, dim=1).values
    prev = torch.cat([torch.full((b, 1), -1, device=pos.device, dtype=pos.dtype), last[:, :-1]], dim=1)
    prev_value = torch.gather(values, 1, prev.clamp(min=0))
    drop = prev_value - values
    valid = (prev >= 0) & torch.isfinite(drop)
    return torch.where(valid, drop, torch.full_like(drop, LOW_SCORE))


# ------------------------------------------------------------------ recovery and persistence
def km_median(time, event):
    """Kaplan-Meier median of right-censored times (event False = censored); inf when the survival stays above 0.5."""
    time, event = np.asarray(time, dtype=np.float64), np.asarray(event, dtype=bool)
    if len(time) == 0:
        return np.nan
    order = np.argsort(time, kind="stable")
    t, e = time[order], event[order]
    uniq, first = np.unique(t, return_index=True)
    deaths = np.add.reduceat(e.astype(np.int64), first)
    at_risk = len(t) - first
    surv = np.cumprod(1.0 - deaths / at_risk)
    below = np.flatnonzero(surv <= 0.5)
    return float(uniq[below[0]]) if len(below) else np.inf


def severity_groups(frame, train, column="S_last"):
    """Quartile of the severity of the last fire of every pixel, with edges from the training pixels; -1 where the
    severity is missing."""
    s = frame[column].to_numpy(np.float64)
    edges = np.nanquantile(s[train & np.isfinite(s)], [0.25, 0.5, 0.75]) if np.isfinite(s[train]).any() else []
    q = np.searchsorted(edges, s, side="right") if len(edges) else np.zeros(len(s), int)
    return np.where(np.isfinite(s), q, -1)


def group_baseline(frame, train, value, defined, censored=None):
    """Baseline value of every pixel of frame: the median of `value` over the training pixels where it is defined,
    by (class of the first fire, severity quartile), with the fall-backs of the module docstring. With `censored`,
    the Kaplan-Meier median (censored pixels as right-censored times); a median that does not exist (fewer than half
    returned) is set above every finite median, which keeps the order of the groups."""
    lc = frame.lc_first_fire.to_numpy()
    q = severity_groups(frame, train)
    use = train & defined & np.isfinite(value)
    d = pd.DataFrame({"lc": lc[use], "q": q[use], "v": value[use],
                      "e": ~censored[use] if censored is not None else np.ones(use.sum(), bool)})

    def med(g):
        return km_median(g.v, g.e) if censored is not None else float(np.median(g.v))

    by_group, by_class = {}, {}
    for key, g in d[d.q >= 0].groupby(["lc", "q"]):
        if len(g) >= MIN_GROUP:
            by_group[key] = med(g)
    for key, g in d.groupby("lc"):
        by_class[key] = med(g)
    overall = med(d) if len(d) else np.nan
    out = np.array([by_group.get(k, np.nan) for k in zip(lc, q)], dtype=np.float64)
    fill = np.array([by_class.get(c, np.nan) for c in lc], dtype=np.float64)
    out = np.where(np.isnan(out), fill, out)
    out = np.where(np.isnan(out), overall, out)
    if censored is not None:
        finite = out[np.isfinite(out)]
        top = (finite.max() if len(finite) else 0.0) + 1.0
        out = np.where(np.isinf(out), top, out)
    return out


def regression_baselines(frame, train, horizons_months):
    """Baseline columns of the recovery targets (one per horizon) and of persistence, in the standardized units of
    the targets of src/dataset.build_targets, added to a copy of frame."""
    out = frame.copy()
    for h in horizons_months:
        out[f"recovery_{h}m_baseline"] = group_baseline(frame, train, frame[f"recovery_{h}m_target"].to_numpy(),
                                                        frame[f"recovery_{h}m_mask"].to_numpy(bool))
    out["persistence_baseline"] = group_baseline(frame, train, frame.persistence_target.to_numpy(),
                                                 frame.persistence_mask.to_numpy(bool),
                                                 frame.persistence_censored.to_numpy(bool))
    return out


# ------------------------------------------------------------------ thresholds
def best_f1_threshold(score, label):
    """Threshold of the highest F1 over the steps (score >= threshold is a detection), with the F1, precision and
    recall at it."""
    score, label = np.asarray(score, dtype=np.float64), np.asarray(label, dtype=bool)
    if label.sum() == 0:
        return {"threshold": np.nan, "f1": np.nan, "precision": np.nan, "recall": np.nan}
    order = np.argsort(-score, kind="stable")
    s, y = score[order], label[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    last = np.r_[s[1:] != s[:-1], True]           # one point per distinct threshold
    tp, fp, s = tp[last], fp[last], s[last]
    precision, recall = tp / (tp + fp), tp / label.sum()
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = int(np.argmax(f1))
    return {"threshold": float(s[i]), "f1": float(f1[i]), "precision": float(precision[i]),
            "recall": float(recall[i])}
