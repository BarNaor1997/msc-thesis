"""Inference on the test pixels with the saved weights of the final runs (notebook 08b).

Event-level detection. The detection labels of the training and of the step-level scores leave out the clear steps
within +-DATE_TOLERANCE_DAYS of a recorded fire date, and the positive label of a fire is its first clear acquisition
from day +DATE_TOLERANCE_DAYS + 1 (t_post). Event-level detection scores the probabilities on every clear step: a fire
is detected when an acquisition in [fire day - tolerance, t_post] reaches the validation threshold of the run, so an
alarm on the true fire acquisition counts whether the recorded date is exact or a few days off (Tatbul et al. 2018 for
range-based scoring of events). False alarms are the acquisitions of unburned pixels at or above the threshold, per
pixel-year of series up to the end of the fire records.

End-to-end regression. The regression heads are trained and scored given the recorded fire date (the input of an
event ends at its t_post). End-to-end, the input of a detected event ends at the acquisition of its first alarm in the
window, so that the three regression heads are scored on the information available when the model itself flags the
fire; missed fires have no end-to-end prediction and are counted.

Grouped permutation importance (Fisher et al. 2019; grouped: Gregorutti et al. 2017). The drop of each primary metric
when the information of one group of input channels is broken while the others are kept:
    an index channel: its values at every step are permuted among the pixels of a batch observed at that step (the
        batches are drawn in random order); the season and the acquisition conditions of the step are kept and the
        pixel-specific values are not (a permutation within the date, which avoids values that never occur on that
        date: Hooker et al. 2021);
    the land-cover block: the yearly land-cover codes of each pixel are replaced by those of another test pixel (one
        permutation of the pixels, all years together);
    the calendar block: the day-of-year channels of each series are permuted among its own clear steps (identical
        across pixels at a date, so a permutation between pixels would change nothing).

Operational prediction points (notebook 08d). The heads of a deployed system run where the model itself flags a fire,
recorded or not. The alarms of a pixel (acquisitions at or above the threshold up to the end of the fire records) are
grouped into events: an alarm less than `max_gap_days` after the previous alarm of the pixel belongs to the same
event, and the prediction point of an event is its first alarm. Regression samples are then built on any set of
prediction points (the recorded t_post of every fire, or the first alarm of every event): the input of a sample ends
at its point, severity is read at the step of its point and recovery and persistence at the last point of each pixel.
No target is attached to these samples: the predictions of points without a recorded fire describe the output of the
system and cannot be scored.
"""
from contextlib import contextmanager

import numpy as np
import torch

import dataset
import training


@torch.no_grad()
def predict_all_steps(model, det_loader, device):
    """Detection probabilities on every clear step of the detection samples of a role (loader not shuffled): the
    position of the pixel in the frame of the role, the grid step, the probability, the step-level label and whether
    the step is scored at the step level (detection_mask)."""
    model.eval()
    out = {k: [] for k in ("pixel", "step", "prob", "label", "scored")}
    for batch, targets in det_loader:
        batch, targets = training.to_device(batch, targets, device)
        o = training.forward(model, batch)
        obs = batch["observed"]
        rows, steps = torch.nonzero(obs, as_tuple=True)
        out["pixel"].append(targets["pixel"][rows])
        out["step"].append(steps)
        out["prob"].append(torch.sigmoid(o["detection_logit"][obs]).float())
        out["label"].append(targets["detection"][obs])
        out["scored"].append(targets["detection_mask"][obs])
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def step_acquisition_day(pos, step, frame, obs_day, step_days):
    """Day of the acquisition held by each (position in the frame, grid step): the last clear acquisition of the pixel
    in that step, as in the batches of dataset.Collate; -1 where the pixel has none."""
    import dataset
    rows, p = dataset.rows_of(frame)
    d = np.asarray(obs_day[rows], dtype=np.int64)
    key = p.astype(np.int64) * (1 << 20) + d // step_days
    last = np.r_[key[1:] != key[:-1], True]           # rows are in time order within each pixel
    k, v = key[last], d[last]
    q = np.asarray(pos, dtype=np.int64) * (1 << 20) + np.asarray(step, dtype=np.int64)
    i = np.clip(np.searchsorted(k, q), 0, len(k) - 1)
    return np.where(k[i] == q, v[i], -1)


def event_detection(steps, fires, threshold, burned, tol, records_end_day, from_day=None):
    """Event-level detection and false alarms at a threshold.

    steps: output of predict_all_steps with the acquisition day of every step ("day", step_acquisition_day); fires:
    fires of the frame with columns pos (position in the frame), day and t_post_day; burned: burned flag per position
    in the frame. A fire is detected when an acquisition in [day - tol, t_post_day] has a probability at or above the
    threshold; lag: days from the recorded fire date to the first such acquisition. False alarms: acquisitions of
    unburned pixels at or above the threshold up to records_end_day, per pixel-year. from_day: only fires and alarms
    from this day (temporal test period). Returns (per-fire table, summary dict)."""
    import pandas as pd
    start = 0 if from_day is None else from_day
    alarm = (steps["prob"] >= threshold) & (steps["day"] >= start) & (steps["day"] <= records_end_day)
    a = pd.DataFrame({"pos": steps["pixel"][alarm], "alarm_day": steps["day"][alarm]})
    f = fires.loc[fires.t_post_day.notna() & (fires.t_post_day <= records_end_day) & (fires.day >= start)]
    f = f.reset_index(drop=True)
    m = f[["pos", "day", "t_post_day"]].reset_index().merge(a, on="pos", how="inner")
    m = m[(m.alarm_day >= m.day - tol) & (m.alarm_day <= m.t_post_day)]
    first = m.groupby("index").alarm_day.min()
    f["first_alarm_day"] = first.reindex(f.index).to_numpy()
    f["detected"] = f.first_alarm_day.notna()
    f["lag_days"] = f.first_alarm_day - f.day
    unb = ~np.asarray(burned, dtype=bool)
    n_unburned = int(unb.sum())
    years = (records_end_day - start) / 365.25
    fa = a[unb[a.pos.to_numpy()]]
    det = f[f.detected]
    summary = {"n_fires": len(f), "detection_rate": float(f.detected.mean()) if len(f) else float("nan"),
               "lag_median_days": float(det.lag_days.median()) if len(det) else float("nan"),
               "share_detected_before_t_post": float((det.first_alarm_day < det.t_post_day).mean())
               if len(det) else float("nan"),
               "n_unburned_pixels": n_unburned,
               "false_alarms_per_pixel_year": len(fa) / (n_unburned * years) if n_unburned else float("nan"),
               "share_unburned_with_alarm": fa.pos.nunique() / n_unburned if n_unburned else float("nan")}
    return f, summary


@contextmanager
def regression_ends(ds, new_post_day):
    """Regression samples of a PixelSeries (regression=True) ending on other days: new_post_day maps (position in the
    frame, index of the fire in ds.fires[pos]) to the new end day; samples without one are left out. The targets of
    the samples are unchanged (the severity target is placed on the step of the new end). Restores the dataset."""
    keep = np.array([(int(p), int(k)) in new_post_day for p, k in zip(ds.reg_pixel, ds.reg_fire)], dtype=bool)
    saved = (ds.reg_pixel, ds.reg_fire, ds.reg_last, {p: v.copy() for p, v in ds.fires.items()})
    for (p, k), d in new_post_day.items():
        ds.fires[p][k, 1] = d
    ds.reg_pixel, ds.reg_fire, ds.reg_last = ds.reg_pixel[keep], ds.reg_fire[keep], ds.reg_last[keep]
    try:
        yield keep
    finally:
        ds.reg_pixel, ds.reg_fire, ds.reg_last, ds.fires = saved


def _permute_along(x, observed, channels, dim, generator):
    # values of `channels` permuted among the observed entries of every slice along `dim` (0: among the rows of a
    # step; 1: among the steps of a row); unobserved entries and the other channels are unchanged
    b, t = observed.shape
    pos = torch.arange(x.shape[dim], device=x.device, dtype=torch.float32)
    pos = (pos.view(-1, 1) if dim == 0 else pos.view(1, -1)).expand(b, t)
    r = torch.rand((b, t), generator=generator).to(x.device)
    donor = torch.argsort(torch.where(observed, r, r + 2.0), dim=dim)             # observed entries first, random
    target = torch.argsort(torch.where(observed, pos, pos + x.shape[dim]), dim=dim)   # observed entries first, in order
    other = (torch.arange(t, device=x.device).view(1, -1).expand(b, t) if dim == 0
             else torch.arange(b, device=x.device).view(-1, 1).expand(b, t))
    at = (lambda i: (i, other)) if dim == 0 else (lambda i: (other, i))
    ch = torch.zeros(x.shape[-1], dtype=torch.bool, device=x.device)
    ch[list(channels)] = True
    y = x.clone()
    y[at(target)] = torch.where(ch, x[at(donor)], x[at(target)])
    return y


class PermutedBatches:
    """Batches of a loader with the values of a group of channels permuted: mode 'between_pixels' (among the pixels of
    the batch observed at each step) or 'within_series' (among the clear steps of each sample)."""

    def __init__(self, loader, channels, mode, seed):
        if mode not in ("between_pixels", "within_series"):
            raise ValueError(mode)
        self.loader, self.channels, self.mode, self.seed = loader, list(channels), mode, seed

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed)
        dim = 0 if self.mode == "between_pixels" else 1
        for batch, targets in self.loader:
            batch = dict(batch)
            batch["x"] = _permute_along(batch["x"], batch["observed"], self.channels, dim, g)
            yield batch, targets

    def __len__(self):
        return len(self.loader)


@contextmanager
def permuted_landcover(datasets, seed):
    """The yearly land-cover codes of the pixels of a role replaced by those of other pixels of the role (one random
    permutation, shared by the detection and regression datasets of the role). Restores the datasets."""
    first = datasets[0]
    perm = np.random.default_rng(seed).permutation(len(first.landcover))
    saved = [ds.landcover for ds in datasets]
    for ds in datasets:
        ds.landcover = ds.landcover[perm]
    try:
        yield perm
    finally:
        for ds, lc in zip(datasets, saved):
            ds.landcover = lc


# ------------------------------------------------------------------ operational prediction points
def alarm_events(steps, threshold, records_end_day, max_gap_days):
    """Alarm events of every pixel from the output of predict_all_steps with the acquisition day of every step
    ("day"). Alarms: acquisitions at or above the threshold up to records_end_day. Within a pixel, an alarm less than
    max_gap_days after the previous one belongs to the same event. Returns the alarms (pos, alarm_day, event) and the
    events (pos, event, first_alarm_day, last_alarm_day, n_alarms, n_events of the pixel, last: the last event of the
    pixel)."""
    import pandas as pd
    day = np.asarray(steps["day"], dtype=np.int64)
    keep = (np.asarray(steps["prob"]) >= threshold) & (day >= 0) & (day <= records_end_day)
    a = pd.DataFrame({"pos": np.asarray(steps["pixel"], dtype=np.int64)[keep], "alarm_day": day[keep]})
    a = a.drop_duplicates().sort_values(["pos", "alarm_day"], kind="stable").reset_index(drop=True)
    gap = a.groupby("pos").alarm_day.diff()
    a["event"] = (gap.isna() | (gap >= max_gap_days)).astype(np.int64).groupby(a.pos).cumsum() - 1
    ev = (a.groupby(["pos", "event"]).alarm_day.agg(first_alarm_day="min", last_alarm_day="max", n_alarms="size")
          .reset_index())
    ev["n_events"] = ev.pos.map(ev.groupby("pos").size())
    ev["last"] = ev.event == ev.n_events - 1
    return a, ev


def match_recorded(alarms, events, fires, tol):
    """Whether each event holds an alarm in [day - tol, t_post] of a recorded fire of its pixel (the window of
    event_detection). fires: columns pos, day and t_post_day. Returns a boolean array aligned with events."""
    f = fires.loc[fires.t_post_day.notna(), ["pos", "day", "t_post_day"]]
    m = alarms.merge(f, on="pos", how="inner")
    m = m[(m.alarm_day >= m.day - tol) & (m.alarm_day <= m.t_post_day)]
    hit = set(zip(m.pos.to_numpy(), m.event.to_numpy()))
    return np.array([(p, e) in hit for p, e in zip(events.pos.to_numpy(), events.event.to_numpy())], dtype=bool)


def point_samples(frame, points, arrays, label_end, horizons_months, records_end_day):
    """Regression samples of the pixels of a role ending on given prediction points, as a PixelSeries: one sample per
    row of points (pos: position in the frame, point_day). The input of a sample ends at its point; the severity of
    the sample is read at the step of its point; recovery and persistence are read in the sample of the last point of
    each pixel. Every target mask is False."""
    import pandas as pd
    f = frame.reset_index(drop=True).copy()
    pts = points[["pos", "point_day"]].astype({"pos": np.int64, "point_day": np.float64})
    last_day = pts.groupby("pos").point_day.max()
    f["regression_sample"] = False
    f.loc[last_day.index, "regression_sample"] = True
    f["t_post_last_day"] = np.nan
    f.loc[last_day.index, "t_post_last_day"] = last_day.to_numpy()
    for h in horizons_months:
        f[f"recovery_{h}m_mask"] = False
    f["persistence_mask"] = False
    f["persistence_censored"] = False
    fires = pd.DataFrame({"pixel_id": f.pixel_id.to_numpy()[pts.pos.to_numpy()], "day": pts.point_day.to_numpy(),
                          "t_post_day": pts.point_day.to_numpy(), "S": 0.0, "severity_defined": True,
                          "dNBR": np.nan})
    return dataset.PixelSeries(f, fires, arrays, label_end, horizons_months, records_end_day, regression=True)


def point_predictions(pred, target_stats, horizons_months, step_days):
    """Predictions of the samples of point_samples (output of training.predict), one row per sample: position in the
    frame, point day, whether it is the last point of the pixel, and the heads in the units of the targets (severity
    and recovery in NBR units of D, persistence in log days)."""
    import pandas as pd
    reg_pixel, end = np.asarray(pred["reg_pixel"], np.int64), np.asarray(pred["reg_end_day"], np.int64)
    assert len(pred["sev_pred"]) == len(reg_pixel) and (np.asarray(pred["sev_pixel"]) == reg_pixel).all() and \
        (np.asarray(pred["sev_step"]) == end // step_days).all(), "severity is not read at the point of every sample"
    un = lambda v, key: np.asarray(v, dtype=float) * target_stats[key][1] + target_stats[key][0]
    out = {"pos": reg_pixel, "point_day": end, "last": np.asarray(pred["reg_last_fire"], bool),
           "severity_pred": un(pred["sev_pred"], "severity"),
           "persistence_pred": un(pred["persistence_pred"], "persistence_log_days")}
    rec = np.asarray(pred["recovery_pred"], dtype=float).reshape(len(reg_pixel), -1)
    for i, h in enumerate(horizons_months):
        out[f"recovery_{h}m_pred"] = un(rec[:, i], f"recovery_{h}m")
    return pd.DataFrame(out)
