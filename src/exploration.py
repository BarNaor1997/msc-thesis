"""Computations of notebook 03 on every pixel of the sample, strip by strip.

Medians over many pixels are taken from histograms that add up across strips (`Hist`), so that no table of all
observations is held in memory. Every other result is a value per fire, per pseudo-fire or per burned pixel,
computed on the strip that holds the pixel and collected afterwards.
"""
import numpy as np
import pandas as pd

import indicators
import spectral

TOLERANCES = (0, 1, 2, 3, 5, 7, 10, 15, 30)   # days left out around the recorded date (notebook 03, section 6.3)
SHIFTS = tuple(range(-5, 4))                    # moves of the recorded date, without tolerance (section 6.3)
STEP_WINDOW = 60                                # days around the recorded date searched for the largest drop (6.2)


# ------------------------------------------------------------------ histograms
class Hist:
    """Counts of a value in fixed bins for every combination of integer keys; the median is read from the counts,
    interpolated within its bin (exact to the bin width)."""

    def __init__(self, key_sizes, lo=-1.5, hi=1.5, width=0.005):
        self.lo, self.width = lo, width
        self.n_bins = int(round((hi - lo) / width))
        self.counts = np.zeros(tuple(key_sizes) + (self.n_bins,), dtype=np.int32)

    def add(self, keys, values):
        """keys: one integer array per key (missing or out-of-range keys are skipped); values: the values."""
        values = np.asarray(values, dtype=np.float64)
        keys = [np.nan_to_num(np.asarray(k, dtype=np.float64), nan=-1).astype(np.int64) for k in keys]
        ok = np.isfinite(values)
        for k, size in zip(keys, self.counts.shape[:-1]):
            ok &= (k >= 0) & (k < size)
        b = np.clip(((values[ok] - self.lo) / self.width).astype(np.int64), 0, self.n_bins - 1)
        flat = np.ravel_multi_index(tuple(k[ok] for k in keys) + (b,), self.counts.shape)
        u, c = np.unique(flat, return_counts=True)
        self.counts.reshape(-1)[u] += c

    def median(self, min_n=1):
        """Median and number of values per key combination (NaN where fewer than min_n values)."""
        cum = self.counts.cumsum(axis=-1, dtype=np.int64)
        n = cum[..., -1]
        half = n / 2.0
        idx = np.minimum((cum < half[..., None]).sum(axis=-1), self.n_bins - 1)
        before = np.where(idx > 0, np.take_along_axis(cum, np.maximum(idx - 1, 0)[..., None], -1)[..., 0], 0)
        inbin = np.take_along_axis(self.counts, idx[..., None], -1)[..., 0].astype(np.int64)
        med = self.lo + self.width * (idx + np.where(inbin > 0, (half - before) / np.maximum(inbin, 1), 0.5))
        return np.where(n >= max(min_n, 1), med, np.nan), n


# ------------------------------------------------------------------ series and per-event measures
def series_all_days(ev, obs, cm, first_day, last_day):
    """D around each event (as indicators.event_series), keeping acquisitions on the recorded date, so that the
    date can be moved without reading the data again."""
    x = ev[["event", "pixel_id", "fire_date", "zone", "lc_year", "lc"]].merge(obs[["pixel_id", "date", "nbr"]], on="pixel_id")
    x["day"] = (x.date - x.fire_date).dt.days
    x = x[x.day.between(first_day, last_day)].merge(cm, on=["zone", "lc_year", "lc", "date"])
    x["D"] = (x.nbr - x.nbr_control).astype(np.float32)
    return x.sort_values(["event", "day"])[["event", "day", "D"]].reset_index(drop=True)


def largest_step(series, post_days):
    """Largest drop between consecutive clear acquisitions (at most post_days apart) of each event, and its position
    relative to the recorded date: 0 when the two acquisitions bracket it, otherwise the signed day of the nearer
    acquisition."""
    s = series.assign(a=series.groupby("event").day.shift(), drop=series.groupby("event").D.shift() - series.D)
    s = s[(s.day - s.a) <= post_days]
    best = s.loc[s.groupby("event")["drop"].idxmax()]
    offset = np.where((best.a < 0) & (best.day > 0), 0, np.where(best.day < 0, best.day, best.a))
    return pd.DataFrame({"LS_drop": best["drop"].to_numpy(), "LS_offset": offset}, index=best.event.to_numpy())


def largest_drop(series, tol, pre_days, post_days):
    """Largest drop of D between two consecutive clear acquisitions among the steps that may contain the fire (the
    step starts before t + tol and ends after t - tol), within the windows of the severity."""
    s = series.copy()
    g = s.groupby("event")
    s["day_post"], s["D_next"] = g.day.shift(-1), g.D.shift(-1)
    st = s[(s.day < tol) & (s.day_post > -tol) & (s.day >= -(pre_days + tol)) & (s.day_post <= post_days + tol)]
    st = st.assign(S=st.D - st.D_next)
    best = st.loc[st.groupby("event").S.idxmax()].set_index("event")
    return pd.DataFrame({"LD_S": best.S, "LD_day_pre": best.day, "LD_day_post": best.day_post})


def event_measures(ev, obs_masks, cms, t_main, cfg):
    """Per event (fires or pseudo-fires) of one strip: severity with the date tolerance used (S, D_pre, D_post,
    day_pre, day_post), the NBR on the pre-fire acquisition, the severity under every tolerance of TOLERANCES and
    every move of SHIFTS, under the other cloud masks, the largest drop and the largest step, and the change of
    every spectral index across the fire on the acquisitions of the severity.

    obs_masks / cms: observations (pixel_id, date, nbr) and control medians per cloud mask, the used one first;
    t_main: clear acquisitions of the used mask with every band (pixel_id, date and bands)."""
    pre, post, tol = cfg["pre_days"], cfg["post_days"], cfg["tol"]
    masks = list(obs_masks)
    main = masks[0]
    t_max = max(TOLERANCES)
    lo, hi = -(pre + t_max), post + t_max
    ser = series_all_days(ev, obs_masks[main], cms[main], min(lo, -STEP_WINDOW), max(hi, STEP_WINDOW))
    ser_nz = ser[ser.day != 0]
    out = pd.DataFrame(index=pd.Index(ev.event.to_numpy(), name="event"))

    for t in TOLERANCES:
        m = indicators.severity(ser_nz, pre, post, t)
        out[f"S_tol{t}"], out[f"day_pre_tol{t}"], out[f"day_post_tol{t}"] = m.S, m.day_pre, m.day_post
    m = indicators.severity(ser_nz, pre, post, tol)
    for c in ("S", "D_pre", "D_post", "day_pre", "day_post"):
        out[c] = m[c]
    for s in SHIFTS:
        sh = ser.assign(day=ser.day - s)
        m = indicators.severity(sh[sh.day != 0], pre, post, 0)
        out[f"S_shift{s:+d}"], out[f"day_post_shift{s:+d}"] = m.S, m.day_post
    for i, name in enumerate(masks[1:], start=1):
        sm = indicators.event_series(ev, obs_masks[name], cms[name], -(pre + tol), post + tol)
        out[f"S_mask{i}"] = indicators.severity(sm, pre, post, tol).S
    out = out.join(largest_drop(ser_nz, tol, pre, post))
    out = out.join(largest_step(ser_nz[ser_nz.day.between(-STEP_WINDOW, STEP_WINDOW)], post))

    # NBR and spectral indices on the pre- and post-fire acquisitions of the severity
    e = ev.set_index("event")
    date_pre = e.fire_date.reindex(out.index) + pd.to_timedelta(out.day_pre, unit="D")
    date_post = e.fire_date.reindex(out.index) + pd.to_timedelta(out.day_post, unit="D")
    pix = e.pixel_id.reindex(out.index)
    ind = pd.concat([t_main[["pixel_id", "date"]], spectral.indices(t_main)], axis=1)
    ind = ind.drop_duplicates(["pixel_id", "date"]).set_index(["pixel_id", "date"])
    v_pre = ind.reindex(pd.MultiIndex.from_arrays([pix, date_pre])).to_numpy()
    v_post = ind.reindex(pd.MultiIndex.from_arrays([pix, date_post])).to_numpy()
    d_si = pd.DataFrame(v_pre - v_post, index=out.index, columns=[f"dSI_{c}" for c in ind.columns])
    out = out.join(d_si.replace([np.inf, -np.inf], np.nan))
    nbr_at = obs_masks[main].drop_duplicates(["pixel_id", "date"]).set_index(["pixel_id", "date"]).nbr
    out["nbr_pre"] = nbr_at.reindex(pd.MultiIndex.from_arrays([pix, date_pre])).to_numpy()
    return out.astype(np.float32)


def pixel_measures(first, ev_all, obs, cm, cfg):
    """Per burned pixel, from its first fire over the whole series: severity of the first fire, the deficit at the
    end (end state of config and the median of the last 365 days), the time to return counted after the last fire
    and, for comparison, the first return when later fires are ignored."""
    pre, post, tol, end = cfg["pre_days"], cfg["post_days"], cfg["tol"], cfg["end"]
    series_first = indicators.event_series(first, obs, cm, -(pre + tol))
    pix = indicators.severity(series_first, pre, post, tol).reindex(first.event)
    end_day = (end - first.set_index("event").fire_date).dt.days
    pix["deficit"] = indicators.deficit_at_end(series_first, pix, end_day, cfg["end_window_days"])
    pix["deficit_365"] = indicators.deficit_at_end(series_first, pix, end_day, 365)
    last_fire = first.pixel_id.map(ev_all.groupby("pixel_id").fire_date.max())
    last_fire_day = pd.Series(((last_fire - first.fire_date).dt.days).to_numpy(), index=first.event.to_numpy())
    pix["T_return"] = indicators.time_to_baseline(series_first, pix, cfg["n_consecutive"], tol, last_fire_day)
    pix["T_return_first_only"] = indicators.time_to_baseline(series_first, pix, cfg["n_consecutive"], tol)
    pix["years_to_end"] = end_day.reindex(pix.index) / 365.25
    return pix, series_first


# ------------------------------------------------------------------ one strip
def strip_analysis(t, fires, pseudo, picks, masks, cms, cfg, hists, keys):
    """Every result of notebook 03 sections 3-8 for the pixels of one strip.

    t: every row of the strip's export (all years); fires: events of its burned pixels (indicators.fire_events and
    add_strata, global event numbers); pseudo: pseudo-fires on its unburned pixels (same event numbers as their
    fires); picks: pixel ids whose series are kept (section 4.1); masks: name -> rule on t (the used one first);
    cms: control medians per mask; hists: Hist objects updated in place; keys: index maps (lc, cohort, date).
    Returns per-event measures of fires and pseudo-fires, per-pixel measures, the series of the picked pixels and
    the clear acquisition days within 30 days of every fire."""
    start = cfg["start"]
    b = t[spectral.BANDS].to_numpy()
    valid = (b > 0).all(axis=1) & (b <= spectral.MAX_REFLECTANCE).all(axis=1)
    nbr = spectral.nbr(t)
    obs_masks = {}
    for name, rule in masks.items():
        keep = valid & rule(t).to_numpy()
        obs_masks[name] = pd.DataFrame({"pixel_id": t.pixel_id.to_numpy()[keep], "date": t.date.to_numpy()[keep],
                                        "nbr": np.asarray(nbr)[keep]})
    main = list(masks)[0]
    keep_main = valid & masks[main](t).to_numpy()
    t_main = t.loc[keep_main, ["pixel_id", "date"] + spectral.BANDS].reset_index(drop=True)
    obs, cm = obs_masks[main], cms[main]

    m_f = event_measures(fires, obs_masks, cms, t_main, cfg).assign(group="fire")
    m_p = event_measures(pseudo, obs_masks, cms, t_main, cfg).assign(group="pseudo")

    # Burned pixels: first-fire measures (first fires after DATE_START + PRE_DAYS, keys["first_events"]), and D on
    # every acquisition in the stratum of the first fire
    first = fires[fires.event.isin(keys["first_events"])]
    pix, _ = pixel_measures(first, fires, obs, cm, cfg)
    f1 = fires[fires.k == 1]
    xb = (obs[obs.pixel_id.isin(f1.pixel_id)].merge(f1[["pixel_id", "zone", "lc_year", "lc", "fire_date"]], on="pixel_id")
          .merge(cm, on=["zone", "lc_year", "lc", "date"]))
    xb["D"] = xb.nbr - xb.nbr_control
    lc_i, date_i = keys["lc"], keys["date"]
    hists["cohort_nbr"].add([xb.lc.map(lc_i), xb.fire_date.dt.year - keys["cohort0"], xb.date.map(date_i)], xb.nbr)
    hists["cohort_D"].add([xb.lc.map(lc_i), xb.fire_date.dt.year - keys["cohort0"], xb.date.map(date_i)], xb.D)

    # Residual season: burned pixels at least one year after their most recent fire (section 3.1)
    ft = fires[["pixel_id", "fire_date"]].sort_values("fire_date")
    xs = pd.merge_asof(xb[["pixel_id", "date", "lc", "D"]].sort_values("date"), ft.rename(columns={"fire_date": "recent"}),
                       left_on="date", right_on="recent", by="pixel_id", direction="backward")
    xs = xs[(xs.date - xs.recent).dt.days >= 365]
    hists["season"].add([xs.lc.map(lc_i), xs.date.dt.month - 1], xs.D)

    # Average course around the first fire, for the fires and their pseudo-fires (section 4.2)
    for name, events_ in (("course_fire", first), ("course_pseudo", pseudo[pseudo.event.isin(keys["first_events"])])):
        s = indicators.event_series(events_, obs, cm, -365).merge(events_[["event", "lc"]], on="event")
        hists[name].add([s.lc.map(lc_i), (s.day // keys["course_bin"]) - keys["course_bin0"]], s.D)

    examples = obs[obs.pixel_id.isin(picks)]
    around = (fires[["event", "pixel_id", "fire_date"]].merge(obs[["pixel_id", "date"]], on="pixel_id")
              .assign(day=lambda d: (d.date - d.fire_date).dt.days))
    around = around.loc[around.day.between(-30, 30), ["event", "date"]]
    return pd.concat([m_f, m_p]), pix, examples, around
