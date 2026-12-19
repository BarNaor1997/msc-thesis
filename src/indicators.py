"""Fire events, unburned controls and the indicators computed on the control-normalized NBR.

D(t) = NBR of the pixel - median NBR of the controls (pixels not burned up to the date) of the same zone and
land-cover class on the same date. Season and inter-annual weather, which the controls share, are removed. Severity is
measured for every fire; recovery and persistence are measured for each pixel from its last fire, against the level
before its first fire (notebook 05, src/dataset.py).
"""
import numpy as np
import pandas as pd


def fire_events(events):
    """One row per (pixel, fire date) with the order of the fire on the pixel and the previous and next fire date."""
    ev = events.assign(fire_date=pd.to_datetime(events["fire_date"])).sort_values(["pixel_id", "fire_date"])
    ev = ev.drop_duplicates(["pixel_id", "fire_date"])[["pixel_id", "global_id", "fire_date"]].reset_index(drop=True)
    g = ev.groupby("pixel_id").fire_date
    ev["k"] = g.cumcount() + 1
    ev["prev_fire"] = g.shift(1)
    ev["next_fire"] = g.shift(-1)
    ev["event"] = np.arange(len(ev))
    return ev


def landcover_year(year, lc_years):
    """Year of the land-cover map assigned to a calendar year: the map of that year, within the years of the product
    (years before the first map take the first map, years after the last map the last one)."""
    return np.clip(np.asarray(year), lc_years[0], lc_years[-1])


def add_strata(ev, sample, lc_years):
    """Control stratum of each event (fire or pseudo-fire): the zone of the pixel and its land-cover class in the map
    of the calendar year of the event (landcover_year). The stratum is fixed for every D of the event."""
    s = sample.set_index("pixel_id")
    ev = ev.copy()
    ev["zone"] = s["zone"].reindex(ev.pixel_id).to_numpy()
    ev["lc_year"] = landcover_year(ev.fire_date.dt.year, lc_years)
    table = s[[f"lc_{y}" for y in lc_years]].reindex(ev.pixel_id).to_numpy()
    ev["lc"] = table[np.arange(len(ev)), ev.lc_year.to_numpy() - lc_years[0]].astype(int)
    return ev


def control_members(sample, strata, cap=None, rng=None):
    """Unburned pixels of each stratum (zone, land-cover year, class) present in strata; at most cap per stratum."""
    u = sample[sample.burned == 0]
    out = []
    for z, y, c in strata[["zone", "lc_year", "lc"]].drop_duplicates().itertuples(index=False):
        ids = u.loc[(u.zone == z) & (u[f"lc_{y}"] == c), "pixel_id"].to_numpy()
        if cap is not None and len(ids) > cap:
            ids = rng.choice(ids, cap, replace=False)
        out.append(pd.DataFrame({"pixel_id": ids, "zone": z, "lc_year": y, "lc": c}))
    return pd.concat(out, ignore_index=True)


def control_median(obs, members, min_obs):
    """Median NBR of the controls of each stratum on each date (nbr_control) and the number of clear controls it
    rests on (n_controls); dates with fewer than min_obs clear controls are left out."""
    cm = (obs[["pixel_id", "date", "nbr"]].merge(members, on="pixel_id")
          .groupby(["zone", "lc_year", "lc", "date"]).nbr.agg(["median", "size"]).reset_index())
    cm = cm.rename(columns={"median": "nbr_control", "size": "n_controls"})
    return cm[cm.n_controls >= min_obs]


def event_series(ev, obs, cm, first_day, last_day=None):
    """D around each event: one row per (event, clear acquisition) with the day relative to the fire, the NBR of the
    pixel and D, from first_day to last_day (to the end of the series if None). D uses the controls of the stratum of
    the event (zone, land cover in the map of the year of the fire; add_strata) on every date. Acquisitions on the
    fire date itself are excluded (the fire may start after the overpass)."""
    x = ev[["event", "pixel_id", "fire_date", "zone", "lc_year", "lc"]].merge(obs[["pixel_id", "date", "nbr"]], on="pixel_id")
    x["day"] = (x.date - x.fire_date).dt.days
    keep = (x.day >= first_day) & (x.day != 0)
    if last_day is not None:
        keep &= x.day <= last_day
    x = x[keep].merge(cm[["zone", "lc_year", "lc", "date", "nbr_control"]], on=["zone", "lc_year", "lc", "date"])
    x["D"] = (x.nbr - x.nbr_control).astype(np.float32)
    return x.sort_values(["event", "day"])[["event", "day", "nbr", "D"]].reset_index(drop=True)


def severity(series, pre_days, post_days, tolerance_days=0):
    """Per event: D on the last clear acquisition before the fire (within pre_days) and on the first clear acquisition
    after it (within post_days), the days of these acquisitions, and the drop S = D_pre - D_post. Acquisitions within
    tolerance_days of the recorded fire date are not used, so that the two acquisitions bracket the fire when the
    recorded date is off by up to that many days; both windows start at the edge of the tolerance and keep their
    length."""
    pre = series[series.day.between(-(pre_days + tolerance_days), -tolerance_days - 1)].groupby("event").last()
    post = series[series.day.between(tolerance_days + 1, post_days + tolerance_days)].groupby("event").first()
    m = pd.DataFrame({"D_pre": pre.D, "day_pre": pre.day, "D_post": post.D, "day_post": post.day})
    m["S"] = m.D_pre - m.D_post
    if "nbr" in series:
        m["dNBR"] = pre.nbr - post.nbr      # the same two acquisitions without the controls
    return m


def severity_variants(series, pre_days_short, n_median, pre_days, post_days, tolerance_days=0):
    """Two variants of the severity for the sensitivity analysis, per event, with the post-fire acquisition of
    `severity`: S_pre<pre_days_short>, the pre-fire acquisition taken within pre_days_short days instead of pre_days;
    S_med<n_median>, the pre-fire level taken as the median D of the last n_median clear acquisitions within pre_days
    (fewer when fewer exist; their number in n_pre_median)."""
    tol = tolerance_days
    post = series[series.day.between(tol + 1, post_days + tol)].groupby("event").D.first()
    short = series[series.day.between(-(pre_days_short + tol), -tol - 1)].groupby("event").D.last()
    window = series[series.day.between(-(pre_days + tol), -tol - 1)]
    last_n = window.groupby("event").tail(n_median).groupby("event").D
    return pd.DataFrame({f"S_pre{pre_days_short}": short - post, f"S_med{n_median}": last_n.median() - post,
                         "n_pre_median": last_n.size()})


def recovery_at(series, last_day, horizons_days, window_days, min_obs, series_end_day):
    """Recovery level of every event at each horizon after the last fire: the median D over the clear acquisitions
    within window_days of last_day + horizon, with their number and whether the target is defined (the window ends
    before the end of the series and holds at least min_obs acquisitions). Days count from the event of `series`;
    last_day and series_end_day are Series indexed by event. Returns {horizon: DataFrame(level, n, window_end,
    defined)}. No recorded fire falls after the last fire, so no window holds a fire."""
    s = series.join(last_day.rename("last_day"), on="event")
    out = {}
    for h in horizons_days:
        centre = s.last_day + h
        w = s[(s.day >= centre - window_days) & (s.day <= centre + window_days)].groupby("event").D
        m = pd.DataFrame({"level": w.median(), "n": w.size()}).reindex(last_day.index)
        m["n"] = m.n.fillna(0).astype(int)
        m["window_end"] = last_day + h + window_days
        m["defined"] = (m.window_end <= series_end_day.reindex(m.index)) & (m.n >= min_obs)
        m.loc[~m.defined, "level"] = np.nan
        out[h] = m
    return out


def return_day(pixel, day, shortfall, band, start_day, cut_day, n_consecutive, max_gap_days):
    """First day of the first run of n_consecutive clear acquisitions with shortfall <= band, per pixel.

    Rows are acquisitions (pixel: integer index of the pixel, 0 ... n_pixels - 1; day; shortfall = D_ref - D; band:
    the tolerance of the row). Only acquisitions after start_day[pixel] and before cut_day[pixel] count. A run is
    broken by an acquisition outside the band and by a gap of more than max_gap_days (None: no limit) between two
    acquisitions. Returns an array of n_pixels days, NaN where the pixel does not return (right-censored)."""
    pixel = np.asarray(pixel, dtype=np.int64)
    n_pixels = len(start_day)
    day = np.asarray(day, dtype=np.int64)
    keep = (day > np.asarray(start_day)[pixel]) & (day < np.asarray(cut_day)[pixel]) & np.isfinite(shortfall)
    order = np.lexsort((day[keep], pixel[keep]))
    p, d = pixel[keep][order], day[keep][order]
    ok = (np.asarray(shortfall, dtype=np.float64)[keep] <= np.broadcast_to(band, keep.shape)[keep])[order]
    out = np.full(n_pixels, np.nan)
    if len(p) == 0:
        return out
    new = np.ones(len(p), dtype=bool)
    new[1:] = (p[1:] != p[:-1]) | (ok[1:] != ok[:-1])
    if max_gap_days is not None:
        new[1:] |= (d[1:] - d[:-1]) > max_gap_days
    first = np.flatnonzero(new)
    length = np.diff(np.r_[first, len(p)])
    good = ok[first] & (length >= n_consecutive)
    if good.any():
        rp, rd = p[first[good]], d[first[good]]
        # runs are in time order within a pixel, so the first good run of a pixel is its earliest
        u, idx = np.unique(rp, return_index=True)
        out[u] = rd[idx]
    return out


def recovery_to_end(series, measures, end_day, end_window_days=None):
    """Per event: share of the drop regained at the end of the series, (D_end - D_post) / S. D_end is D on the last
    clear acquisition, or the median of D over the last end_window_days days of the series. end_day holds, for each
    event, the day of the end of the series relative to the fire."""
    s = series[series.day > 0].join(end_day.rename("end_day"), on="event")
    if end_window_days is None:
        d_end = s.groupby("event").D.last()
    else:
        d_end = s[s.day > s.end_day - end_window_days].groupby("event").D.median()
    return (d_end.reindex(measures.index) - measures.D_post) / measures.S


def deficit_at_end(series, measures, end_day, end_window_days=None):
    """Per event: D on the last clear acquisition before the fire minus D at the end of the series (the last clear
    acquisition, or the median of D over the last end_window_days days). Positive: the pixel is still below its
    pre-fire level relative to the controls; zero: back at that level; negative: above it. end_day holds, for each
    event, the day of the end of the series relative to the fire."""
    s = series[series.day > 0].join(end_day.rename("end_day"), on="event")
    if end_window_days is None:
        d_end = s.groupby("event").D.last()
    else:
        d_end = s[s.day > s.end_day - end_window_days].groupby("event").D.median()
    return measures.D_pre - d_end.reindex(measures.index)


def time_to_baseline(series, measures, n_consecutive, tolerance_days=0, last_fire_day=None):
    """Per pixel, counted from its first fire: days to the first of n_consecutive clear acquisitions in a row at or above the
    level before the first fire (D >= D_pre). A return counts only after the last fire on the pixel (last_fire_day:
    day of the last fire relative to the first, per event; None = the first fire only), so every later fire extends
    the time. NaN (censored) if the pixel does not return before the end of the series. Acquisitions within
    tolerance_days after a recorded fire date are not used, as they may precede the fire."""
    start = pd.Series(0, index=measures.index) if last_fire_day is None else last_fire_day.reindex(measures.index).fillna(0)
    s = series.merge(measures[["D_pre"]], left_on="event", right_index=True).join(start.rename("start"), on="event")
    s = s[s.day > s.start + tolerance_days]
    s["ok"] = s.D >= s.D_pre
    s["run"] = (s.ok != s.groupby("event").ok.shift()).cumsum()
    runs = s[s.ok].groupby(["event", "run"]).agg(first_day=("day", "first"), n=("day", "size")).reset_index()
    return runs[runs.n >= n_consecutive].groupby("event").first_day.min().reindex(measures.index)


def persistence_from_last_fire(series, measures, n_consecutive, tolerance_days, last_fire_day):
    """Per pixel: days from its last fire to the first of n_consecutive clear acquisitions in a row at or above the
    level before its first fire (D >= D_pre). Days of `series` and last_fire_day count from the first fire; NaN
    (censored) if the pixel does not return before the end of the series."""
    start = last_fire_day.reindex(measures.index).fillna(0)
    return time_to_baseline(series, measures, n_consecutive, tolerance_days, last_fire_day) - start
