"""Model inputs and indicator quantities for every pixel of the sample (notebook 05).

Clear acquisitions are those with a cloud score of at least CLEAR_THRESHOLD and physical reflectance (read_clear); no
other filter is applied. They serve the controls, the indicators and the inputs.

Every pixel gets its whole series of kept acquisitions from DATE_START to DATE_END, with the input channels, the NBR,
D on the controls of the date (zone, land cover in the map of the year of the date; for the detection baselines) and
D on the controls of the stratum of its first fire, or of its pseudo-date for an unburned pixel (for recovery and
persistence). The model input of a sample is a part of this series, chosen when the sample is formed (src/dataset.py).

Control strata (indicators.add_strata): zone and land-cover class in the map of the calendar year of the event (2017:
the 2018 map, the first of the product). Severity of every fire uses the stratum of that fire; recovery and
persistence use the stratum of the first fire (pseudo-date for an unburned pixel), fixed over the whole series. The
annual maps are built from imagery of the whole year, so the class of the fire year may include observations after
the fire: the strata are not an independent pre-fire classification.

Every fire gets:
    t_post   the first clear acquisition after fire date + DATE_TOLERANCE_DAYS: the detection step and the
             prediction point (the regression samples of the models end at t_post of the last fire);
    severity S = D_pre - D_post (indicators.severity), the same change without the controls (dNBR, the baseline of
             the severity head) and the two variants of the sensitivity analysis.

Every burned pixel gets, from its last fire, the recovery level at 12 and 24 months against the level before its
first fire (and, for the sensitivity analysis, against the level before its last fire); persistence depends on the
tolerance fitted on the training pixels of each evaluation cell and is formed in src/dataset.py from the stored series.
Unburned pixels get a pseudo-date (the last-fire date of a burned pixel of the same stratum, drawn at random), which
sets their role in the temporal split, and the D level before it, from which the tolerance of persistence is measured.
"""
import numpy as np
import pandas as pd

import indicators
import spectral


def lc_year_for(year, lc_years):
    """Year of the land-cover map assigned to a calendar year (indicators.landcover_year)."""
    return indicators.landcover_year(year, lc_years)


# ------------------------------------------------------------------ pseudo-dates of unburned pixels
def pseudo_dates(sample, events, rng):
    """For every unburned pixel, the last-fire date of a burned pixel of the same stratum (zone, first-fire year,
    land cover before the fire), drawn at random. Returns a Series indexed by pixel_id."""
    last_fire = pd.to_datetime(events.fire_date).groupby(events.pixel_id).max()
    keys = ["zone", "first_fire_year", "lc_ref"]
    burned = sample.loc[sample.burned == 1, ["pixel_id"] + keys].assign(last_fire=lambda d: d.pixel_id.map(last_fire))
    pools = burned.dropna(subset=["last_fire"]).groupby(keys).last_fire.apply(lambda s: s.to_numpy())
    out = {}
    for key, g in sample[sample.burned == 0].groupby(keys):
        if key in pools.index:
            out.update(zip(g.pixel_id, rng.choice(pools.loc[key], len(g))))
    return pd.Series(out, name="pseudo_date", dtype="datetime64[ns]")


# ------------------------------------------------------------------ reading one export file
def read_clear(path, threshold, spike_level=None, spike_max_gap_days=None, columns_extra=(), count_thresholds=(),
               drop_spikes=True):
    """Clear acquisitions of one export file: pixel_id, date, NBR and the requested extra columns.

    An acquisition is clear when its cloud score is at least `threshold` and every band holds a physical value
    (spectral.clear_mask). With spike_level set, single-acquisition NBR spikes among the clear acquisitions
    (spectral.single_spikes) are left out (drop_spikes) or flagged in a column `spike`; one export file holds one year
    of a strip, so the first and last acquisition of a pixel in the year are not tested.
    Returns (observations, the clear rows with every band, aligned with the observations, counts): counts holds the
    acquisitions with physical values ("physical"), those at or above each of count_thresholds ("cs>=x"), the clear
    ones ("clear"), the spikes ("spikes") and the acquisitions kept ("kept")."""
    t = pd.read_parquet(path, columns=["pixel_id", "date", "cs_cdf"] + spectral.BANDS)
    t["date"] = t.date.astype("datetime64[ns]")
    physical = spectral.clear_mask(t, -np.inf)
    counts = {"physical": int(physical.sum())}
    for x in count_thresholds:
        counts[f"cs>={x:.2f}"] = int((physical & (t.cs_cdf >= x).to_numpy()).sum())
    t = t[spectral.clear_mask(t, threshold)].reset_index(drop=True)
    counts["clear"] = len(t)
    v = spectral.nbr(t)
    spike = np.zeros(len(t), dtype=bool)
    if spike_level is not None:
        spike = spectral.single_spikes(t.pixel_id.to_numpy(), t.date.to_numpy(), v, spike_level, spike_max_gap_days)
    counts["spikes"] = int(spike.sum())
    if drop_spikes:
        t, v, spike = t[~spike].reset_index(drop=True), v[~spike], spike[~spike]
    counts["kept"] = int((~spike).sum())
    out = pd.DataFrame({"pixel_id": t.pixel_id.to_numpy(), "date": t.date.to_numpy(), "nbr": v})
    if not drop_spikes:
        out["spike"] = spike
    for c in columns_extra:
        out[c] = t[c].to_numpy()
    return out, t, counts


# ------------------------------------------------------------------ controls
def control_observations(obs, first_fire, tol_days):
    """Rows of `obs` (pixel_id, date, ...) that are controls: acquisitions of pixels not burned up to their date by
    the KKL records. A pixel absent from first_fire (Series of first-fire dates indexed by pixel_id) never burned;
    a burned pixel is a control on the dates more than tol_days before its first fire."""
    first = pd.to_datetime(obs.pixel_id.map(first_fire))
    keep = first.isna() | (obs.date < first - pd.Timedelta(days=tol_days))
    return obs[keep.to_numpy()]


def control_medians(obs_controls, sample, lc_years, min_obs):
    """Median NBR of the clear controls per (zone, land-cover year, class, date), from the control acquisitions
    (pixel_id, date, nbr; control_observations). Strata with fewer than min_obs clear controls on a date are left
    out."""
    s = sample.set_index("pixel_id")
    zone = s.zone.reindex(obs_controls.pixel_id).to_numpy()
    parts = []
    for y in lc_years:
        lc = s[f"lc_{y}"].reindex(obs_controls.pixel_id).to_numpy()
        g = (pd.DataFrame({"zone": zone, "lc": lc, "date": obs_controls.date.to_numpy(),
                           "nbr": obs_controls.nbr.to_numpy()})
             .groupby(["zone", "lc", "date"]).nbr.agg(["median", "size"]).reset_index())
        parts.append(g.assign(lc_year=y))
    cm = pd.concat(parts, ignore_index=True).rename(columns={"median": "nbr_control", "size": "n_controls"})
    return cm.loc[cm.n_controls >= min_obs, ["zone", "lc_year", "lc", "date", "nbr_control", "n_controls"]]


def d_on_strata(obs, strata, cm):
    """D of every row of obs (pixel_id, date, nbr) on the controls of the stratum given per row (columns zone,
    lc_year, lc of `strata`, aligned with obs); NaN where the stratum has no control median on the date."""
    key = pd.DataFrame({"zone": strata.zone.to_numpy(), "lc_year": strata.lc_year.to_numpy(),
                        "lc": strata.lc.to_numpy(), "date": obs.date.to_numpy()})
    m = key.merge(cm[["zone", "lc_year", "lc", "date", "nbr_control"]], on=["zone", "lc_year", "lc", "date"],
                  how="left")
    return (obs.nbr.to_numpy(np.float64) - m.nbr_control.to_numpy(np.float64)).astype(np.float32)


def date_strata(obs, sample, lc_years):
    """Stratum of every acquisition on its own date: the zone of the pixel and its land cover in the map of the
    calendar year of the acquisition."""
    s = sample.set_index("pixel_id")
    lc_year = lc_year_for(obs.date.dt.year.to_numpy(), lc_years)
    table = s[[f"lc_{y}" for y in lc_years]].reindex(obs.pixel_id).to_numpy()
    return pd.DataFrame({"zone": s.zone.reindex(obs.pixel_id).to_numpy(), "lc_year": lc_year,
                         "lc": table[np.arange(len(obs)), lc_year - lc_years[0]]})


# ------------------------------------------------------------------ one strip
def _first_after(queries, obs, column, strictly=False):
    """For every row of queries (pixel_id, `column`), the date of the first acquisition of obs of the same pixel at or
    after (strictly after) that date; NaT if none. Aligned with queries."""
    q = queries[["pixel_id", column]].reset_index(drop=True).assign(row=lambda d: np.arange(len(d)))
    q = q.dropna(subset=[column]).sort_values(column)
    o = obs[["pixel_id", "date"]].rename(columns={"date": "found"}).sort_values("found")
    m = pd.merge_asof(q, o, left_on=column, right_on="found", by="pixel_id", direction="forward",
                      allow_exact_matches=not strictly)
    return m.set_index("row").found.reindex(np.arange(len(queries))).to_numpy()


def strip_inputs(t_clear, obs, sample_strip, events_strip, pseudo, cm, features, cfg):
    """Series, pixel table and fire table of the pixels of one strip.

    t_clear: clear acquisitions with every band, rows aligned with obs; obs: pixel_id, date, nbr (read_clear).
    features: names of the input channels. cfg: dict with start, end (Timestamps), tol, pre_days, post_days,
    lc_years, horizons_months, recovery_window_days, recovery_min_obs, and optionally log_channels and clip
    (feature_table), severity_pre_days_short and severity_median_n (severity variants).
    Returns (pixels, fires, series): series is a dict of arrays over the clear acquisitions sorted by pixel and day
    (pixel, day, features, nbr, d_date, d_event)."""
    start, end, tol = cfg["start"], cfg["end"], cfg["tol"]
    obs = obs.assign(date=obs.date.astype("datetime64[ns]"))
    inside = ((obs.date >= start) & (obs.date <= end) & obs.pixel_id.isin(sample_strip.pixel_id)).to_numpy()
    obs, t_clear = obs[inside].reset_index(drop=True), t_clear[inside].reset_index(drop=True)
    ok, t_ok = obs, t_clear
    ok["day"] = (ok.date - start).dt.days.astype(np.int32)

    # Fires of the burned pixels and pseudo-fires of the unburned pixels of the strip
    ev = indicators.add_strata(indicators.fire_events(events_strip), sample_strip, cfg["lc_years"])
    ev["fire_date"] = ev.fire_date.astype("datetime64[ns]")
    ps = pseudo.reindex(sample_strip.loc[sample_strip.burned == 0, "pixel_id"]).dropna()
    pe = pd.DataFrame({"pixel_id": ps.index.to_numpy(), "global_id": -1, "fire_date": ps.to_numpy()})
    pe = indicators.add_strata(indicators.fire_events(pe), sample_strip, cfg["lc_years"])
    pe["fire_date"] = pe.fire_date.astype("datetime64[ns]")

    # Detection step and prediction point: the first clear acquisition after fire date + tol
    ev["after"] = ev.fire_date + pd.Timedelta(days=tol + 1)
    ev["t_post_date"] = _first_after(ev, ok, "after")

    # Severity of every fire and pseudo-fire, its baseline without the controls and the two variants
    window = (-(cfg["pre_days"] + tol), cfg["post_days"] + tol)
    series_ev = indicators.event_series(ev, ok, cm, *window)
    sev = indicators.severity(series_ev, cfg["pre_days"], cfg["post_days"], tol)
    short_days, n_median = cfg.get("severity_pre_days_short", 30), cfg.get("severity_median_n", 3)
    var = indicators.severity_variants(series_ev, short_days, n_median, cfg["pre_days"], cfg["post_days"], tol)
    sev_p = indicators.severity(indicators.event_series(pe, ok, cm, *window), cfg["pre_days"], cfg["post_days"], tol)
    ev = ev.join(sev[["D_pre", "D_post", "S", "dNBR", "day_pre", "day_post"]], on="event").join(var, on="event")
    pe = pe.join(sev_p[["D_pre", "S"]].rename(columns={"D_pre": "D_pre_pseudo", "S": "S_pseudo"}), on="event")

    # Burned pixels: first and last fire, and recovery from the last fire against the level before the first fire
    first = ev[ev.k == 1].set_index("event")
    last = ev.loc[ev.groupby("pixel_id").fire_date.idxmax()].set_index("pixel_id")
    series_first = indicators.event_series(first.reset_index(), ok, cm, -(cfg["pre_days"] + tol))
    last_rel = (first.pixel_id.map(last.fire_date) - first.fire_date).dt.days
    end_rel = (end - first.fire_date).dt.days
    horizons = {h: 365 * h // 12 for h in cfg["horizons_months"]}
    rec = indicators.recovery_at(series_first, last_rel, list(horizons.values()), cfg["recovery_window_days"],
                                 cfg["recovery_min_obs"], end_rel)
    last_ev = ev.loc[ev.groupby("pixel_id").fire_date.idxmax()].set_index("event")
    series_last = indicators.event_series(last_ev.reset_index(), ok, cm, 1)
    rec_last = indicators.recovery_at(series_last, pd.Series(0, index=last_ev.index), list(horizons.values()),
                                      cfg["recovery_window_days"], cfg["recovery_min_obs"],
                                      (end - last_ev.fire_date).dt.days)

    pix_b = first[["pixel_id", "fire_date", "lc", "D_pre", "D_post", "S"]].rename(
        columns={"fire_date": "first_fire", "lc": "lc_first_fire", "D_pre": "D_pre1", "D_post": "D_post1", "S": "S1"})
    for h, d in horizons.items():
        r = rec[d]
        pix_b[f"recovery_{h}m"] = (r.level - pix_b.D_pre1).astype(np.float32)
        pix_b[f"recovery_{h}m_n"] = r.n.astype(np.int16)
        pix_b[f"recovery_{h}m_window_end"] = pix_b.first_fire + pd.to_timedelta(r.window_end, unit="D")
    pix_b["nbr_pre"] = pre_fire_nbr(first.reset_index(), ok, cm, cfg["pre_days"], tol).reindex(pix_b.index)
    pix_b = pix_b.set_index("pixel_id")
    lb = last.rename(columns={"fire_date": "last_fire", "lc": "lc_last", "D_pre": "D_pre_last",
                              "D_post": "D_post_last", "S": "S_last", "t_post_date": "t_post_last"})
    pix_b = pix_b.join(lb[["last_fire", "lc_last", "D_pre_last", "D_post_last", "S_last", "t_post_last"]])
    for h, d in horizons.items():
        level_last = rec_last[d].level.rename(index=last_ev.pixel_id)
        pix_b[f"recovery_{h}m_prelast"] = (level_last.reindex(pix_b.index) - pix_b.D_pre_last).astype(np.float32)

    # Pixel table
    pixels = sample_strip.set_index("pixel_id")[["burned", "lc_ref", "lc_year", "zone", "split_zone", "split_block",
                                                 "first_fire_year", "dist_to_edge_m"]].copy()
    pu = pe.set_index("pixel_id")
    pixels["cut_date"] = pd.concat([last.fire_date, pu.fire_date]).reindex(pixels.index)
    pixels["n_fires"] = ev.groupby("pixel_id").size().reindex(pixels.index).fillna(0).astype(np.int16)
    for c in ("D_pre_pseudo", "S_pseudo"):
        pixels[c] = pu[c].reindex(pixels.index)
    pixels["lc_pseudo"] = pu.lc.reindex(pixels.index)
    pixels["pseudo_date"] = pu.fire_date.reindex(pixels.index)
    pixels["n_obs"] = ok.groupby("pixel_id").size().reindex(pixels.index).fillna(0).astype(np.int32)
    pixels = pixels.join(pix_b)

    # Series of the clear acquisitions with the channels, the NBR and the two D
    order = np.lexsort((ok.day.to_numpy(), ok.pixel_id.to_numpy()))
    ok, t_ok = ok.iloc[order].reset_index(drop=True), t_ok.iloc[order].reset_index(drop=True)
    d_date = d_on_strata(ok, date_strata(ok, sample_strip, cfg["lc_years"]), cm)
    ref = pd.concat([first.set_index("pixel_id")[["zone", "lc_year", "lc"]], pu[["zone", "lc_year", "lc"]]])
    d_event = d_on_strata(ok, ref.reindex(ok.pixel_id), cm)
    feats = feature_table(t_ok, features, cfg.get("log_channels", ()), cfg.get("clip"))
    series = {"pixel": ok.pixel_id.to_numpy(np.int64), "day": ok.day.to_numpy(np.int16),
              "features": feats.to_numpy(np.float16), "nbr": ok.nbr.to_numpy(np.float16),
              "d_date": d_date.astype(np.float16), "d_event": d_event.astype(np.float16)}

    # Days since DATE_START of the dates of the pixel table
    days = lambda c: (pixels[c] - start).dt.days
    for c, name in (("first_fire", "first_fire_day"), ("last_fire", "last_fire_day"), ("t_post_last", "t_post_last_day"),
                    ("cut_date", "cut_day"), ("pseudo_date", "pseudo_day")):
        pixels[name] = days(c).astype("Int32")
    for h in horizons:
        pixels[f"recovery_{h}m_window_end_day"] = days(f"recovery_{h}m_window_end").astype("Int32")

    fires = ev[["pixel_id", "k", "fire_date", "t_post_date", "S", "D_pre", "D_post", "dNBR", "day_pre",
                "day_post", f"S_pre{short_days}", f"S_med{n_median}", "n_pre_median", "lc"]].copy()
    fires["day"] = (fires.fire_date - start).dt.days.astype(np.int32)
    fires["t_post_day"] = (fires.t_post_date - start).dt.days
    fires["severity_defined"] = fires.S.notna()
    return pixels.reset_index(), fires.drop(columns=["t_post_date"]), series


def pre_fire_nbr(first, obs, cm, pre_days, tol):
    """NBR of the pixel on the pre-fire acquisition of its first fire (the acquisition used for D_pre), per event."""
    x = first[["event", "pixel_id", "fire_date", "zone", "lc_year", "lc"]].merge(obs[["pixel_id", "date", "nbr"]],
                                                                                  on="pixel_id")
    x["day"] = (x.date - x.fire_date).dt.days
    x = x[x.day.between(-(pre_days + tol), -tol - 1)].merge(cm[["zone", "lc_year", "lc", "date"]],
                                                           on=["zone", "lc_year", "lc", "date"])
    return x.sort_values("day").groupby("event").nbr.last()


def feature_table(t_clear, features, log_channels=(), clip=None):
    """Input channels: bands as reflectance and the spectral indices, in the order of `features`; the channels in
    log_channels (non-negative indices with a heavy tail) are stored as log(1 + value), and a channel in clip
    ({name: (low, high)}, after the logarithm) is limited to that range (notebook 04b)."""
    bands = [f for f in features if f in spectral.BANDS]
    out = pd.DataFrame({b: t_clear[b].to_numpy(np.float32) * spectral.REFLECTANCE_SCALE for b in bands})
    idx = [f for f in features if f not in spectral.BANDS]
    if idx:
        ind = spectral.indices(t_clear)
        for f in idx:
            out[f] = ind[f].to_numpy()
    for f in log_channels:
        if f in out:
            out[f] = np.log1p(np.maximum(out[f].to_numpy(np.float64), 0.0))
    for f, (low, high) in (clip or {}).items():
        if f in out:
            out[f] = np.clip(out[f].to_numpy(np.float64), low, high)
    return out[features]


# ------------------------------------------------------------------ exclusions after every strip
def exclusions(pixels, rng, earliest_first_fire):
    """Pixels left out of the models, as a Series of reasons indexed by pixel_id.

    Burned pixels whose first fire leaves no pre-fire level (first fire before DATE_START + PRE_DAYS, or no clear
    acquisition within PRE_DAYS before it) have no recovery or persistence target; they are left out together with as
    many unburned pixels of the same stratum (zone, first-fire year, land cover), drawn at random, so that each
    stratum keeps its balance. Unburned pixels without a pseudo-date (no burned pixel in their stratum) have no role
    in the temporal split, and pixels without any kept acquisition have no input."""
    reason = pd.Series(pd.NA, index=pixels.pixel_id, dtype="object")
    b = pixels[pixels.burned == 1]
    early = b.first_fire < earliest_first_fire
    reason[b.loc[early, "pixel_id"]] = "first fire before the first possible pre-fire acquisition"
    reason[b.loc[~early & b.D_pre1.isna(), "pixel_id"]] = "no clear acquisition before the first fire"
    reason[pixels.loc[pixels.cut_date.isna(), "pixel_id"]] = "no fire date (unburned: no burned pixel in its stratum)"
    reason[pixels.loc[pixels.n_obs == 0, "pixel_id"]] = "no kept acquisition"
    keys = ["zone", "first_fire_year", "lc_ref"]
    dropped = pixels[pixels.burned.eq(1) & reason.reindex(pixels.pixel_id).notna().to_numpy()].groupby(keys).size()
    u = pixels[pixels.burned == 0]
    for key, n in dropped.items():
        cand = u.loc[(u[keys] == pd.Series(key, index=keys)).all(axis=1), "pixel_id"].to_numpy()
        cand = cand[reason.reindex(cand).isna().to_numpy()]
        if len(cand):
            reason[rng.choice(cand, min(n, len(cand)), replace=False)] = "matched to an excluded burned pixel"
    return reason
