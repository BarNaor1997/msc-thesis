"""Training data from the arrays of notebook 05: targets of an evaluation cell, the samples and the batch collation.

Arrays (data/processed/model_inputs, written by notebook 05):
    pixels.parquet     one row per pixel: offsets into the observation arrays, fire and pseudo-fire dates (days since
                       DATE_START), the recovery levels and the quantities of persistence, the exclusion reason
    fires.parquet      one row per fire of a burned pixel: fire day, detection day (t_post, also the prediction
                       point), severity and its baseline (dNBR)
    obs_day.npy        (n_obs,) int16, day since DATE_START of every clear acquisition
    obs_features.npy   (n_obs, n_features) float16, input channels (order in model_inputs.json)
    obs_nbr.npy        (n_obs,) float16, NBR of the pixel (detection baseline)
    obs_d_date.npy     (n_obs,) float16, D on the controls of the date (detection baseline)
    obs_d_event.npy    (n_obs,) float16, D on the controls of the stratum of the first fire or pseudo-date (persistence)
    controls/<cell>/   the columns of pixels.parquet and fires.parquet and the two D arrays that rest on the controls,
                       computed with the controls of the training pixels of that evaluation cell (cell_inputs); the
                       files at the top level use the controls of all pixels (exclusions and checks of notebook 05)
The acquisitions of a pixel are the rows offset ... offset + n_obs - 1, in time order: its whole series.

Samples. Every sample is a part of the series of one pixel from DATE_START to an end point; one model with a shared
encoder is trained on two kinds of samples:
    detection   end: a day drawn at random every epoch, independent of the labels, or the end of the series (in a
                share `full_share` of the draws); detection labels on the clear steps up to the end, regression heads
                off. Evaluation: the whole series, the same end for every pixel.
    regression  one sample per fire event of a burned pixel, ending at the prediction point of that event, its first
                clear acquisition after the fire date + DATE_TOLERANCE_DAYS (t_post). Severity of that event in every
                sample; recovery and persistence only in the sample of the last fire. Detection off.
Each grid step holds the last acquisition that falls in it; no value is filled.

Label end. In the temporal cell no training or validation label rests on an acquisition from TEMPORAL_CUT on: the
inputs and labels of those pixels end the day before it. Test pixels and every pixel of a spatial cell use the whole
series. Detection labels after KKL_RECORDS_END are unknown (fires were not recorded) and are left out.
"""
import numpy as np
import pandas as pd
import torch

import indicators

POOLED = -1                     # class label of the tolerance of every class pooled
ARRAYS = ("obs_day", "obs_features", "obs_nbr", "obs_d_date", "obs_d_event")


CONTROLS_SUBDIR = "controls"
CONTROL_ARRAYS = ("obs_d_date", "obs_d_event")


def control_columns(horizons_months, severity_pre_days_short, severity_median_n):
    """Columns of the pixel table and of the fire table of notebook 05 that rest on the control medians."""
    pixel = ["D_pre1", "D_post1", "S1", "nbr_pre", "D_pre_last", "D_post_last", "S_last", "D_pre_pseudo", "S_pseudo"]
    for h in horizons_months:
        pixel += [f"recovery_{h}m", f"recovery_{h}m_n", f"recovery_{h}m_prelast"]
    fire = ["S", "D_pre", "D_post", "dNBR", "day_pre", "day_post", f"S_pre{severity_pre_days_short}",
            f"S_med{severity_median_n}", "n_pre_median", "severity_defined"]
    return pixel, fire


def load_arrays(folder, mmap_mode="r"):
    """The observation arrays of notebook 05, as a dict of (memory-mapped) arrays."""
    return {name: np.load(folder / f"{name}.npy", mmap_mode=mmap_mode) for name in ARRAYS}


def cell_inputs(folder, cell, pixels, fires, arrays, array_folder=None, mmap_mode="r"):
    """Pixel table, fire table and arrays of one evaluation cell: the columns and the D arrays that rest on the
    controls are replaced by those computed with the controls of the training pixels of the cell
    (folder/controls/<cell>/; the D arrays are read from array_folder/controls/<cell>/ when given, e.g. a local
    copy). Rows keep the order of pixels and fires."""
    src = folder / CONTROLS_SUBDIR / cell
    pt = pd.read_parquet(src / "pixels.parquet")
    ft = pd.read_parquet(src / "fires.parquet")
    p = pixels.drop(columns=[c for c in pt.columns if c != "pixel_id" and c in pixels.columns])
    p = p.merge(pt, on="pixel_id", how="left", validate="one_to_one")
    f = fires.drop(columns=[c for c in ft.columns if c not in ("pixel_id", "k") and c in fires.columns])
    f = f.merge(ft, on=["pixel_id", "k"], how="left", validate="one_to_one")
    a_src = (array_folder or folder) / CONTROLS_SUBDIR / cell
    a = dict(arrays)
    for name in CONTROL_ARRAYS:
        a[name] = np.load(a_src / f"{name}.npy", mmap_mode=mmap_mode)
        if len(a[name]) != len(arrays["obs_day"]):
            raise ValueError(f"{name} of cell {cell} does not match the observation arrays: run notebook 05 again")
    return p, f, a


def rows_of(frame):
    """Row indices of the observations of the pixels of frame, and the position of each row's pixel in frame."""
    n = frame.n_obs.to_numpy(np.int64)
    pos = np.repeat(np.arange(len(frame)), n)
    first_row = frame.offset.to_numpy(np.int64) - (np.cumsum(n) - n)
    return first_row[pos] + np.arange(len(pos), dtype=np.int64), pos


# ------------------------------------------------------------------ label end of each pixel in a cell
def label_end_day(roles, temporal, cut_day, series_end_day):
    """Last day whose acquisitions a pixel's input and labels may use: the day before the temporal cut for the
    training and validation pixels of the temporal cell, the end of the series otherwise."""
    roles = np.asarray(roles, dtype=object)
    end = np.full(len(roles), series_end_day, dtype=np.int64)
    if temporal:
        end[np.isin(roles, ("train", "val"))] = cut_day - 1
    return end


# ------------------------------------------------------------------ persistence
def lag_bin(lag_days, lag_bins):
    """Index of the lag bin of every lag (lower edges in lag_bins)."""
    return np.searchsorted(np.asarray(lag_bins), np.asarray(lag_days), side="right") - 1


def shortfall_rows(frame, arrays, ref_column, start_column, tol, label_end, chunk=20_000):
    """Acquisitions after the date of start_column + tol and up to the label end, for every pixel of frame with a
    reference level: position of the pixel in frame, day, lag after the start date and shortfall = reference - D
    (D on the controls of the stratum of the first fire or pseudo-date). Yields one chunk of pixels at a time."""
    ref = frame[ref_column].to_numpy(np.float64)
    start = frame[start_column].to_numpy(np.float64)
    ok = np.isfinite(ref) & np.isfinite(start) & (frame.n_obs.to_numpy() > 0)
    idx = np.flatnonzero(ok)
    for a in range(0, len(idx), chunk):
        part = idx[a:a + chunk]
        rows, pos = rows_of(frame.iloc[part])
        pix = part[pos]
        day = np.asarray(arrays["obs_day"][rows], dtype=np.int64)
        keep = (day > start[pix] + tol) & (day <= label_end[pix])
        d = np.asarray(arrays["obs_d_event"][rows], dtype=np.float64)
        yield pix[keep], day[keep], day[keep] - start[pix][keep], ref[pix][keep] - d[keep]


def persistence_tolerance(frame_unburned, arrays, label_end, cfg):
    """Tolerance of the return: the cfg['quantile'] quantile of the shortfall D_pre - D(t) after the pseudo-date of
    unburned pixels (the variation of D without a fire), per land-cover class of the pseudo-date, and per lag bin
    when cfg['form'] is 'lag'. frame_unburned: the unburned training pixels of the cell; label_end aligned with it.
    Returns a DataFrame indexed by class (form 'constant') or by (class, lag bin), with the tolerance and the number
    of acquisitions it rests on."""
    parts = []
    lc = frame_unburned.lc_pseudo.to_numpy()
    for pix, day, lag, short in shortfall_rows(frame_unburned, arrays, "D_pre_pseudo", "pseudo_day", cfg["tol"],
                                               label_end):
        keep = np.isfinite(short)
        parts.append(pd.DataFrame({"lc": lc[pix][keep], "lag_bin": lag_bin(lag[keep], cfg["lag_bins"]),
                                   "shortfall": short[keep]}))
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["lc", "lag_bin", "shortfall"])
    if cfg["form"] not in ("constant", "lag"):
        raise ValueError("the tolerance form is 'constant' or 'lag'")
    keys = ["lc"] if cfg["form"] == "constant" else ["lc", "lag_bin"]
    g = rows.groupby(keys).shortfall
    table = pd.DataFrame({"tolerance": g.quantile(cfg["quantile"]), "n": g.size()})
    # every class pooled (class POOLED): the tolerance of a class without unburned training acquisitions
    pooled = rows.assign(lc=POOLED).groupby(keys).shortfall
    return pd.concat([table, pd.DataFrame({"tolerance": pooled.quantile(cfg["quantile"]), "n": pooled.size()})])


def tolerance_by_lag(frame_unburned, arrays, label_end, cfg):
    """The cfg['quantile'] quantile of the shortfall after the pseudo-date per class (rows; POOLED: every class) and
    lag bin (columns), with the number of acquisitions (the check of the form of the tolerance, notebook 05)."""
    t = persistence_tolerance(frame_unburned, arrays, label_end, {**cfg, "form": "lag"})
    return t.tolerance.unstack(), t.n.unstack()


def persistence_days(frame, arrays, label_end, tolerance, cfg, band=None):
    """Days from the last fire to the return, per pixel of frame (burned pixels with a pre-fire level), and whether
    the pixel is censored: the first of cfg['n_consecutive'] clear acquisitions in a row with
    D >= D_pre1 - tolerance, consecutive acquisitions at most cfg['max_gap_days'] apart (None: no limit), counted
    after the last fire + tol and up to the label end. tolerance: table of persistence_tolerance (class or class and
    lag bin of lc_first_fire), used when band is None; band: one tolerance per pixel (array aligned with frame;
    zeros: the full return of the targets). Returns (days, censored, observed days); days NaN where undefined."""
    n = len(frame)
    days = np.full(n, np.nan)
    lc = frame.lc_first_fire.to_numpy()
    last = frame.last_fire_day.to_numpy(np.float64)
    for pix, day, lag, short in shortfall_rows(frame, arrays, "D_pre1", "last_fire_day", cfg["tol"], label_end):
        if band is not None:
            b = np.asarray(band, dtype=np.float64)[pix]
        elif cfg["form"] == "constant":
            b = tolerance.tolerance.reindex(lc[pix]).to_numpy()
            b = np.where(np.isfinite(b), b, tolerance.tolerance.get(POOLED, np.nan))
        else:
            bins = lag_bin(lag, cfg["lag_bins"])
            b = tolerance.tolerance.reindex(pd.MultiIndex.from_arrays([lc[pix], bins])).to_numpy()
            pooled = tolerance.tolerance.reindex(pd.MultiIndex.from_arrays([np.full(len(bins), POOLED), bins]))
            b = np.where(np.isfinite(b), b, pooled.to_numpy())
        ret = indicators.return_day(pix, day, short, np.nan_to_num(b, nan=-np.inf), last + cfg["tol"],
                                    label_end + 1, cfg["n_consecutive"], cfg["max_gap_days"])
        found = np.isfinite(ret)
        days[found] = ret[found] - last[found]
    defined = frame.burned.eq(1).to_numpy() & np.isfinite(frame.D_pre1.to_numpy(np.float64)) & np.isfinite(last)
    observed = label_end - last
    censored = defined & ~np.isfinite(days)
    defined &= observed > cfg["tol"]
    return np.where(defined, days, np.nan), censored & defined, np.where(defined, observed, np.nan)


# ------------------------------------------------------------------ targets of a cell
def target_statistics(values, defined):
    v = np.asarray(values, dtype=np.float64)[np.asarray(defined, dtype=bool)]
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return 0.0, 1.0
    return float(v.mean()), float(max(v.std(), 1e-6))


def regression_sample(frame, label_end):
    """True for the pixels with a regression sample: burned, with a prediction point of the last fire (t_post) on or
    before the label end."""
    p = frame.t_post_last_day.to_numpy(np.float64)
    return frame.burned.eq(1).to_numpy() & np.isfinite(p) & (p <= label_end)


def build_targets(frame, fires, arrays, roles, label_end, cfg):
    """Regression targets of the pixels of a cell, standardized with the training pixels, as columns of frame.

    frame: the pixels of the cell; roles and label_end aligned with it. cfg: horizons_months, tol, and the persistence
    settings (n_consecutive, max_gap_days).
    Recovery at each horizon: defined where the window is complete before the label end and holds enough clear
    acquisitions (notebook 05). Persistence: log(days) from the last fire to the full return (D back at the level
    before the first fire); censored pixels hold log(days observed), and the standardization uses every training
    pixel. Severity is standardized with the events of the regression samples of the training pixels (every event with
    a defined severity and a prediction point on or before the label end; regression_events).
    Returns (frame with targets, statistics)."""
    roles = np.asarray(roles, dtype=object)
    train = roles == "train"
    reg = regression_sample(frame, label_end)
    out = frame.copy()
    stats = {}
    for h in cfg["horizons_months"]:
        value = frame[f"recovery_{h}m"].to_numpy(np.float64)
        end = frame[f"recovery_{h}m_window_end_day"].to_numpy(np.float64)
        defined = reg & np.isfinite(value) & (end <= label_end)
        m, s = target_statistics(value, defined & train)
        stats[f"recovery_{h}m"] = (m, s)
        out[f"recovery_{h}m_target"] = np.where(defined, (value - m) / s, 0.0).astype(np.float32)
        out[f"recovery_{h}m_mask"] = defined
    days, censored, observed = persistence_days(frame, arrays, label_end, None, cfg, band=np.zeros(len(frame)))
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.log(np.where(censored, observed, days))
    defined = reg & np.isfinite(value) & (np.where(censored, observed, days) > 0)
    # scale of the training pixels, the times of censored pixels included (their follow-up), so that the standardized
    # times of both kinds of pixels lie on the same scale
    m, s = target_statistics(value, defined & train)
    stats["persistence_log_days"] = (m, s)
    out["persistence_days"], out["persistence_observed_days"] = days, observed
    out["persistence_target"] = np.where(defined, (value - m) / s, 0.0).astype(np.float32)
    out["persistence_mask"] = defined
    out["persistence_censored"] = censored & defined
    end = pd.Series(np.asarray(label_end, dtype=np.float64), index=frame.pixel_id.to_numpy())
    f = fires[fires.pixel_id.isin(frame.pixel_id[train & frame.burned.eq(1).to_numpy()]) & fires.severity_defined]
    f = f[f.t_post_day.to_numpy(np.float64) <= end.reindex(f.pixel_id).to_numpy()]
    stats["severity"] = target_statistics(f.S.to_numpy(np.float64), np.ones(len(f), dtype=bool))
    out["regression_sample"] = reg
    return out, stats


# ------------------------------------------------------------------ standardization of the inputs
def feature_statistics(frame, arrays, label_end, chunk=10_000):
    """Mean and SD of every input channel over all acquisitions of the given (training) pixels up to their label
    end. Pixels are read in chunks and the chunk statistics are combined exactly (Chan et al. 1979), so that
    memory does not grow with the number of acquisitions."""
    label_end = np.asarray(label_end, dtype=np.int64)
    n_features = arrays["obs_features"].shape[1]
    count, mean, m2 = 0, np.zeros(n_features), np.zeros(n_features)
    for a in range(0, len(frame), chunk):
        rows, pos = rows_of(frame.iloc[a:a + chunk])
        day = np.asarray(arrays["obs_day"][rows], dtype=np.int64)
        rows = rows[day <= label_end[a:a + chunk][pos]]
        if not len(rows):
            continue
        x = np.asarray(arrays["obs_features"][rows], dtype=np.float64)
        n, mu = len(x), x.mean(axis=0)
        delta, total = mu - mean, count + n
        m2 = m2 + ((x - mu) ** 2).sum(axis=0) + delta ** 2 * count * n / total
        mean = mean + delta * n / total
        count = total
    if not count:
        return np.zeros(n_features, np.float32), np.ones(n_features, np.float32)
    return mean.astype(np.float32), np.maximum(np.sqrt(m2 / count), 1e-6).astype(np.float32)


# ------------------------------------------------------------------ samples
class PixelSeries(torch.utils.data.Dataset):
    """Samples of the pixels of one role of a cell: a detection sample of every pixel (detection: 'random' or 'full')
    and the regression samples (regression=True), in this order.

    Regression samples: one per fire event (regression_events), each ending at the prediction point of its event
    (its t_post). In a sample, only the severity of its own event is a target; recovery and persistence are targets
    only in the sample of the last fire of a pixel with a regression sample (regression_sample), under their masks.
    Every event therefore enters the severity loss once, with the information available at its own prediction point.

    frame: pixels with the targets of build_targets (and the baseline columns of src/baselines.py when present);
    label_end aligned with frame. Draws of the random ends depend on (seed, epoch, sample), so that every epoch has
    new ends and a run is reproducible; set_epoch is called before each epoch (data-loader workers are created anew
    for every epoch)."""

    def __init__(self, frame, fires, arrays, label_end, horizons_months, records_end_day, detection=None,
                 regression=False, full_share=0.5, seed=0):
        frame = frame.reset_index(drop=True)
        self.arrays = arrays
        self.offset = frame.offset.to_numpy(np.int64)
        self.n_obs = frame.n_obs.to_numpy(np.int64)
        self.label_end = np.asarray(label_end, dtype=np.int64)
        self.records_end = int(records_end_day)
        self.detection, self.full_share, self.seed, self.epoch = detection, full_share, seed, 0
        self.det_index = np.arange(len(frame)) if detection else np.zeros(0, np.int64)
        self.horizons = list(horizons_months)
        col = lambda c, default=0.0: frame[c].to_numpy() if c in frame else np.full(len(frame), default)
        self.recovery = np.stack([col(f"recovery_{h}m_target") for h in self.horizons], 1).astype(np.float32)
        self.recovery_mask = np.stack([col(f"recovery_{h}m_mask", False) for h in self.horizons], 1).astype(bool)
        self.recovery_base = np.stack([col(f"recovery_{h}m_baseline", np.nan) for h in self.horizons], 1)
        self.persistence = col("persistence_target").astype(np.float32)
        self.persistence_mask = col("persistence_mask", False).astype(bool)
        self.persistence_censored = col("persistence_censored", False).astype(bool)
        self.persistence_base = col("persistence_baseline", np.nan).astype(np.float64)
        lc_cols = sorted(c for c in frame.columns if c.startswith("lc_") and c[3:].isdigit())
        self.landcover = frame[lc_cols].to_numpy(np.int16) if lc_cols else None    # one column per year
        f = fires[fires.pixel_id.isin(frame.pixel_id)]
        pos = pd.Series(np.arange(len(frame)), index=frame.pixel_id)
        cols = ["day", "t_post_day", "S", "severity_defined", "dNBR"]
        self.fires = {int(pos[p]): g.sort_values(["t_post_day", "day"])[cols].to_numpy(np.float64)
                      for p, g in f.groupby("pixel_id")}
        if regression:
            self.reg_pixel, self.reg_fire, self.reg_last = regression_events(
                self.fires, frame.t_post_last_day.to_numpy(np.float64), frame.regression_sample.to_numpy(bool),
                self.label_end)
        else:
            self.reg_pixel = self.reg_fire = np.zeros(0, np.int64)
            self.reg_last = np.zeros(0, bool)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.det_index) + len(self.reg_pixel)

    def _series(self, j, last_day):
        o, n = int(self.offset[j]), int(self.n_obs[j])
        day = np.asarray(self.arrays["obs_day"][o:o + n], dtype=np.int64)
        k = int(np.searchsorted(day, last_day, side="right"))
        return (day[:k], np.asarray(self.arrays["obs_features"][o:o + k], dtype=np.float32),
                np.stack([np.asarray(self.arrays["obs_d_date"][o:o + k], dtype=np.float32),
                          np.asarray(self.arrays["obs_nbr"][o:o + k], dtype=np.float32)], 1))

    def _landcover(self, j):
        return None if self.landcover is None else self.landcover[j]

    def __getitem__(self, i):
        if i < len(self.det_index):
            j = int(self.det_index[i])
            end = int(self.label_end[j])
            if self.detection == "random":
                rng = np.random.default_rng((self.seed, self.epoch, i))
                if rng.random() >= self.full_share:
                    end = int(rng.integers(0, end + 1))
            day, features, aux = self._series(j, end)
            return {"kind": 0, "day": day, "features": features, "aux": aux, "end_day": end,
                    "fires": self.fires.get(j, np.zeros((0, 5))), "pixel": j, "landcover": self._landcover(j)}
        r = i - len(self.det_index)
        j, k, last = int(self.reg_pixel[r]), int(self.reg_fire[r]), bool(self.reg_last[r])
        event = self.fires[j][k:k + 1]
        p = int(event[0, 1])
        day, features, aux = self._series(j, p)
        h = len(self.horizons)
        item = {"kind": 1, "day": day, "features": features, "aux": aux, "end_day": p, "fires": event, "pixel": j,
                "landcover": self._landcover(j), "last_fire": last}
        if last:
            item.update(recovery=self.recovery[j], recovery_mask=self.recovery_mask[j],
                        recovery_baseline=self.recovery_base[j], persistence=self.persistence[j],
                        persistence_mask=self.persistence_mask[j],
                        persistence_censored=self.persistence_censored[j],
                        persistence_baseline=self.persistence_base[j])
        else:
            item.update(recovery=np.zeros(h, np.float32), recovery_mask=np.zeros(h, bool),
                        recovery_baseline=np.full(h, np.nan), persistence=np.float32(0.0), persistence_mask=False,
                        persistence_censored=False, persistence_baseline=np.nan)
        return item


def regression_events(fires_by_pixel, t_post_last_day, has_last_sample, label_end):
    """Regression samples of PixelSeries: (pixel position, row of the event in the pixel's fires, last fire), one per
    fire event with a prediction point (t_post) on or before the label end of its pixel, and either a defined
    severity or the last fire of a pixel with a regression sample (which also carries recovery and persistence).
    fires_by_pixel: {pixel position: fires sorted by t_post (columns day, t_post_day, S, severity_defined, dNBR)}."""
    pix, fire, last = [], [], []
    for j, fr in fires_by_pixel.items():
        t = fr[:, 1]
        valid = np.isfinite(t) & (t <= label_end[j])
        k_last = -1
        if has_last_sample[j]:
            hits = np.flatnonzero(np.isfinite(t) & (t == t_post_last_day[j]))
            k_last = int(hits[-1]) if len(hits) else -1
        for k in range(len(fr)):
            is_last = k == k_last
            if is_last or (valid[k] and fr[k, 3] > 0.5):
                pix.append(j), fire.append(k), last.append(is_last)
    order = np.lexsort((np.asarray(fire, np.int64), np.asarray(pix, np.int64))) if pix else np.zeros(0, np.int64)
    return (np.asarray(pix, np.int64)[order], np.asarray(fire, np.int64)[order], np.asarray(last, bool)[order])


def landcover_map_year(year, lc_years):
    """Year of the land-cover map used as model input for an acquisition of calendar year `year`: the same year,
    clipped to the years of the product (lc_years; earlier years take the first map, later years the last)."""
    return np.clip(np.asarray(year), lc_years[0], lc_years[-1])


class Collate:
    """Dense batch on the 5-day grid, cut to the longest sample of the batch.

    Each step holds the last acquisition of the sample that falls in it. Detection samples: 1 on the step of each
    fire's detection step (t_post) up to the end of the sample, 0 on the other clear steps; clear steps within
    [fire day - tol, fire day + tol] of any fire and those after the end of the KKL records are left out of the mask.
    Regression samples: the severity of the sample's event at its detection step (the last step of the sample),
    recovery and persistence of the last-fire samples; the detection mask is empty. feature_mean, feature_sd: per-channel standardization. calendar_start: None, or the day
    of the year of DATE_START; then the sine and cosine of the day of the year are appended to every clear step.
    landcover: None, or {"classes": land-cover codes, "years": years of the product, "date_start": DATE_START}; then
    the one-hot land cover of the pixel is appended to every clear step, from the map of the calendar year of the
    acquisition (landcover_map_year): it characterizes the land cover of the pixel in the observation year. Years
    before the first map of the product use the first map (2017: 2018), years after the last map use the last map.
    The annual product is retrospective: the map of a year may use acquisitions made after a given step of that year,
    so the channels are not free of later information and are not the land cover on the date of each step.
    The batch also carries, for the detection baselines, D on the controls of the date and the NBR at every clear
    step (aux), and the baselines of the regression targets."""

    def __init__(self, step_days, tol, feature_mean, feature_sd, severity_mean, severity_sd, n_horizons,
                 records_end_day, calendar_start=None, landcover=None):
        self.step_days, self.tol = step_days, tol
        self.mean, self.sd = np.asarray(feature_mean, np.float32), np.asarray(feature_sd, np.float32)
        self.sev_mean, self.sev_sd = severity_mean, severity_sd
        self.n_horizons, self.records_end = n_horizons, records_end_day
        self.calendar_start = calendar_start
        self.landcover = landcover
        if landcover is not None:
            self.lc_years = list(landcover["years"])
            self.lc_index = {int(c): k for k, c in enumerate(landcover["classes"])}
            self.date_start = np.datetime64(landcover["date_start"], "D")

    def n_channels(self, n_features):
        return (n_features + (2 if self.calendar_start is not None else 0)
                + (len(self.lc_index) if self.landcover is not None else 0))

    def landcover_onehot(self, day, codes):
        """One-hot land cover of the acquisitions on `day` (days since DATE_START) of a pixel whose yearly codes are
        `codes` (one per year of the product)."""
        year = (self.date_start + np.asarray(day).astype("timedelta64[D]")).astype("datetime64[Y]").astype(int) + 1970
        code = np.asarray(codes)[landcover_map_year(year, self.lc_years) - self.lc_years[0]]
        out = np.zeros((len(code), len(self.lc_index)), np.float32)
        out[np.arange(len(code)), [self.lc_index[int(c)] for c in code]] = 1.0
        return out

    def __call__(self, items):
        lengths = [int(it["day"][-1]) // self.step_days + 1 if len(it["day"]) else 1 for it in items]
        b, t = len(items), max(lengths)
        nf = self.n_channels(items[0]["features"].shape[1])
        x = np.zeros((b, t, nf), np.float32)
        aux = np.full((b, t, 2), np.nan, np.float32)
        observed = np.zeros((b, t), bool)
        detection = np.zeros((b, t), np.float32)
        detection_mask = np.zeros((b, t), bool)
        severity = np.zeros((b, t), np.float32)
        severity_base = np.zeros((b, t), np.float32)
        severity_mask = np.zeros((b, t), bool)
        h = self.n_horizons
        rec, rec_mask, rec_base = np.zeros((b, h), np.float32), np.zeros((b, h), bool), np.full((b, h), np.nan)
        per, per_mask, per_cens = np.zeros(b, np.float32), np.zeros(b, bool), np.zeros(b, bool)
        per_base = np.full(b, np.nan)
        last_fire = np.zeros(b, bool)
        for i, it in enumerate(items):
            day = it["day"]
            if not len(day):
                continue
            steps = day // self.step_days
            last = np.r_[steps[1:] != steps[:-1], True]               # last acquisition of every step
            day, steps = day[last], steps[last]
            values = (it["features"][last] - self.mean) / self.sd
            if self.calendar_start is not None:
                angle = 2 * np.pi * ((day + self.calendar_start) % 365.25) / 365.25
                values = np.concatenate([values, np.stack([np.sin(angle), np.cos(angle)], 1)], 1)
            if self.landcover is not None:
                values = np.concatenate([values, self.landcover_onehot(day, it["landcover"])], 1)
            x[i, steps] = values
            aux[i, steps] = it["aux"][last]
            observed[i, steps] = True
            fires = it["fires"]
            if it["kind"] == 0:
                keep = day <= self.records_end
                for fire_day, post_day, *_ in fires:
                    keep &= ~((day >= fire_day - self.tol) & (day <= fire_day + self.tol))
                    if np.isfinite(post_day) and post_day <= it["end_day"] and post_day <= self.records_end:
                        detection[i, int(post_day) // self.step_days] = 1.0
                detection_mask[i, steps[keep]] = True
            else:
                for fire_day, post_day, s, s_defined, dnbr in fires:
                    if np.isfinite(post_day) and post_day <= it["end_day"] and s_defined:
                        step = int(post_day) // self.step_days
                        severity[i, step] = (s - self.sev_mean) / self.sev_sd
                        severity_base[i, step] = (dnbr - self.sev_mean) / self.sev_sd if np.isfinite(dnbr) else np.nan
                        severity_mask[i, step] = True
                rec[i], rec_mask[i], rec_base[i] = it["recovery"], it["recovery_mask"], it["recovery_baseline"]
                per[i], per_mask[i], per_cens[i] = it["persistence"], it["persistence_mask"], it["persistence_censored"]
                per_base[i] = it["persistence_baseline"]
                last_fire[i] = it["last_fire"]
        detection_mask &= observed
        tt = lambda a, dtype=torch.float32: torch.as_tensor(a, dtype=dtype)
        batch = {"x": tt(x), "observed": tt(observed, torch.bool), "length": tt(lengths, torch.long)}
        targets = {"kind": tt([it["kind"] for it in items], torch.long),
                   "last_day": tt([int(it["day"][-1]) if len(it["day"]) else -1 for it in items], torch.long),
                   "pixel": tt([it["pixel"] for it in items], torch.long),
                   "detection": tt(detection), "detection_mask": tt(detection_mask, torch.bool),
                   "aux": tt(aux),
                   "severity": tt(severity), "severity_mask": tt(severity_mask, torch.bool),
                   "severity_baseline": tt(severity_base),
                   "recovery": tt(rec), "recovery_mask": tt(rec_mask, torch.bool), "recovery_baseline": tt(rec_base),
                   "persistence": tt(per), "persistence_mask": tt(per_mask, torch.bool),
                   "persistence_censored": tt(per_cens, torch.bool), "persistence_baseline": tt(per_base),
                   "last_fire": tt(last_fire, torch.bool),
                   "end_day": tt([int(it["end_day"]) for it in items], torch.long)}
        return batch, targets


def calendar_start(date_start):
    """Day of the year of date_start (ISO string), 0 for 1 January."""
    return int(pd.Timestamp(date_start).dayofyear - 1)
