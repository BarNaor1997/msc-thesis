"""Cleaning of the KKL fire records at the sampled pixels (notebook 04).

The table of fire records has one row per (sampled pixel, KKL polygon). A fire that KKL recorded twice gives a pixel
two rows whose polygons cover the same ground: a few days apart (merge_repeated_records), or the same polygon drawn
again weeks later with no burn of its own at the later date (merge_remapped_records). Such rows are merged into one
event dated by the earlier record; the detection window (DATE_TOLERANCE_DAYS before the date, the first clear
acquisition at least DATE_TOLERANCE_DAYS + 1 days after it) and every indicator then follow from that date as for any
other fire. Records kept unchanged but worth knowing about are marked in a note column (add_note). Records whose date was
reviewed on the imagery are re-dated before any merge (apply_date_review); the KKL date is kept beside the date used.
"""
import numpy as np
import pandas as pd


def smaller_polygon_overlap(a, b):
    """Area of the intersection of two polygons divided by the area of the smaller one (0 to 1)."""
    smaller = min(a.area, b.area)
    return a.intersection(b).area / smaller if smaller > 0 else 0.0


def polygon_iou(a, b):
    """Area of the intersection of two polygons divided by the area of their union (0 to 1)."""
    union = a.union(b).area
    return a.intersection(b).area / union if union > 0 else 0.0


def merge_repeated_records(events, polygons, max_gap_days, min_overlap):
    """Merge records of one fire recorded twice at the same pixel.

    For each pixel, the records are taken in date order. A record is merged into the last record kept for the pixel
    when it is dated at most max_gap_days after it and their polygons overlap by more than min_overlap of the smaller
    polygon (smaller_polygon_overlap). A merged record is removed; the kept record keeps its own (earlier) date. A
    record that is not merged becomes the last kept record, so in a chain of records each is compared with the
    earliest record of its event.

    events: rows with pixel_id, global_id and fire_date (other columns are carried over unchanged).
    polygons: GeoSeries of the KKL polygons indexed by global_id, in a projected CRS (areas in m2).
    Returns the kept rows (in the input order) and a log with one row per merged record: pixel_id, kept and merged
    global_id and date, gap_days and overlap.
    """
    ev = events.assign(fire_date=pd.to_datetime(events.fire_date))
    order = ev.sort_values(["pixel_id", "fire_date", "global_id"], kind="mergesort")
    gap = order.groupby("pixel_id").fire_date.diff().dt.days
    candidates = order.pixel_id[gap <= max_gap_days].unique()

    cache = {}

    def overlap(a, b):
        key = (a, b) if a <= b else (b, a)
        if key not in cache:
            cache[key] = smaller_polygon_overlap(polygons[a], polygons[b])
        return cache[key]

    drop, log = [], []
    sub = order[order.pixel_id.isin(candidates)]
    for pid, g in sub.groupby("pixel_id", sort=False):
        kept_idx, kept_gid, kept_date = None, None, None
        for idx, gid, date in zip(g.index, g.global_id, g.fire_date):
            if kept_idx is not None:
                days = (date - kept_date).days
                if days <= max_gap_days:
                    ov = overlap(kept_gid, gid)
                    if ov > min_overlap:
                        drop.append(idx)
                        log.append((pid, kept_gid, kept_date, gid, date, days, ov))
                        continue
            kept_idx, kept_gid, kept_date = idx, gid, date

    log = pd.DataFrame(log, columns=["pixel_id", "kept_global_id", "kept_date", "merged_global_id", "merged_date",
                                     "gap_days", "overlap"])
    kept = events.drop(index=drop)
    return kept, log


def merge_remapped_records(events, polygons, min_gap_days, max_gap_days, min_overlap, min_iou, later_drop,
                           max_later_drop):
    """Merge a record that repeats an earlier record of the same polygon weeks later, with no burn of its own.

    For each pixel, the records are taken in date order. A record is merged into the last record kept for the pixel
    when all hold: it is dated more than min_gap_days and at most max_gap_days after it; the two polygons overlap by
    more than min_overlap of the smaller polygon and their intersection over union is at least min_iou (one polygon
    drawn twice, not a small polygon inside a larger one); the persistent drop of D at its own recorded date is below
    max_later_drop. A record with no drop value is not merged. A merged record is removed; the kept record keeps its
    own (earlier) date. A record that is not merged becomes the last kept record.

    events: rows with pixel_id, global_id and fire_date (other columns are carried over unchanged).
    polygons: GeoSeries of the KKL polygons indexed by global_id, in a projected CRS.
    later_drop: Series of the drop at the recorded date indexed by (global_id, fire_date).
    Returns the kept rows (in the input order) and a log with one row per merged record: pixel_id, kept and merged
    global_id and date, gap_days, overlap, iou and merged_drop.
    """
    ev = events.assign(fire_date=pd.to_datetime(events.fire_date))
    order = ev.sort_values(["pixel_id", "fire_date", "global_id"], kind="mergesort")
    gap = order.groupby("pixel_id").fire_date.diff().dt.days
    candidates = order.pixel_id[(gap > min_gap_days) & (gap <= max_gap_days)].unique()
    drops = later_drop.copy()
    drops.index = pd.MultiIndex.from_arrays([drops.index.get_level_values(0),
                                             pd.to_datetime(drops.index.get_level_values(1))])
    drops = drops[~drops.index.duplicated()]

    cache = {}

    def shape(a, b):
        key = (a, b) if a <= b else (b, a)
        if key not in cache:
            cache[key] = (smaller_polygon_overlap(polygons[a], polygons[b]), polygon_iou(polygons[a], polygons[b]))
        return cache[key]

    drop, log = [], []
    sub = order[order.pixel_id.isin(candidates)]
    for pid, g in sub.groupby("pixel_id", sort=False):
        kept_gid, kept_date = None, None
        for idx, gid, date in zip(g.index, g.global_id, g.fire_date):
            if kept_gid is not None:
                days = (date - kept_date).days
                if min_gap_days < days <= max_gap_days:
                    ov, iou = shape(kept_gid, gid)
                    d = drops.get((gid, date), np.nan)
                    if ov > min_overlap and iou >= min_iou and d < max_later_drop:
                        drop.append(idx)
                        log.append((pid, kept_gid, kept_date, gid, date, days, ov, iou, d))
                        continue
            kept_gid, kept_date = gid, date

    log = pd.DataFrame(log, columns=["pixel_id", "kept_global_id", "kept_date", "merged_global_id", "merged_date",
                                     "gap_days", "overlap", "iou", "merged_drop"])
    kept = events.drop(index=drop)
    return kept, log


def apply_date_review(events, review):
    """Re-date the records corrected by a review of the imagery.

    events: rows with global_id and fire_date (the KKL date).
    review: one row per reviewed record with global_id, kkl_date, decision ("correct" or "keep") and corrected_date
    (needed for "correct").
    Returns a copy of events with two added columns: kkl_date (the KKL date of every row) and date_source ("KKL", or
    "Sentinel-2 review" for a re-dated row). The fire_date of every row of a corrected record becomes its
    corrected_date; every other row is unchanged.
    """
    bad = ~review.decision.isin(["correct", "keep"])
    if bad.any():
        raise ValueError(f"unknown decisions: {sorted(review.decision[bad].unique())}")
    corr = review[review.decision == "correct"]
    if corr.corrected_date.isna().any():
        raise ValueError("a corrected record has no corrected_date")
    ev = events.copy()
    ev["fire_date"] = pd.to_datetime(ev.fire_date)
    ev["kkl_date"] = ev.fire_date
    ev["date_source"] = "KKL"
    new_date = pd.Series(pd.to_datetime(corr.corrected_date).to_numpy(),
                         index=pd.MultiIndex.from_arrays([corr.global_id, pd.to_datetime(corr.kkl_date)]))
    key = pd.MultiIndex.from_arrays([ev.global_id, ev.kkl_date])
    hit = key.isin(new_date.index)
    ev.loc[hit, "fire_date"] = new_date.reindex(key[hit]).to_numpy()
    ev.loc[hit, "date_source"] = "Sentinel-2 review"
    return ev


def add_note(events, keys, text, date_col="fire_date"):
    """Append text to the note column of the records whose (global_id, date) is in keys; other rows unchanged.

    keys: rows with global_id and fire_date. date_col: the column of events matched with keys.fire_date.
    """
    ev = events.copy()
    if "note" not in ev:
        ev["note"] = ""
    k = pd.MultiIndex.from_arrays([keys.global_id, pd.to_datetime(keys.fire_date)])
    hit = pd.MultiIndex.from_arrays([ev.global_id, pd.to_datetime(ev[date_col])]).isin(k)
    ev.loc[hit, "note"] = np.where(ev.loc[hit, "note"].eq(""), text, ev.loc[hit, "note"] + "; " + text)
    return ev


def merge_summary(log):
    """One row per pair of polygons merged: dates, gap, overlap and the number of pixels merged."""
    if log.empty:
        return pd.DataFrame(columns=["kept_global_id", "merged_global_id", "kept_date", "merged_date", "gap_days",
                                     "overlap", "pixels"])
    return (log.groupby(["kept_global_id", "merged_global_id"])
            .agg(kept_date=("kept_date", "first"), merged_date=("merged_date", "first"),
                 gap_days=("gap_days", "first"), overlap=("overlap", "first"), pixels=("pixel_id", "size"))
            .reset_index().sort_values(["kept_date", "pixels"], ascending=[True, False]).reset_index(drop=True))


def check_frozen(path, manifest_path):
    """Raise if the file at `path` differs from the frozen version recorded in the manifest of notebook 04."""
    import hashlib
    import json
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path.name} is missing: run notebook 04 to freeze the fire records")
    manifest = json.loads(manifest_path.read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["sha256"]:
        raise ValueError(f"{path.name} differs from the version frozen on {manifest['frozen_on']}: "
                         "run notebook 04 again and every notebook after it")
    return manifest
