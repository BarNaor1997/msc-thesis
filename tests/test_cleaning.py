"""Checks of the cleaning of the KKL records (src/cleaning.py) on hand-made polygons. Run: python -m pytest tests/ -q."""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cleaning  # noqa: E402

# A: 100 x 100 m; B covers 90% of A; C is a larger polygon containing A; D overlaps A by 50%
POLYGONS = gpd.GeoSeries({"A": box(0, 0, 100, 100), "B": box(10, 0, 110, 100), "C": box(-50, -50, 150, 150),
                          "D": box(50, 0, 150, 100)})


def events(rows):
    return pd.DataFrame(rows, columns=["pixel_id", "global_id", "fire_date"]).assign(
        fire_date=lambda d: pd.to_datetime(d.fire_date))


def run(rows):
    return cleaning.merge_repeated_records(events(rows), POLYGONS, max_gap_days=7, min_overlap=0.8)


def test_overlap_is_relative_to_the_smaller_polygon():
    assert cleaning.smaller_polygon_overlap(POLYGONS["A"], POLYGONS["C"]) == 1.0
    assert abs(cleaning.smaller_polygon_overlap(POLYGONS["A"], POLYGONS["B"]) - 0.9) < 1e-9
    assert abs(cleaning.smaller_polygon_overlap(POLYGONS["A"], POLYGONS["D"]) - 0.5) < 1e-9


def test_later_record_within_the_gap_is_merged_into_the_earlier():
    kept, log = run([(1, "B", "2018-06-26"), (1, "A", "2018-06-19")])
    assert list(kept.global_id) == ["A"] and kept.fire_date.iloc[0] == pd.Timestamp("2018-06-19")
    assert len(log) == 1 and log.gap_days.iloc[0] == 7 and log.merged_global_id.iloc[0] == "B"


def test_nested_polygon_is_merged():
    kept, _ = run([(1, "A", "2018-05-16"), (1, "C", "2018-05-18")])
    assert list(kept.global_id) == ["A"]


def test_gap_longer_than_the_limit_keeps_both():
    kept, log = run([(1, "A", "2018-06-19"), (1, "B", "2018-06-27")])
    assert len(kept) == 2 and log.empty


def test_low_overlap_keeps_both():
    kept, log = run([(1, "A", "2018-06-19"), (1, "D", "2018-06-21")])
    assert len(kept) == 2 and log.empty


def test_chain_is_compared_with_the_earliest_record():
    kept, log = run([(1, "A", "2018-06-01"), (1, "B", "2018-06-06"), (1, "C", "2018-06-10")])
    assert list(kept.global_id) == ["A", "C"] and list(log.merged_global_id) == ["B"]


def test_other_pixels_and_columns_are_unchanged():
    rows = events([(1, "A", "2018-06-19"), (1, "B", "2018-06-22"), (2, "A", "2018-06-19")]).assign(extra=[1, 2, 3])
    kept, _ = cleaning.merge_repeated_records(rows, POLYGONS, 7, 0.8)
    assert list(kept.extra) == [1, 3] and list(kept.columns) == list(rows.columns)


def test_summary_counts_pixels_per_pair():
    _, log = run([(1, "A", "2018-06-19"), (1, "B", "2018-06-22"), (2, "A", "2018-06-19"), (2, "B", "2018-06-22")])
    summ = cleaning.merge_summary(log)
    assert len(summ) == 1 and summ.pixels.iloc[0] == 2


# Re-mapping weeks later: B is the same polygon as A (IoU 0.82); C contains A (IoU 0.25)
def remap(rows, drops):
    later = pd.Series(list(drops.values()), index=pd.MultiIndex.from_tuples(list(drops)))
    return cleaning.merge_remapped_records(events(rows), POLYGONS, min_gap_days=7, max_gap_days=30, min_overlap=0.8,
                                           min_iou=0.7, later_drop=later, max_later_drop=0.05)


def test_iou_separates_one_polygon_drawn_twice_from_a_nested_polygon():
    assert abs(cleaning.polygon_iou(POLYGONS["A"], POLYGONS["B"]) - 9 / 11) < 1e-9
    assert abs(cleaning.polygon_iou(POLYGONS["A"], POLYGONS["C"]) - 0.25) < 1e-9


def test_same_polygon_weeks_later_without_a_drop_is_merged():
    kept, log = remap([(1, "A", "2018-07-09"), (1, "B", "2018-07-29")], {("B", "2018-07-29"): 0.01})
    assert list(kept.global_id) == ["A"] and kept.fire_date.iloc[0] == pd.Timestamp("2018-07-09")
    assert len(log) == 1 and log.gap_days.iloc[0] == 20 and abs(log.iou.iloc[0] - 9 / 11) < 1e-9


def test_same_polygon_with_a_drop_at_the_later_date_keeps_both():
    kept, log = remap([(1, "A", "2018-07-09"), (1, "B", "2018-07-29")], {("B", "2018-07-29"): 0.12})
    assert len(kept) == 2 and log.empty


def test_nested_polygon_weeks_later_keeps_both():
    kept, log = remap([(1, "A", "2018-07-01"), (1, "C", "2018-07-28")], {("C", "2018-07-28"): 0.0})
    assert len(kept) == 2 and log.empty


def test_record_without_a_drop_value_is_not_merged():
    kept, log = remap([(1, "A", "2018-07-09"), (1, "B", "2018-07-29")], {("A", "2018-07-09"): 0.2})
    assert len(kept) == 2 and log.empty


def test_gaps_outside_the_range_keep_both():
    kept, _ = remap([(1, "A", "2018-07-09"), (1, "B", "2018-07-16")], {("B", "2018-07-16"): 0.0})
    assert len(kept) == 2
    kept, _ = remap([(1, "A", "2018-07-09"), (1, "B", "2018-08-09")], {("B", "2018-08-09"): 0.0})
    assert len(kept) == 2


def test_note_is_added_only_to_the_listed_records_and_appended():
    ev = events([(1, "A", "2018-07-09"), (2, "A", "2018-07-09"), (2, "B", "2018-08-20")])
    keys = pd.DataFrame({"global_id": ["A"], "fire_date": ["2018-07-09"]})
    out = cleaning.add_note(cleaning.add_note(ev, keys, "first"), keys, "second")
    assert list(out.note) == ["first; second", "first; second", ""]


def review_table(rows):
    return pd.DataFrame(rows, columns=["global_id", "kkl_date", "decision", "corrected_date"])


def test_date_review_re_dates_every_row_of_a_corrected_record_and_keeps_the_kkl_date():
    ev = events([(1, "A", "2018-06-19"), (2, "A", "2018-06-19"), (2, "B", "2018-07-20"), (3, "C", "2018-06-19")])
    out = cleaning.apply_date_review(ev, review_table([("A", "2018-06-19", "correct", "2018-06-07"),
                                                       ("C", "2018-06-19", "keep", None)]))
    assert list(out.fire_date.dt.strftime("%Y-%m-%d")) == ["2018-06-07", "2018-06-07", "2018-07-20", "2018-06-19"]
    assert list(out.kkl_date.dt.strftime("%Y-%m-%d")) == ["2018-06-19", "2018-06-19", "2018-07-20", "2018-06-19"]
    assert list(out.date_source) == ["Sentinel-2 review", "Sentinel-2 review", "KKL", "KKL"]


def test_date_review_matches_the_kkl_date_of_the_record():
    ev = events([(1, "A", "2018-06-19"), (1, "A", "2019-06-19")])
    out = cleaning.apply_date_review(ev, review_table([("A", "2019-06-19", "correct", "2019-06-07")]))
    assert list(out.fire_date.dt.strftime("%Y-%m-%d")) == ["2018-06-19", "2019-06-07"]


def test_date_review_rejects_an_unknown_decision_or_a_missing_date():
    ev = events([(1, "A", "2018-06-19")])
    for rows in ([("A", "2018-06-19", "unknown", None)], [("A", "2018-06-19", "correct", None)]):
        try:
            cleaning.apply_date_review(ev, review_table(rows))
        except ValueError:
            continue
        raise AssertionError("the review table was accepted")


def test_note_matches_on_the_chosen_date_column():
    ev = cleaning.apply_date_review(events([(1, "A", "2018-06-19")]),
                                    review_table([("A", "2018-06-19", "correct", "2018-06-07")]))
    keys = pd.DataFrame({"global_id": ["A"], "fire_date": ["2018-06-19"]})
    assert list(cleaning.add_note(ev, keys, "x", date_col="kkl_date").note) == ["x"]
    assert list(cleaning.add_note(ev, keys, "x").note) == [""]
