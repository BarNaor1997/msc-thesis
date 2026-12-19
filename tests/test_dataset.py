"""Checks of the samples, the batch collation and the targets on hand-made pixels. Run: python -m pytest tests/ -q."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dataset  # noqa: E402
import indicators  # noqa: E402
import model_inputs  # noqa: E402

STEP, TOL, NF = 5, 3, 2
CFG = {"tol": TOL, "quantile": 0.95, "form": "constant", "lag_bins": (0, 91, 365, 730), "n_consecutive": 3,
       "max_gap_days": 30, "horizons_months": [12, 24]}


def two_pixels(series_end=1200):
    """Pixel 7 burned on day 101 (detection step and prediction point 105); pixel 8 unburned with a pseudo-date on
    day 101. Clear acquisitions every 5 days from day 0 to series_end. D of pixel 7 is 0 before the fire, -0.3 after
    it and back at 0 from day 400; D of pixel 8 varies around 0 by up to 0.04."""
    days = np.arange(0, series_end + 1, 5)
    d7 = np.where(days < 101, 0.0, -0.3)
    d7[days >= 400] = 0.0
    d8 = 0.04 * np.sin(days / 37.0)
    n = len(days)
    arrays = {"obs_day": np.r_[days, days].astype(np.int16),
              "obs_features": np.random.default_rng(0).normal(size=(2 * n, NF)).astype(np.float16),
              "obs_nbr": np.r_[d7 + 0.5, d8 + 0.5].astype(np.float16),
              "obs_d_date": np.r_[d7, d8].astype(np.float16), "obs_d_event": np.r_[d7, d8].astype(np.float16)}
    pixels = pd.DataFrame({
        "pixel_id": [7, 8], "burned": [1, 0], "offset": [0, n], "n_obs": [n, n],
        "t_post_last_day": [105.0, np.nan], "last_fire_day": [101.0, np.nan], "pseudo_day": [np.nan, 101.0],
        "D_pre1": [0.0, np.nan], "D_pre_pseudo": [np.nan, 0.0], "lc_first_fire": [30, np.nan],
        "lc_pseudo": [np.nan, 30], "S_last": [0.3, np.nan],
        "recovery_12m": [0.0, np.nan], "recovery_12m_window_end_day": [101 + 365 + 30, np.nan],
        "recovery_24m": [0.0, np.nan], "recovery_24m_window_end_day": [101 + 730 + 30, np.nan]})
    fires = pd.DataFrame({"pixel_id": [7], "day": [101], "t_post_day": [105.0], "S": [0.3], "severity_defined": [True],
                          "dNBR": [0.28]})
    return pixels, fires, arrays


def collate(records_end=10_000):
    return dataset.Collate(STEP, TOL, np.zeros(NF, np.float32), np.ones(NF, np.float32), 0.0, 1.0, 2, records_end)


def test_detection_sample_on_the_whole_series():
    pixels, fires, arrays = two_pixels()
    end = np.array([1200, 1200])
    ds = dataset.PixelSeries(pixels, fires, arrays, end, [12, 24], 10_000, detection="full")
    batch, t = collate()([ds[0]])
    assert batch["x"].shape == (1, 241, NF) and batch["observed"].all()
    assert torch.nonzero(t["detection"][0]).flatten().tolist() == [105 // STEP]
    assert torch.nonzero(~t["detection_mask"][0]).flatten().tolist() == [100 // STEP]   # day 100 within 101 +- 3
    assert not t["severity_mask"].any() and not t["recovery_mask"].any()


def test_detection_labels_after_the_end_of_the_records_are_left_out():
    pixels, fires, arrays = two_pixels()
    ds = dataset.PixelSeries(pixels, fires, arrays, np.array([1200, 1200]), [12, 24], 600, detection="full")
    _, t = collate(records_end=600)([ds[1]])
    assert t["detection_mask"][0, : 600 // STEP + 1].all() and not t["detection_mask"][0, 600 // STEP + 1:].any()


def test_regression_sample_ends_at_the_prediction_point():
    pixels, fires, arrays = two_pixels()
    pixels["regression_sample"] = [True, False]
    ds = dataset.PixelSeries(pixels, fires, arrays, np.array([1200, 1200]), [12, 24], 10_000, regression=True)
    assert len(ds) == 1
    item = ds[0]
    assert item["day"][-1] == 105 and (item["day"] <= 105).all()
    batch, t = collate()([item])
    assert batch["x"].shape[1] == 105 // STEP + 1
    assert not t["detection_mask"].any()
    assert t["severity_mask"][0].sum() == 1 and torch.isclose(t["severity"][0, 105 // STEP], torch.tensor(0.3))
    assert torch.isclose(t["severity_baseline"][0, 105 // STEP], torch.tensor(0.28))


def test_random_ends_change_with_the_epoch_and_repeat_with_the_seed():
    pixels, fires, arrays = two_pixels()
    ds = dataset.PixelSeries(pixels, fires, arrays, np.array([1200, 1200]), [12, 24], 10_000, detection="random",
                             full_share=0.0, seed=1)
    ends = []
    for epoch in range(6):
        ds.set_epoch(epoch)
        ends.append(ds[0]["end_day"])
    ds.set_epoch(3)
    assert len(set(ends)) > 1 and ds[0]["end_day"] == ends[3]
    assert all(e <= 1200 for e in ends)


def test_label_end_of_the_temporal_cell():
    end = dataset.label_end_day(["train", "val", "test", None], True, 1000, 3000)
    assert end.tolist() == [999, 999, 3000, 3000]
    assert dataset.label_end_day(["train", "test"], False, 1000, 3000).tolist() == [3000, 3000]


def test_targets_masked_at_the_cut_and_persistence_from_the_last_fire():
    pixels, fires, arrays = two_pixels()
    roles = np.array(["train", "train"], dtype=object)
    out, stats = dataset.build_targets(pixels, fires, arrays, roles, np.array([600, 600]), CFG)
    assert out.recovery_12m_mask[0] and not out.recovery_24m_mask[0]                 # windows end on days 496, 861
    assert out.regression_sample.tolist() == [True, False]
    assert out.persistence_days[0] == 400 - 101 and not out.persistence_censored[0]
    early, _ = dataset.build_targets(pixels, fires, arrays, roles, np.array([450, 450]), CFG)
    assert not early.recovery_12m_mask.any() and not early.recovery_24m_mask.any()
    full, _ = dataset.build_targets(pixels, fires, arrays, roles, np.array([1200, 1200]), CFG)
    assert full.recovery_12m_mask[0] and full.recovery_24m_mask[0]
    cut, _ = dataset.build_targets(pixels, fires, arrays, roles, np.array([350, 350]), CFG)
    assert cut.persistence_censored[0] and np.isclose(np.exp(cut.persistence_target[0] * stats["persistence_log_days"][1]
                                                             + stats["persistence_log_days"][0]), 350 - 101)


def test_persistence_is_the_full_return():
    pixels, fires, arrays = two_pixels()
    n = len(arrays["obs_day"]) // 2
    d = np.asarray(arrays["obs_d_event"], dtype=np.float64)
    late = np.asarray(arrays["obs_day"][:n]) >= 400
    d[:n][late] = -0.02                                          # back within 0.02 of the pre-fire level, not at it
    arrays = {**arrays, "obs_d_event": d.astype(np.float16)}
    roles = np.array(["train", "train"], dtype=object)
    out, _ = dataset.build_targets(pixels, fires, arrays, roles, np.array([1200, 1200]), CFG)
    assert np.isnan(out.persistence_days[0]) and out.persistence_censored[0]


def test_tolerance_of_the_sensitivity_analysis():
    pixels, fires, arrays = two_pixels()
    unb = pixels.burned.eq(0).to_numpy()
    tol = dataset.persistence_tolerance(pixels[unb], arrays, np.array([1200]), CFG)
    assert 0.0 < tol.loc[30, "tolerance"] <= 0.04 + 1e-3
    q, n = dataset.tolerance_by_lag(pixels[unb], arrays, np.array([1200]), CFG)
    assert list(q.columns) == [0, 1, 2, 3] and (n.loc[30] > 0).all()


def test_return_day_needs_a_run_without_long_gaps():
    day = np.array([10, 20, 30, 100, 110, 120])
    short = np.zeros(6)
    out = indicators.return_day(np.zeros(6, int), day, short, 0.0, np.array([0]), np.array([1000]), 3, 30)
    assert out[0] == 10
    gap = indicators.return_day(np.zeros(5, int), day[[0, 1, 3, 4, 5]], np.zeros(5), 0.0, np.array([0]),
                                np.array([1000]), 3, 30)
    assert gap[0] == 100                           # 20 -> 100 is a gap of 80 days: the first run is broken
    assert indicators.return_day(np.zeros(5, int), day[[0, 1, 3, 4, 5]], np.zeros(5), 0.0, np.array([0]),
                                 np.array([1000]), 3, None)[0] == 10
    outside = indicators.return_day(np.zeros(6, int), day, np.r_[0, 0.1, 0, 0, 0, 0], 0.05, np.array([0]),
                                    np.array([1000]), 3, 30)
    assert outside[0] == 100                       # day 20 is outside the band; 30 -> 100 breaks the next run


def test_controls_are_pixels_not_burned_up_to_the_date():
    obs = pd.DataFrame({"pixel_id": [1, 1, 1, 2, 2], "date": pd.to_datetime(["2019-01-01", "2019-06-01", "2019-06-29",
                                                                           "2019-01-01", "2020-01-01"]),
                        "nbr": [0.5] * 5})
    first_fire = pd.Series(pd.to_datetime(["2019-06-30"]), index=[1])
    c = model_inputs.control_observations(obs, first_fire, 3)
    assert c.pixel_id.tolist() == [1, 1, 2, 2] and pd.Timestamp("2019-06-29") not in c[c.pixel_id == 1].date.tolist()


def test_cell_inputs_replace_the_control_columns_and_arrays(tmp_path):
    pix_cols, fire_cols = dataset.control_columns([12, 24], 30, 3)
    pixels = pd.DataFrame({"pixel_id": [3, 1, 2], "burned": [1, 0, 1], **{c: [0.0, 0.0, 0.0] for c in pix_cols}})
    fires = pd.DataFrame({"pixel_id": [3, 2, 2], "k": [1, 1, 2], "day": [10, 20, 30],
                          **{c: [0.0, 0.0, 0.0] for c in fire_cols}})
    arrays = {"obs_day": np.arange(6, dtype=np.int16), "obs_d_date": np.zeros(6, np.float16),
              "obs_d_event": np.zeros(6, np.float16)}
    d = tmp_path / dataset.CONTROLS_SUBDIR / "fold0"
    d.mkdir(parents=True)
    # stored in another row order than the tables of the cell
    pd.DataFrame({"pixel_id": [1, 2, 3], **{c: [1.0, 2.0, 3.0] for c in pix_cols}}).to_parquet(d / "pixels.parquet")
    pd.DataFrame({"pixel_id": [2, 2, 3], "k": [2, 1, 1], **{c: [22.0, 21.0, 31.0] for c in fire_cols}}) \
        .to_parquet(d / "fires.parquet")
    for name in dataset.CONTROL_ARRAYS:
        np.save(d / f"{name}.npy", np.full(6, 0.5, np.float16))
    p, f, a = dataset.cell_inputs(tmp_path, "fold0", pixels, fires, arrays)
    assert p.pixel_id.tolist() == [3, 1, 2] and p.S1.tolist() == [3.0, 1.0, 2.0]
    assert list(p.columns) == list(pixels.columns[:2]) + pix_cols
    assert f.day.tolist() == [10, 20, 30] and f.S.tolist() == [31.0, 21.0, 22.0]
    assert np.all(a["obs_d_event"] == 0.5) and a["obs_day"] is arrays["obs_day"]
    np.save(d / "obs_d_date.npy", np.zeros(5, np.float16))
    try:
        dataset.cell_inputs(tmp_path, "fold0", pixels, fires, arrays)
        raise AssertionError("a D array of another length was accepted")
    except ValueError:
        pass


def test_landcover_channels_use_the_map_of_the_calendar_year_of_each_acquisition():
    pixels, fires, arrays = two_pixels(series_end=1500)
    years = [2018, 2019, 2020]
    pixels[["lc_2018", "lc_2019", "lc_2020"]] = [[30, 40, 61], [20, 20, 20]]
    lc = {"classes": [20, 30, 40, 61], "years": years, "date_start": "2017-03-28"}
    col = dataset.Collate(STEP, TOL, np.zeros(NF, np.float32), np.ones(NF, np.float32), 0.0, 1.0, 2, 10_000,
                          landcover=lc)
    assert col.n_channels(NF) == NF + 4
    ds = dataset.PixelSeries(pixels, fires, arrays, np.array([1500, 1500]), [12, 24], 10_000, detection="full")
    batch, _ = col([ds[0], ds[1]])
    x = batch["x"].numpy()
    date = lambda d: (pd.Timestamp("2017-03-28") + pd.Timedelta(days=d))
    # 2017 -> map of 2018 (the first); 2018 -> 2018; 2019 -> 2019; 2020 -> 2020; 2021 -> 2020 (the last)
    for day, expected in ((0, 30), (600, 30), (1000, 40), (1100, 61), (1500, 61)):
        step = day // STEP
        onehot = x[0, step, NF:]
        assert onehot.sum() == 1 and lc["classes"][int(onehot.argmax())] == expected, (date(day), onehot)
    assert (x[1, batch["observed"][1].numpy(), NF:].argmax(1) == 0).all()          # second pixel: always class 20
    assert not x[0, ~batch["observed"][0].numpy(), NF:].any()                       # empty steps stay 0
    assert np.array_equal(dataset.landcover_map_year(np.array([2017, 2018, 2019, 2021]), years),
                          [2018, 2018, 2019, 2020])


def test_control_strata_use_the_map_of_the_year_of_each_event():
    """Pixel 1 is fallow (61) in 2019 and cropland (40) in 2020, with fires in July 2017, July 2019 and July 2020;
    pixel 2 is shrubland in every year. Each fire takes its class in the map of its own year (2017: the 2018 map) and
    keeps that stratum for every D of its series; D of the detection baseline follows the year of each date."""
    years = [2018, 2019, 2020]
    sample = pd.DataFrame({"pixel_id": [1, 2], "zone": [0, 0], "lc_2018": [30, 20], "lc_2019": [61, 20],
                           "lc_2020": [40, 20]})
    ev = indicators.fire_events(pd.DataFrame({"pixel_id": [1, 1, 1], "global_id": [5, 6, 7],
                                              "fire_date": pd.to_datetime(["2017-07-10", "2019-07-10",
                                                                           "2020-07-10"])}))
    ev = indicators.add_strata(ev, sample, years)
    assert ev.lc_year.tolist() == [2018, 2019, 2020] and ev.lc.tolist() == [30, 61, 40]
    assert np.array_equal(indicators.landcover_year(np.array([2016, 2017, 2018, 2020, 2026]), years),
                          dataset.landcover_map_year(np.array([2016, 2017, 2018, 2020, 2026]), years))

    # Control medians that differ by stratum: fallow of 2019 at 0.20, cropland of 2020 at 0.40 on every date
    dates = pd.to_datetime(["2020-06-20", "2020-07-20", "2021-07-15"])
    cm = pd.DataFrame([(0, y, c, d, v) for d in dates for y, c, v in ((2019, 61, 0.20), (2020, 40, 0.40),
                                                                      (2021, 40, 0.45))],
                      columns=["zone", "lc_year", "lc", "date", "nbr_control"])
    obs = pd.DataFrame({"pixel_id": 1, "date": dates, "nbr": [0.50, 0.30, 0.50]})
    fire_2020 = ev[ev.lc_year == 2020]
    series = indicators.event_series(fire_2020, obs, cm, -60)
    # the stratum of the July 2020 fire (cropland, 2020 map) is used before and after the fire, also in 2021
    assert np.allclose(series.D.to_numpy(), [0.10, -0.10, 0.10])
    sev = indicators.severity(series, 60, 30, TOL)
    assert np.isclose(sev.S.iloc[0], 0.20)
    # D of the detection baseline: the stratum of each date (2020 map in 2020, 2021 -> the last map, 2020)
    strata = model_inputs.date_strata(obs, sample, years)
    assert strata.lc_year.tolist() == [2020, 2020, 2020] and strata.lc.tolist() == [40, 40, 40]
    obs19 = pd.DataFrame({"pixel_id": [1], "date": pd.to_datetime(["2019-03-01"]), "nbr": [0.5]})
    assert model_inputs.date_strata(obs19, sample, years).lc.tolist() == [61]


def test_one_regression_sample_per_fire_event():
    """Pixel 7 burned three times (t_post 105, 505, 905) and once more with an undefined severity (t_post 705);
    pixel 8 is unburned. Each event with a defined severity gets a sample that ends at its own t_post and carries only
    its own severity; recovery and persistence are targets only in the sample of the last fire."""
    pixels, _, arrays = two_pixels()
    pixels["t_post_last_day"] = [905.0, np.nan]
    pixels["regression_sample"] = [True, False]
    pixels["recovery_12m_target"], pixels["recovery_12m_mask"] = [0.5, 0.0], [True, False]
    pixels["recovery_24m_target"], pixels["recovery_24m_mask"] = [0.7, 0.0], [True, False]
    pixels["persistence_target"], pixels["persistence_mask"] = [1.2, 0.0], [True, False]
    fires = pd.DataFrame({"pixel_id": [7, 7, 7, 7], "day": [101, 501, 701, 901],
                          "t_post_day": [105.0, 505.0, 705.0, 905.0], "S": [0.3, 0.2, 0.1, 0.4],
                          "severity_defined": [True, True, False, True], "dNBR": [0.28, 0.18, np.nan, 0.38]})
    ds = dataset.PixelSeries(pixels, fires, arrays, np.array([1200, 1200]), [12, 24], 10_000, regression=True)
    assert len(ds) == 3 and ds.reg_last.tolist() == [False, False, True]
    batch, t = collate()([ds[i] for i in range(len(ds))])
    assert t["end_day"].tolist() == [105, 505, 905] and t["last_fire"].tolist() == [False, False, True]
    assert batch["length"].tolist() == [105 // STEP + 1, 505 // STEP + 1, 905 // STEP + 1]   # nothing after t_post
    for row, step in enumerate([105 // STEP, 505 // STEP, 905 // STEP]):
        assert torch.nonzero(t["severity_mask"][row]).flatten().tolist() == [step]      # its own event only
    assert torch.allclose(t["severity"][t["severity_mask"]], torch.tensor([0.3, 0.2, 0.4]))
    assert t["recovery_mask"].tolist() == [[False, False], [False, False], [True, True]]
    assert t["persistence_mask"].tolist() == [False, False, True]
    assert not t["detection_mask"].any()
    # a label end before the last fire leaves the earlier events and no last-fire sample
    ds = dataset.PixelSeries(pixels.assign(regression_sample=[False, False]), fires, arrays, np.array([600, 600]),
                             [12, 24], 10_000, regression=True)
    assert ds.reg_fire.tolist() == [0, 1] and not ds.reg_last.any()
