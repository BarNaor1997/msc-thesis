"""Checks of the single-acquisition spike filter (src/spectral.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import spectral  # noqa: E402


def flags(values, days, pixel=None, level=0.10, gap=12):
    pixel = np.zeros(len(values), dtype=int) if pixel is None else np.asarray(pixel)
    date = pd.Timestamp("2018-06-01") + pd.to_timedelta(days, unit="D")
    return list(spectral.single_spikes(pixel, date.to_numpy(), np.asarray(values, float), level, gap))


def test_a_single_upward_and_downward_spike_is_flagged():
    assert flags([0.3, 0.3, 0.5, 0.3, 0.3], [0, 5, 10, 15, 20]) == [False, False, True, False, False]
    assert flags([0.3, 0.3, 0.1, 0.3, 0.3], [0, 5, 10, 15, 20]) == [False, False, True, False, False]


def test_a_burn_step_is_not_flagged():
    assert not any(flags([0.3, 0.3, 0.05, 0.05, 0.06], [0, 5, 10, 15, 20]))


def test_a_small_departure_or_disagreeing_neighbours_are_not_flagged():
    assert not any(flags([0.3, 0.3, 0.38, 0.3, 0.3], [0, 5, 10, 15, 20]))
    assert not any(flags([0.3, 0.2, 0.45, 0.3, 0.3], [0, 5, 10, 15, 20]))


def test_distant_neighbours_or_series_ends_are_not_tested():
    assert not any(flags([0.3, 0.5, 0.3], [0, 20, 25]))
    assert flags([0.5, 0.3, 0.3], [0, 5, 10]) == [False, False, False]


def test_pixels_are_kept_apart_and_the_input_order_is_kept():
    values = [0.3, 0.3, 0.5, 0.5, 0.3, 0.3]
    days = [10, 0, 10, 5, 0, 5]
    pixel = [1, 1, 2, 1, 2, 2]
    # pixel 1: 0 -> 0.3, 5 -> 0.5, 10 -> 0.3 (spike at day 5); pixel 2: 0 -> 0.3, 5 -> 0.3, 10 -> 0.5 (end, not tested)
    assert flags(values, days, pixel) == [False, False, False, True, False, False]


def test_bai_near_its_reference_point_stays_finite_in_float16_on_the_log_scale():
    import model_inputs
    bands = {b: [2000.0, 2000.0] for b in spectral.BANDS}
    bands["B4"], bands["B8"] = [1000.0, 500.0], [600.0, 3000.0]      # red 0.10, NIR 0.06: BAI near 10^6
    t = pd.DataFrame(bands)
    raw = spectral.indices(t)["BAI"].to_numpy()
    assert raw[0] > np.finfo(np.float16).max
    out = model_inputs.feature_table(t, ["NBR", "BAI"], log_channels=["BAI"]).to_numpy(np.float16)
    assert np.isfinite(out).all()
    assert np.allclose(out[:, 1].astype(float), np.log1p(raw), rtol=1e-3)


def test_clipping_applies_after_the_log_and_only_to_the_listed_channel():
    import model_inputs
    bands = {b: [2000.0, 2000.0, 2000.0] for b in spectral.BANDS}
    bands["B4"] = [1000.0, 50.0, 800.0]
    t = pd.DataFrame(bands)
    raw = model_inputs.feature_table(t, ["NBR", "BAI", "BAIS2"], log_channels=["BAI"])
    out = model_inputs.feature_table(t, ["NBR", "BAI", "BAIS2"], log_channels=["BAI"], clip={"BAIS2": (-0.1, 0.5)})
    assert out.BAIS2.between(-0.1, 0.5).all() and raw.BAIS2.min() < -0.1 and raw.BAIS2.max() > 0.5
    assert np.allclose(out.BAI, raw.BAI) and np.allclose(out.NBR, raw.NBR)
