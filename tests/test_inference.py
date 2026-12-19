import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dataset  # noqa: E402
import inference as I  # noqa: E402


def test_event_detection_window_lag_and_false_alarms():
    # pixel 0 burned: fire day 100, t_post 110; pixel 1 burned, never alarmed; pixel 2 unburned
    steps = {"pixel": np.array([0, 0, 0, 1, 2, 2]), "day": np.array([50, 98, 150, 105, 200, 205]),
             "prob": np.array([0.9, 0.8, 0.9, 0.1, 0.7, 0.2])}
    fires = pd.DataFrame({"pos": [0, 1], "day": [100, 100], "t_post_day": [110.0, 110.0]})
    f, s = I.event_detection(steps, fires, 0.5, np.array([True, True, False]), 3, 365)
    assert f.detected.tolist() == [True, False]
    assert f.first_alarm_day.iloc[0] == 98 and f.lag_days.iloc[0] == -2
    assert s["detection_rate"] == 0.5 and s["share_detected_before_t_post"] == 1.0
    assert np.isclose(s["false_alarms_per_pixel_year"], 1 / (365 / 365.25))
    assert s["share_unburned_with_alarm"] == 1.0
    # an alarm 4 days before the recorded date is outside the window
    steps2 = dict(steps, day=np.array([50, 96, 150, 105, 200, 205]))
    assert not I.event_detection(steps2, fires, 0.5, np.array([True, True, False]), 3, 365)[0].detected.iloc[0]
    # the temporal test period keeps later fires and alarms only
    f2, s2 = I.event_detection(steps, fires, 0.5, np.array([True, True, False]), 3, 365, from_day=150)
    assert s2["n_fires"] == 0 and np.isclose(s2["false_alarms_per_pixel_year"], 1 / ((365 - 150) / 365.25))


def _series_dataset():
    days = [np.array([0, 5, 12, 20, 33, 40]), np.array([1, 7, 13, 26, 35])]
    n = np.array([len(d) for d in days])
    arrays = {"obs_day": np.concatenate(days).astype(np.int16),
              "obs_features": np.random.default_rng(0).normal(size=(n.sum(), 3)).astype(np.float16),
              "obs_d_date": np.zeros(n.sum(), np.float16), "obs_nbr": np.zeros(n.sum(), np.float16)}
    frame = pd.DataFrame({"pixel_id": [10, 11], "offset": [0, n[0]], "n_obs": n, "t_post_last_day": [20.0, 26.0],
                          "regression_sample": [True, True], "lc_2018": [20, 30], "lc_2019": [20, 30]})
    fires = pd.DataFrame({"pixel_id": [10, 11], "day": [15, 20], "t_post_day": [20.0, 26.0], "S": [0.2, 0.3],
                          "severity_defined": [True, True], "dNBR": [0.2, 0.3]})
    ds = dataset.PixelSeries(frame, fires, arrays, np.array([40, 40]), [12, 24], 1000, regression=True)
    return frame, arrays, ds


def test_regression_ends_and_acquisition_day():
    frame, arrays, ds = _series_dataset()
    assert len(ds) == 2 and ds[0]["end_day"] == 20
    with I.regression_ends(ds, {(0, 0): 12.0}) as keep:
        assert keep.tolist() == [True, False] and len(ds) == 1
        item = ds[0]
        assert item["end_day"] == 12 and item["day"][-1] == 12 and item["fires"][0, 1] == 12
    assert len(ds) == 2 and ds[0]["end_day"] == 20
    d = I.step_acquisition_day(np.array([0, 0, 1, 1]), np.array([2, 3, 1, 3]), frame, arrays["obs_day"], 5)
    assert d.tolist() == [12, -1, 7, -1]       # step 1 of pixel 1 holds day 7; step 3 has no acquisition


def test_permuted_landcover_restores():
    frame, arrays, ds = _series_dataset()
    before = ds.landcover.copy()
    with I.permuted_landcover([ds], seed=1) as perm:
        assert sorted(perm.tolist()) == [0, 1]
        assert np.array_equal(ds.landcover, before[perm])
    assert np.array_equal(ds.landcover, before)


class _Model(torch.nn.Module):
    def forward(self, x, observed, length):
        return {"detection_logit": x[..., 0]}


def test_predict_all_steps_and_permutations():
    b, t = 3, 4
    observed = torch.tensor([[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1]], dtype=torch.bool)
    x = torch.randn(b, t, 3) * observed[..., None]
    batch = {"x": x, "observed": observed, "length": torch.full((b,), t)}
    targets = {"pixel": torch.arange(b), "detection": torch.zeros(b, t), "detection_mask": observed.clone()}
    out = I.predict_all_steps(_Model(), [(batch, targets)], "cpu")
    assert len(out["prob"]) == int(observed.sum())
    assert np.allclose(out["prob"], torch.sigmoid(x[observed][:, 0]).numpy(), atol=1e-6)
    pb = list(I.PermutedBatches([(batch, targets)], [1], "between_pixels", seed=0))[0][0]["x"]
    assert torch.equal(pb[..., [0, 2]], x[..., [0, 2]]) and torch.equal(pb[~observed], x[~observed])
    for s in range(t):
        o = observed[:, s]
        assert sorted(pb[o, s, 1].tolist()) == sorted(x[o, s, 1].tolist())
    ws = list(I.PermutedBatches([(batch, targets)], [1, 2], "within_series", seed=0))[0][0]["x"]
    for i in range(b):
        o = observed[i]
        assert sorted(ws[i, o, 1].tolist()) == sorted(x[i, o, 1].tolist())
        pairs = lambda z: sorted(map(tuple, z[i, o][:, 1:].tolist()))
        assert pairs(ws) == pairs(x)               # the channels of a group move together
        assert torch.equal(ws[i, o, 0], x[i, o, 0])


def test_alarm_events_grouping_and_match():
    steps = {"pixel": np.array([0, 0, 0, 0, 1, 1, 2]), "day": np.array([100, 130, 200, 400, 50, 60, 500]),
             "prob": np.array([0.9, 0.8, 0.9, 0.95, 0.2, 0.9, 0.9])}
    a, ev = I.alarm_events(steps, 0.5, 450, 60)
    # pixel 0: 100 and 130 (gap 30) one event, 200 (gap 70) a second, 400 a third; pixel 1 one alarm; pixel 2 after
    # the end of the records
    assert ev.pos.tolist() == [0, 0, 0, 1] and ev.first_alarm_day.tolist() == [100, 200, 400, 60]
    assert ev.n_alarms.tolist() == [2, 1, 1, 1] and ev.n_events.tolist() == [3, 3, 3, 1]
    assert ev["last"].tolist() == [False, False, True, True]
    # a gap of exactly max_gap_days opens a new event
    _, ev2 = I.alarm_events({"pixel": np.array([0, 0]), "day": np.array([0, 60]), "prob": np.array([1.0, 1.0])},
                            0.5, 450, 60)
    assert len(ev2) == 2
    fires = pd.DataFrame({"pos": [0, 1], "day": [128, 10], "t_post_day": [135.0, 20.0]})
    assert I.match_recorded(a, ev, fires, 3).tolist() == [True, False, False, False]


def test_point_samples_and_predictions():
    frame, arrays, _ = _series_dataset()
    points = pd.DataFrame({"pos": [0, 0, 1], "point_day": [12, 33, 26]})
    ds = I.point_samples(frame, points, arrays, np.array([40, 40]), [12, 24], 1000)
    assert len(ds) == 3
    items = [ds[i] for i in range(3)]
    assert [it["end_day"] for it in items] == [12, 33, 26]
    assert [it["last_fire"] for it in items] == [False, True, True]
    assert all(it["day"][-1] == it["end_day"] for it in items)
    assert not any(it["recovery_mask"].any() or it["persistence_mask"] for it in items)
    coll = dataset.Collate(5, 3, np.zeros(3, np.float32), np.ones(3, np.float32), 0.0, 1.0, 2, 1000)
    _, t = coll(items)
    assert t["severity_mask"].sum().item() == 3
    pred = {"sev_pred": np.array([0.0, 1.0, 2.0]), "sev_pixel": np.array([0, 0, 1]), "sev_step": np.array([2, 6, 5]),
            "reg_pixel": np.array([0, 0, 1]), "reg_end_day": np.array([12, 33, 26]),
            "reg_last_fire": np.array([False, True, True]), "persistence_pred": np.array([0.0, 1.0, -1.0]),
            "recovery_pred": np.array([[0.0, 0.0], [1.0, 2.0], [0.5, 0.5]])}
    stats = {"severity": (0.1, 0.2), "persistence_log_days": (5.0, 1.0), "recovery_12m": (0.0, 0.1),
             "recovery_24m": (0.0, 0.1)}
    p = I.point_predictions(pred, stats, [12, 24], 5)
    assert np.allclose(p.severity_pred, [0.1, 0.3, 0.5]) and np.allclose(p.persistence_pred, [5.0, 6.0, 4.0])
    assert np.allclose(p.recovery_24m_pred, [0.0, 0.2, 0.05]) and p["last"].tolist() == [False, True, True]
