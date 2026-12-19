"""Checks of the evaluation cells, the scores, the selection rule and one short training of every model and kind on
synthetic pixels. Run: python -m pytest tests/ -q."""
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest
import torch
from lifelines.utils import concordance_index
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
import dataset  # noqa: E402
import splits  # noqa: E402
import training  # noqa: E402
import tuning  # noqa: E402

STEP, TOL, END = 5, 3, 900
N_STEPS = END // STEP + 1
HORIZONS = [12, 24]
CELL_CFG = {"step_days": STEP, "tol": TOL, "standardize": True, "calendar_start": None, "temporal": False,
            "cut_day": 600, "series_end_day": END, "records_end_day": END, "horizons_months": HORIZONS,
            "full_share": 0.5, "quantile": 0.95, "form": "constant", "lag_bins": (0, 91, 365, 730),
            "n_consecutive": 3, "max_gap_days": 30}


def synthetic(n_pixels=120, seed=0):
    """Pixels on 12 blocks, half burned; clear acquisitions every 5 days with 20% missing, up to day END; one fire
    per burned pixel between days 100 and 250, after which channel 0 and D drop by the severity until a return
    200 + 1000 x severity days later. Unburned pixels have a pseudo-date in the same range."""
    rng = np.random.default_rng(seed)
    rows, fires, offset = [], [], 0
    arrays = {k: [] for k in dataset.ARRAYS}
    for p in range(n_pixels):
        burned = p % 2
        fire_day = int(rng.integers(100, 250))
        days = np.arange(0, END + 1, STEP)
        days = days[rng.random(len(days)) > 0.2]
        x = rng.normal(0, 0.05, size=(len(days), 6)).astype(np.float32)
        x[:, 3] = 50 + 10 * x[:, 3]                                       # a channel on another scale (as BAI)
        sev = float(rng.uniform(0.05, 0.4))
        d = rng.normal(0, 0.01, len(days))
        back = fire_day + 200 + int(1000 * sev)
        if burned:
            hit = (days > fire_day) & (days < back)
            x[hit, 0] -= sev
            d[hit] -= sev
        after = days[days > fire_day + TOL]
        t_post = float(after[0])
        if burned:
            fires.append({"pixel_id": p, "day": fire_day, "t_post_day": t_post, "S": sev,
                          "severity_defined": True, "dNBR": sev + 0.02})
        rec = {h: (-sev / (2 * k + 2) if burned else np.nan) for k, h in enumerate(HORIZONS)}
        rows.append({"pixel_id": p, "burned": burned, "offset": offset, "n_obs": len(days),
                     "split_zone": p % 3, "split_block": (p // 3) % 4,
                     "cut_date": pd.Timestamp(f"{2017 + p % 6}-06-01"),
                     "t_post_last_day": t_post if burned else np.nan, "last_fire_day": fire_day if burned else np.nan,
                     "pseudo_day": np.nan if burned else fire_day,
                     "D_pre1": 0.0 if burned else np.nan, "D_pre_pseudo": np.nan if burned else 0.0,
                     "S_last": sev if burned else np.nan, "lc_first_fire": 30 if burned else np.nan,
                     "lc_pseudo": np.nan if burned else 30,
                     **{f"recovery_{h}m": rec[h] for h in HORIZONS},
                     **{f"recovery_{h}m_window_end_day": fire_day + 365 * h // 12 + 30 for h in HORIZONS}})
        arrays["obs_day"].append(days.astype(np.int16))
        arrays["obs_features"].append(x.astype(np.float16))
        arrays["obs_nbr"].append((0.5 + d).astype(np.float16))
        arrays["obs_d_date"].append(d.astype(np.float16))
        arrays["obs_d_event"].append(d.astype(np.float16))
        offset += len(days)
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    return pd.DataFrame(rows), pd.DataFrame(fires), arrays


def split_table_for(pixels):
    """Split table of synthetic pixels: one fire record per burned pixel, folds from the fold table."""
    b = pixels[pixels.burned == 1]
    events = pd.DataFrame({"pixel_id": b.pixel_id.to_numpy(), "global_id": [f"g{p}" for p in b.pixel_id],
                           "fire_date": pd.Timestamp("2019-06-01")})
    return splits.split_table(pixels, splits.fold_table(pixels, events, 5), (2019, 2019), 2020)


def cell_for(n_pixels=120, cell="fold0"):
    pixels, fires, arrays = synthetic(n_pixels)
    table = split_table_for(pixels)
    return training.CellData(pixels, fires, arrays, splits.cell_roles(table, cell, 5),
                             {**CELL_CFG, "temporal": cell == "temporal"}), pixels, fires


def test_fire_groups_keep_every_fire_in_one_fold():
    # Pixels 0-3 burned first by fires A (block 0) and B (block 1); fire C later covers pixels 1 and 2, linking A and
    # B. Pixels 4-5 burned by fire D (block 2). Pixels 6-9 are unburned in blocks 0-3.
    pixels = pd.DataFrame({"pixel_id": range(10), "burned": [1] * 6 + [0] * 4,
                           "split_zone": 0, "split_block": [0, 0, 1, 1, 2, 2, 0, 1, 2, 3]})
    events = pd.DataFrame({"pixel_id": [0, 1, 2, 3, 1, 2, 4, 5],
                           "global_id": ["A", "A", "B", "B", "C", "C", "D", "D"],
                           "fire_date": pd.to_datetime(["2018-05-01"] * 4 + ["2020-07-01"] * 2 + ["2019-06-01"] * 2)})
    group = splits.fire_groups(events)
    assert group[0] == group[1] == group[2] == group[3] != group[4] == group[5]
    folds = splits.fold_table(pixels, events, 5)
    assert folds.set_index("pixel_id").loc[[0, 1, 2, 3], "split_block"].nunique() == 1     # A, B and C joined
    assert folds.set_index("pixel_id").loc[[6, 7, 8, 9], "split_block"].tolist() == [0, 1, 2, 3]   # unburned kept
    assert len(splits.split_fires(events, folds.set_index("pixel_id").fold)) == 0
    # Without the groups, a fold per first-fire block splits fire C
    naive = pd.Series(splits.spatial_folds(pixels, 5), index=pixels.pixel_id)
    assert ("C", pd.Timestamp("2020-07-01")) in splits.split_fires(events, naive)


def test_spatial_folds_keep_blocks_whole_and_balance_burned():
    pixels, _, _ = synthetic()
    fold = splits.spatial_folds(pixels, 5)
    block = splits.block_id(pixels)
    assert all(len(set(fold[block == b])) == 1 for b in np.unique(block))
    assert np.array_equal(fold, splits.spatial_folds(pixels, 5))       # deterministic
    burned = np.bincount(fold, weights=pixels.burned.to_numpy(float), minlength=5)
    assert burned.max() - burned.min() <= np.bincount(block, weights=pixels.burned.to_numpy(float)).max()


def test_cell_roles():
    pixels, _, _ = synthetic()
    table = split_table_for(pixels)
    for k in range(5):
        roles = splits.cell_roles(table, f"fold{k}", 5)
        assert set(roles) == {"train", "val", "test"}
        assert (table.fold[roles == "test"] == k).all() and (table.fold[roles == "val"] == (k + 1) % 5).all()
    year = pixels.cut_date.dt.year.to_numpy()
    roles = splits.cell_roles(table, "temporal", 5)
    assert (year[roles == "train"] < 2019).all() and (year[roles == "val"] == 2019).all()
    assert (year[roles == "test"] >= 2020).all()


def test_rule_pick():
    det = [0.50, 0.49, 0.40]
    assert tuning.rule_pick(det)[0] == 0
    assert tuning.rule_pick(det, [0.1, 0.3, 0.9], tolerance=0.02)[0] == 1   # 0.40 is more than 0.02 below 0.50
    heads = [[0.2, 0.2, 0.2], [0.5, 0.5, 0.1], [0, 0, 0]]
    guard = [0.02, 0.02, 0.02]
    i, met = tuning.rule_pick(det, [0.2, 0.37, 0.0], heads, [0.2, 0.2, 0.2], 0.02, guard)
    assert i == 0 and met is True                                      # trial 1 fails the guard on the third head
    i, met = tuning.rule_pick(det, [0.2, 0.37, 0.0], heads, [0.9, 0.9, 0.9], 0.02, guard)
    assert i == 1 and met is False                                     # no candidate passes: guard dropped


def test_top_trials_and_choice_after_the_rerun():
    trials = [_Trial(i, p, s, start=(i == 0)) for i, (p, s) in enumerate([(0.50, 0.1), (0.505, 0.3), (0.40, 0.9),
                                                                            (0.51, 0.2)])]
    th = {"tolerance": 0.02, "head_guard": [0.5, 0.5, 0.5]}
    top = tuning.top_trials(trials, "mt", th, 2)
    assert [t.number for t in top] == [1, 3]                           # trial 2 is outside the tolerance
    means = {1: {"pr_auc": 0.50, **_heads(0.2)}, 3: {"pr_auc": 0.51, **_heads(0.25)}, 0: {"pr_auc": 0.50, **_heads(0.1)}}
    assert tuning.select_after_rerun(means, "mt", th, 0) == (3, True)


def test_selection_with_thresholds_of_the_cell():
    seeds = [0, 1, 2]
    reruns = {}
    for n, pr, sk in [(0, (0.51, 0.54, 0.57), 0.40), (1, (0.55, 0.56, 0.57), 0.20), (2, (0.54, 0.55, 0.56), 0.30)]:
        for s, p in zip(seeds, pr):
            reruns[f"{n}|{s}"] = {"pr_auc": p, "diverged": False, "note": "x", **_heads(sk + 0.01 * s)}
    means = tuning.rerun_means(reruns, [1, 2, 0], seeds)
    assert means[0]["pr_auc"] == pytest.approx(0.54) and "note" not in means[0]
    th = {"tolerance": 0.005, "head_guard": [0.001, 0.001, 0.001]}
    out = tuning.selection_sensitivity(reruns, [1, 2, 0], 0, seeds, "mt", th)
    # protocol tolerance: only trial 1 is a candidate; it fails the guard, which is dropped
    assert (out["chosen"], out["guard_met"]) == (1, False)
    # tolerance of the cell (SD of the start, 0.03): every trial is a candidate; only the start passes its own guard
    assert out["tolerance_cell"] == pytest.approx(0.03)
    assert (out["chosen_cell"], out["guard_met_cell"]) == (0, True) and out["changed"]
    # the same thresholds give the choice of the protocol
    same = tuning.selection_sensitivity(reruns, [1, 2, 0], 0, seeds, "mt",
                                        {"tolerance": out["tolerance_cell"], "head_guard": out["head_guard_cell"]})
    assert same["chosen"] == same["chosen_cell"] and not same["changed"]


class _Trial:
    def __init__(self, number, pr_auc, skill=None, start=False):
        self.number, self.user_attrs = number, {"pr_auc": pr_auc, "starting_configuration": start}
        if skill is not None:
            self.user_attrs.update(_heads(skill))


def _heads(value):
    """Scores of the three heads of the selection rule, all equal to value."""
    return {k: value for k in training.SELECTION_SCORES.values()}


def test_required_trials_extends_while_the_selected_trial_is_recent():
    cfg = {"trials": 6, "extension": 2, "recent": 2, "max_trials": 10}
    early = [_Trial(i, 0.9 if i == 1 else 0.5) for i in range(6)]
    assert tuning.required_trials(early, "det", None, cfg) == 6
    late = [_Trial(i, 0.5 + 0.01 * i) for i in range(12)]              # every new trial is the best
    assert tuning.required_trials(late[:6], "det", None, cfg) == 8
    assert tuning.required_trials(late, "det", None, cfg) == 10    # capped at max_trials


def test_lambda_0_balances_the_two_terms_for_a_constant_predictor():
    import losses
    cell, _, _ = cell_for(60)
    lam = cell.lambda_0(0.75, 2.0)
    share = cell.constant_predictor["n_fire_steps"] / cell.constant_predictor["n_steps"]
    criterion = losses.MultiTaskLoss(0.75, 2.0, lam)
    assert len(cell.datasets["train_mt"]) <= 512           # one batch holds every training sample
    for _, t in cell.loader("train_mt", 512, shuffle=False):
        b, steps = t["detection"].shape
        out = {"detection_logit": torch.full((b, steps), float(np.log(share / (1 - share)))),
               "severity": torch.zeros(b, steps), "recovery": torch.zeros(b, 2), "persistence": torch.zeros(b)}
        loss = criterion(out, t)
    assert np.isclose(float(loss["detection"]), lam * float(loss["regression"]), rtol=1e-4)


def test_starting_configuration_inside_space():
    for model_name in C.MODELS_COMPARED:
        for kind in tuning.KINDS:
            space = tuning.space_for(C.TUNING_SPACE, model_name, kind)
            params = tuning.starting_params(space, C.MODEL_DEFAULTS[model_name], C.TUNING_DEFAULTS)
            hp = tuning.model_hparams(model_name, params, C.MODEL_DEFAULTS[model_name], C.LTAE_CHANNELS_PER_HEAD)
            assert hp == {**C.MODEL_DEFAULTS[model_name]}                # the starting trial is the default model


def test_scores_match_libraries_and_skills_are_relative_to_the_baselines():
    rng = np.random.default_rng(1)
    n = 40
    true = rng.normal(size=50)
    pred = {"det_label": (rng.random(500) < 0.1).astype(np.float32), "det_prob": rng.random(500),
            "det_drop_d": rng.random(500), "det_drop_nbr": rng.random(500),
            "sev_pred": true + rng.normal(0, 0.5, 50), "sev_true": true, "sev_base": true + rng.normal(0, 1.0, 50),
            "recovery_pred": rng.normal(size=(n, 2)), "recovery_true": rng.normal(size=(n, 2)),
            "recovery_mask": np.ones((n, 2), bool), "recovery_base": np.zeros((n, 2)),
            "persistence_pred": rng.normal(size=n), "persistence_true": rng.normal(size=n),
            "persistence_mask": np.ones(n, bool), "persistence_base": rng.normal(size=n),
            "persistence_censored": rng.random(n) < 0.3}
    stats = {"severity": (0.1, 2.0), "recovery_12m": (0.0, 1.0), "recovery_24m": (0.0, 1.0),
             "persistence_log_days": (6.0, 0.5)}
    s = training.scores(pred, stats, with_heads=True)
    assert np.isclose(s["pr_auc"], average_precision_score(pred["det_label"], pred["det_prob"]))
    assert np.isclose(s["pr_auc_drop_d"], average_precision_score(pred["det_label"], pred["det_drop_d"]))
    assert np.isclose(s["mae_severity"], 2.0 * np.abs(pred["sev_pred"] - pred["sev_true"]).mean())
    mse = lambda a: np.mean((a - true) ** 2)
    assert np.isclose(s["skill_severity"], 1 - mse(pred["sev_pred"]) / mse(pred["sev_base"]))
    cens = pred["persistence_censored"]
    c = concordance_index(pred["persistence_true"], pred["persistence_pred"], ~cens)
    cb = concordance_index(pred["persistence_true"], pred["persistence_base"], ~cens)
    assert np.isclose(s["c_persistence"], c) and np.isclose(s["skill_persistence"], (c - cb) / (1 - cb))
    assert np.isclose(s["skill_mean"], np.mean([s["skill_severity"], s["skill_recovery"], s["skill_persistence"]]))
    assert np.isclose(s["selection_score"], np.mean([s["r2_severity"], s["skill_recovery"], s["skill_persistence"]]))


def test_baselines():
    import baselines
    from lifelines import KaplanMeierFitter
    rng = np.random.default_rng(0)
    t, e = rng.exponential(100, 300), rng.random(300) < 0.7
    km = KaplanMeierFitter().fit(t, e)
    assert np.isclose(baselines.km_median(t, e), km.median_survival_time_)
    assert np.isinf(baselines.km_median([1.0, 2.0, 3.0], [True, False, False]))   # survival stays at 2/3
    values = torch.tensor([[0.5, 0.0, 0.2, 0.0]])
    observed = torch.tensor([[True, False, True, True]])
    drop = baselines.detection_drop(values, observed)
    assert drop[0, 0] == baselines.LOW_SCORE and torch.isclose(drop[0, 2], torch.tensor(0.3))
    assert torch.isclose(drop[0, 3], torch.tensor(0.2))
    best = baselines.best_f1_threshold([0.9, 0.8, 0.3, 0.1], [1, 0, 1, 0])
    assert np.isclose(best["f1"], 0.8) and best["threshold"] == 0.3


def test_calendar_channels():
    pixels, fires, arrays = synthetic(4)
    start = dataset.calendar_start("2017-03-28")
    collate = dataset.Collate(STEP, TOL, np.zeros(6, np.float32), np.ones(6, np.float32), 0.0, 1.0, 2, END,
                              calendar_start=start)
    ds = dataset.PixelSeries(pixels, fires, arrays, np.full(4, END), HORIZONS, END, detection="full")
    batch, _ = collate([ds[0]])
    assert batch["x"].shape[2] == 8 and start == 86
    day0 = int(arrays["obs_day"][0])
    angle = 2 * np.pi * ((day0 + 86) % 365.25) / 365.25
    assert np.allclose(batch["x"][0, day0 // STEP, 6:].numpy(), [np.sin(angle), np.cos(angle)], atol=1e-6)


def test_temporal_cell_uses_nothing_from_the_cut_on():
    cell, _, _ = cell_for(120, "temporal")
    for name in ("train_mt", "val_det", "val_reg"):
        cell.datasets[name].set_epoch(1)
        for _, t in cell.loader(name, 64, shuffle=False):
            assert int(t["last_day"].max()) < CELL_CFG["cut_day"]
    for role in ("train", "val"):
        f = cell.frames[role]
        for h in HORIZONS:
            assert (f.loc[f[f"recovery_{h}m_mask"], f"recovery_{h}m_window_end_day"] < CELL_CFG["cut_day"]).all()
        assert ((f.last_fire_day + f.persistence_observed_days)[f.persistence_mask] < CELL_CFG["cut_day"]).all()


@pytest.mark.parametrize("model_name", C.MODELS_COMPARED)
@pytest.mark.parametrize("kind", tuning.KINDS)
def test_trial_runs_on_every_model_and_kind(model_name, kind):
    cell, _, _ = cell_for()
    assert abs(float(cell.feature_mean[3]) - 50) < 2                  # channel standardized with training pixels
    space = tuning.space_for(C.TUNING_SPACE, model_name, kind)
    params = tuning.starting_params(space, C.MODEL_DEFAULTS[model_name], C.TUNING_DEFAULTS)
    params["batch_size"] = 16
    best, history = tuning.train_trial(model_name, kind, params, cell, "cpu", N_STEPS, STEP,
                                       C.MODEL_DEFAULTS[model_name], C.LTAE_CHANNELS_PER_HEAD, 2.0, epochs=2,
                                       eval_every=1, tolerance=0.01, seed=0, grad_clip=1.0, eval_batch_size=32)
    assert len(history) == 2 and np.isfinite(best["pr_auc"])
    assert ("skill_mean" in best) == (kind == "mt")


def test_fit_returns_weights_of_chosen_epoch():
    import losses
    import models
    cell, _, _ = cell_for(40)
    training.set_seed(0)
    model = models.build_model("tempcnn", cell.n_channels, N_STEPS, STEP, C.MODEL_DEFAULTS["tempcnn"])
    det, reg = cell.loader("val_det", 32, shuffle=False), cell.loader("val_reg", 32, shuffle=False)
    history, chosen = training.fit(model, losses.MultiTaskLoss(0.75, 2.0, 0.3), cell.loader("train_mt", 16, True),
                                   det, reg, "cpu", 1e-3, 0.0, 3, [1, 2, 3], lambda h: 0, cell.target_stats, True,
                                   1.0, HORIZONS)
    again = training.scores(training.predict(model, det, reg, "cpu"), cell.target_stats, True, HORIZONS)
    assert chosen == 0 and np.isclose(again["pr_auc"], history[0]["pr_auc"])


def test_study_resumes_from_journal(tmp_path):
    journal = tmp_path / "s.log"
    st = tuning.load_study("det|tempcnn|fold0", journal, 2, 0)
    st.enqueue_trial({"x": 1.0})
    st.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=3)
    again = tuning.load_study("det|tempcnn|fold0", journal, 2, 0)
    assert len(tuning.completed_trials(again)) == 3 and tuning.completed_trials(again)[0].params["x"] == 1.0
    assert isinstance(again.sampler, optuna.samplers.TPESampler)


def test_saved_predictions_map_back_to_pixels(tmp_path):
    import models
    cell, _, fires = cell_for(40)
    model = models.build_model("tempcnn", cell.n_channels, N_STEPS, STEP, C.MODEL_DEFAULTS["tempcnn"])
    pred = training.predict(model, cell.loader("test_det", 7, shuffle=False), cell.loader("test_reg", 7, shuffle=False),
                            "cpu", keep_steps=True)
    training.save_predictions(tmp_path / "p.npz", pred, cell.frames["test"], cell.target_stats)
    z = np.load(tmp_path / "p.npz")
    frame = cell.frames["test"]
    assert np.array_equal(z["pixel_id"], frame.pixel_id.to_numpy())
    # one fire label per burned test pixel, at the step of its detection step
    rows = z["det_pixel"][z["det_label"] > 0.5]
    steps = z["det_step"][z["det_label"] > 0.5]
    burned = frame.index[frame.burned == 1].to_numpy()
    assert np.array_equal(np.sort(rows), burned)
    post = fires.set_index("pixel_id").t_post_day.reindex(frame.pixel_id.to_numpy()[rows]).to_numpy()
    assert np.array_equal(steps, (post // STEP).astype(int))
    assert set(z["reg_pixel"]) == set(burned)                          # one regression sample per burned pixel


def test_position_check_reports_prevalence_free_measures():
    import models
    cell, _, _ = cell_for(120)
    training.set_seed(0)
    model = models.build_model("tempcnn", cell.n_channels, N_STEPS, STEP, C.MODEL_DEFAULTS["tempcnn"])
    out = training.position_check(model, cell, "cpu", batch_size=32)
    for group in out.values():
        if group["fire steps"]:
            assert 0.0 <= group["roc_auc"] <= 1.0
            assert np.isclose(group["lift"], group["pr_auc"] / group["fire share"])


def test_early_stopping_waits_patience_validations_after_the_chosen_epoch():
    pr = [0.30, 0.50, 0.55, 0.54, 0.53, 0.56, 0.52, 0.51, 0.50, 0.49]
    history = [{"epoch": 2 * (k + 1), "pr_auc": p, **_heads(0.2)} for k, p in enumerate(pr)]
    select = tuning.epoch_selector(True, 0.0)
    assert not training.stop_now(5, 2, 3) and training.stop_now(6, 2, 3) and not training.stop_now(10, 2, None)
    chosen, n = tuning.early_stopping_choice(history, select, 3)
    assert (chosen, n) == (5, 9)                     # 0.55 at evaluation 3 is passed at 6; stop 3 evaluations later
    assert tuning.early_stopping_choice(history[:n], select, 3) == (chosen, n)
    assert tuning.early_stopping_choice(history, select, 1) == (2, 4)
    run = {"history": history, "best": {"lambda_reg": 0.5, "n_trainable": 10}}
    history[5].update(train_loss_total=1.0, train_loss_regression=0.4)
    best = tuning.seed_run_scores(run, 3)
    assert best["epoch"] == 12 and best["last_epoch"] == 18 and np.isclose(best["regression_share"], 0.2)


def test_fit_stops_early_and_equals_the_first_epochs_of_the_full_run():
    import losses
    import models
    cell, _, _ = cell_for(40)
    det, reg = cell.loader("val_det", 32, shuffle=False), cell.loader("val_reg", 32, shuffle=False)
    runs = []
    for patience in (None, 2):
        training.set_seed(0)
        model = models.build_model("tempcnn", cell.n_channels, N_STEPS, STEP, C.MODEL_DEFAULTS["tempcnn"])
        runs.append(training.fit(model, losses.MultiTaskLoss(0.75, 2.0, 0.3), cell.loader("train_mt", 16, True),
                                 det, reg, "cpu", 1e-3, 0.0, 5, [1, 2, 3, 4, 5], lambda h: 0, cell.target_stats,
                                 True, 1.0, HORIZONS, progress=False, patience=patience))
    (full, _), (stopped, chosen) = runs
    assert len(full) == 5 and len(stopped) == 3 and chosen == 0
    assert np.allclose([h["pr_auc"] for h in stopped], [h["pr_auc"] for h in full[:3]])
    assert np.allclose([h["train_loss_total"] for h in stopped], [h["train_loss_total"] for h in full[:3]])


def test_thresholds_use_the_head_scores_of_the_rule():
    runs = {"a": [{"pr_auc": p, "r2_severity": r, "skill_recovery": 0.2, "skill_persistence": 0.1,
                   "skill_severity": -5 * r} for p, r in ((0.50, 0.80), (0.52, 0.90), (0.54, 0.85))]}
    t = tuning.thresholds_from_seed_runs(runs)["a"]
    assert np.isclose(t["tolerance"], np.std([0.50, 0.52, 0.54], ddof=1))
    assert np.allclose(t["head_guard"], [np.std([0.80, 0.90, 0.85], ddof=1), 0.0, 0.0])
    assert np.isclose(t["score_tolerance"], np.std([(r + 0.3) / 3 for r in (0.80, 0.90, 0.85)], ddof=1))


def test_reduced_fidelity_keeps_strata_and_restores():
    cell, _, _ = cell_for(200)
    full = len(cell.datasets["train_mt"])
    cell.use_train_fraction(0.3, seed=0)
    assert abs(len(cell.datasets["train_mt"]) / full - 0.3) < 0.05
    cell.use_train_fraction(1.0)
    assert len(cell.datasets["train_mt"]) == full


def test_cached_validation_batches_give_identical_scores_and_follow_the_landcover_setting():
    """Validation batches kept in memory give the same scores as batches collated at every pass; the cache is
    reused across calls and cleared when the land-cover setting changes; with no memory to spare it is abandoned."""
    import models
    cell, _, _ = cell_for(40)
    training.set_seed(0)
    model = models.build_model("tempcnn", cell.n_channels, N_STEPS, STEP, C.MODEL_DEFAULTS["tempcnn"])
    plain = training.predict(model, cell.loader("val_det", 16, shuffle=False),
                             cell.loader("val_reg", 16, shuffle=False), "cpu")
    det = cell.eval_loader("val_det", 16, cache=True, min_free_gb=0)
    reg = cell.eval_loader("val_reg", 16, cache=True, min_free_gb=0)
    first = training.predict(model, det, reg, "cpu")
    assert det.complete and reg.complete and len(det.batches) == len(det.loader)
    second = training.predict(model, cell.eval_loader("val_det", 16, cache=True, min_free_gb=0),
                              cell.eval_loader("val_reg", 16, cache=True, min_free_gb=0), "cpu")
    for out in (first, second):
        assert out.keys() == plain.keys()
        for k in plain:
            assert torch.equal(torch.as_tensor(out[k]), torch.as_tensor(plain[k])), k
    assert cell.eval_loader("val_det", 16, cache=True, min_free_gb=0) is det
    cell.use_landcover(False)
    assert cell.eval_loader("val_det", 16, cache=True, min_free_gb=0) is not det
    full = cell.eval_loader("val_reg", 16, cache=True, min_free_gb=1e9)       # more memory than any machine has
    assert len(list(full)) == len(full.loader) and full.abandoned and not full.batches
    assert len(list(full)) == len(full.loader)


def test_number_of_workers_does_not_change_the_training_batches():
    cell, _, _ = cell_for(40)
    batches = []
    for workers in (0, 2):
        loader = cell.loader("train_mt", 16, shuffle=True, seed=3, num_workers=workers)
        loader.dataset.set_epoch(2)
        batches.append([b["x"] for b, _ in loader])
    assert len(batches[0]) == len(batches[1])
    assert all(torch.equal(a, b) for a, b in zip(*batches))


def test_cell_with_and_without_landcover_channels():
    pixels, fires, arrays = synthetic(60)
    rng = np.random.default_rng(1)
    for y in (2018, 2019, 2020):
        pixels[f"lc_{y}"] = rng.choice([20, 30, 40], len(pixels))
    table = split_table_for(pixels)
    lc = {"classes": [20, 30, 40], "years": [2018, 2019, 2020], "date_start": "2017-03-28"}
    cell = training.CellData(pixels, fires, arrays, splits.cell_roles(table, "fold0", 5),
                             {**CELL_CFG, "temporal": False, "landcover": lc})
    n = arrays["obs_features"].shape[1]
    assert cell.landcover and cell.n_channels == n + 3
    batch, _ = next(iter(cell.loader("val_det", 8, shuffle=False)))
    assert batch["x"].shape[-1] == n + 3 and torch.all(batch["x"][..., n:].sum(-1)[batch["observed"]] == 1)
    cell.use_landcover(False)
    assert not cell.landcover and cell.n_channels == n
    batch, _ = next(iter(cell.loader("val_det", 8, shuffle=False)))
    assert batch["x"].shape[-1] == n


def test_severity_rule_report_recovers_the_linear_relation():
    rng = np.random.default_rng(0)
    runs = [[{"r2_severity": r, "skill_severity": 12.0 * r - 11.0, "skill_recovery": q, "skill_persistence": p}
             for r, q, p in zip(rng.uniform(0.8, 0.9, 10), rng.uniform(0.1, 0.3, 10), rng.uniform(0.1, 0.2, 10))]
            for _ in range(3)]
    rep = tuning.severity_rule_report(runs)
    assert rep["points"] == 30 and np.isclose(rep["slope"], 12.0) and np.isclose(rep["intercept"], -11.0)
    assert np.isclose(sum(rep[f"share_{h}_r2"] for h in ("severity", "recovery", "persistence")), 1.0)
    assert rep["share_severity_skill"] > rep["share_severity_r2"]


class _NanAfter:
    """Loss that returns the loss of `inner` until `calls` batches have been seen, then a non-finite total."""

    def __init__(self, inner, calls):
        self.inner, self.calls, self.n = inner, calls, 0
        self.lambda_reg = inner.lambda_reg

    def __call__(self, out, targets):
        self.n += 1
        loss = self.inner(out, targets)
        if self.n > self.calls:
            loss = dict(loss, total=loss["total"] * float("nan"))
        return loss


def _diverging_trial(monkeypatch, calls, kind="mt"):
    cell, _, _ = cell_for()
    space = tuning.space_for(C.TUNING_SPACE, "tempcnn", kind)
    params = tuning.starting_params(space, C.MODEL_DEFAULTS["tempcnn"], C.TUNING_DEFAULTS)
    params["batch_size"] = 16
    make = tuning.make_criterion
    monkeypatch.setattr(tuning, "make_criterion", lambda *a, **k: _NanAfter(make(*a, **k), calls))
    return tuning.train_trial("tempcnn", kind, params, cell, "cpu", N_STEPS, STEP, C.MODEL_DEFAULTS["tempcnn"],
                              C.LTAE_CHANNELS_PER_HEAD, 2.0, epochs=4, eval_every=1, tolerance=0.01, seed=0,
                              grad_clip=1.0, eval_batch_size=32)


@pytest.mark.parametrize("calls", [3, 10 ** 6])
def test_diverged_trial_has_the_keys_of_a_regular_result_and_fails_in_the_study(monkeypatch, tmp_path, calls):
    cell, _, _ = cell_for()
    regular, _ = _diverging_trial(monkeypatch, 10 ** 6)
    monkeypatch.undo()
    best, history = _diverging_trial(monkeypatch, calls)
    assert set(best) == set(regular)
    if calls == 10 ** 6:
        assert best["diverged"] is False and np.isfinite(best["pr_auc"])
        return
    assert best["diverged"] is True and best["last_epoch"] == 1 and history == []
    assert np.isnan(best["pr_auc"]) and np.isnan(best["selection_score"]) and best["n_trainable"] > 0
    st = tuning.load_study("mt|tempcnn|fold0", tmp_path / "s.log", 2, 0)
    st.optimize(lambda t: (best["pr_auc"], best["selection_score"]), n_trials=1)
    assert st.trials[0].state == optuna.trial.TrialState.FAIL and not tuning.completed_trials(st)


def test_divergence_after_evaluated_epochs_stops_training(monkeypatch):
    cell, _, _ = cell_for()
    n_batches = len(cell.loader("train_mt", 16, True))
    best, history = _diverging_trial(monkeypatch, 2 * n_batches + 1)
    assert best["diverged"] is True and best["last_epoch"] == 3 and len(history) == 2


def test_rerun_candidate_that_diverged_with_a_seed_is_not_eligible():
    th = {"tolerance": 0.02, "head_guard": [0.5, 0.5, 0.5]}
    means = {1: {"pr_auc": 0.51, **_heads(0.4), "diverged": 0.2}, 3: {"pr_auc": 0.50, **_heads(0.25), "diverged": 0.0},
             0: {"pr_auc": 0.50, **_heads(0.1), "diverged": 0.0}}
    assert tuning.select_after_rerun(means, "mt", th, 0) == (3, True)


def test_resumed_study_does_not_repeat_its_start_up_trials(tmp_path):
    journal = tmp_path / "s.log"
    st = tuning.load_study("det|tempcnn|fold0", journal, 8, 42)
    st.enqueue_trial({"x": 0.5})
    st.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=4)
    again = tuning.load_study("det|tempcnn|fold0", journal, 8, 42)
    again.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=3)
    xs = [t.params["x"] for t in again.trials]
    assert len(set(xs)) == len(xs)
