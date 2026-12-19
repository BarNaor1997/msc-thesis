"""Builds notebook 08d (operational prediction points on the test pixels of the spatial cells; GPU) at OUT."""
import json
import sys

import nb_common

OUT = sys.argv[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# 08d - Operational prediction points

The regression heads of the final runs of notebook 07 (kind `mt`, seed 100) on the test pixels of the five spatial cells, at two sets of prediction points:

- **Recorded:** the t_post of every recorded fire of a test pixel (the prediction point of training and of 08a). Severity is predicted at every recorded fire, also where its target is undefined.
- **Model:** the first alarm of every alarm event of the model, on any test pixel, burned or not. Alarms are the acquisitions at or above the validation threshold of the run (highest F1 on its validation steps) up to the end of the KKL records; an alarm less than `MAX_GAP_DAYS` days after the previous alarm of the pixel belongs to the same event.

This is the output of the system as it would run on an area without fire records. The predictions at points without a recorded fire have no target and are not scored; they are described in notebook 09 (section 14) next to the predictions at the recorded points. Analysis added after the test results (post hoc). Definitions: docstring of `src/inference.py` (operational prediction points).

Checks: the rebuilt model of every run reproduces its saved test probabilities (as in 08b); its event-level detection equals that of 08b for the same run; its recovery and persistence at the recorded points equal the saved predictions of notebook 07 on the same samples.

**Inputs:** `outputs/final/<cell>/` (notebook 07), `data/processed/model_inputs/` (notebook 05), `splits.parquet`, `outputs/tuning/tuning_selected.json`, `outputs/tables/08b_event_detection.csv`. **Outputs:** `outputs/tables/08d_points/<model>_<cell>.parquet` (one row per prediction point), `outputs/tables/08d_points/alarms_<model>_<cell>.parquet`, `outputs/tables/08d_runs.csv`, `outputs/tables/08d_event_gap_sensitivity.csv`. Results are written run by run; a restarted session skips what is done. Runtime: GPU, about 3 minutes per run and a few minutes to build each cell.
""")

code(nb_common.setup_code("08d").replace("import tuning\n", "import tuning\nimport inference\nimport evaluation as E\n")
     .replace("for m in (C, dataset, models, losses, splits, baselines, training, tuning):",
              "for m in (C, dataset, models, losses, splits, baselines, training, tuning, inference, E):"))

code(r"""
import importlib.metadata as md_
import platform
print("python", platform.python_version(), "|", ", ".join(
    f"{p} {md_.version(p)}" for p in ("torch", "numpy", "pandas", "scikit-learn", "lifelines")))
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

SELECTED = json.loads((C.TUNING_DIR / "tuning_selected.json").read_text())
assert SELECTED["cell_cfg"] == json.loads(json.dumps({k: v for k, v in CELL_CFG.items() if k != "num_workers"})), \
    "the settings of the cells differ from those of the final runs"
table = pd.read_parquet(C.SPLITS_FILE)
assert table.pixel_id.tolist() == pixels.pixel_id.tolist(), "split table and kept pixels differ"

RUN_CELLS = [f"fold{i}" for i in range(C.N_FOLDS)]
MODELS = list(C.MODELS_COMPARED)
SEED = C.FINAL["seeds"][0]
MAX_GAP_DAYS = 60                         # an alarm less than this after the previous one continues the event
GAP_SENSITIVITY = (30, 60, 120)           # event counts reported at these gaps
KIND = "mt"
BS = C.TRAINING["eval_batch_size"]
NW = C.TRAINING["num_workers"]
TOL = C.DATE_TOLERANCE_DAYS
RECORDS_END = meta["records_end_day"]
HORIZONS = list(C.RECOVERY_HORIZONS_MONTHS)
OUT_DIR = C.TABLES / "08d_points"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_RUNS = C.TABLES / "08d_runs.csv"
EVENTS_08B = C.TABLES / "08b_event_detection.csv"


def run_dir(cell_name, model_name, seed, kind=KIND):
    return C.FINAL_DIR / cell_name / f"{kind}_{model_name}_{seed}"


def append(path, rows):
    new = pd.DataFrame(rows)
    (pd.concat([pd.read_csv(path), new], ignore_index=True) if path.exists() else new).to_csv(path, index=False)


print(f"cells {RUN_CELLS} | models {MODELS} | seed {SEED} | events: gap < {MAX_GAP_DAYS} days | "
      f"alarms up to day {RECORDS_END} (end of the KKL records)")
""")

md(r"""
## 1. Models and data of a cell

As in notebook 08b: the cell is rebuilt as in notebook 07 and checked against its `standardization.json`; the model of a run is rebuilt from its `summary.json` and weights and must reproduce its saved probabilities on the scored test steps (99.9% of the steps within 0.01 and correlation above 0.999; float16 storage and bfloat16 autocast leave small differences). The threshold of a run is the highest-F1 threshold on its validation steps, as in 08a and 08b.
""")

code(r"""
def check_cell(cell, cell_name):
    ref = json.loads((C.FINAL_DIR / cell_name / "standardization.json").read_text())
    assert np.allclose(cell.feature_mean, ref["feature_mean"], rtol=1e-5, atol=1e-6) and \
        np.allclose(cell.feature_sd, ref["feature_sd"], rtol=1e-5, atol=1e-6), "input standardization differs from 07"
    for k, v in ref["target_stats"].items():
        assert np.allclose(cell.target_stats[k], v, rtol=1e-6), f"standardization of {k} differs from 07"
    assert {r: len(f) for r, f in cell.frames.items()} == ref["n_pixels"], "pixels of the roles differ from 07"


def load_run(cell, cell_name, model_name, seed, check_tolerance=0.01):
    d = run_dir(cell_name, model_name, seed)
    s = json.loads((d / "summary.json").read_text())
    cell.use_landcover(s["landcover_channels"])
    assert cell.n_channels == s["n_channels"]
    model = models.build_model(model_name, cell.n_channels, C.N_GRID_STEPS, C.STEP_DAYS, s["model_hparams"],
                               len(C.RECOVERY_HORIZONS_MONTHS)).to(DEVICE)
    model.load_state_dict(torch.load(d / "model.pt", map_location=DEVICE))
    model.eval()
    steps = inference.predict_all_steps(model, cell.loader("test_det", BS, shuffle=False, num_workers=NW), DEVICE)
    saved, _ = E.load_predictions(d / "test_predictions.npz")
    mine = steps["prob"][steps["scored"]]
    assert len(mine) == len(saved["det_prob"]), "scored steps differ from the saved test predictions"
    gap = np.abs(mine - saved["det_prob"].astype(np.float32))
    diff, q999 = float(gap.max()), float(np.quantile(gap, 0.999))
    assert q999 < check_tolerance and np.corrcoef(mine, saved["det_prob"].astype(np.float32))[0, 1] > 0.999, \
        f"the rebuilt model differs from the saved predictions (99.9th percentile {q999:.4f}, max {diff:.4f})"
    val, _ = E.load_predictions(d / "val_predictions.npz")
    threshold = baselines.best_f1_threshold(val["det_prob"], val["det_label"] > 0.5)["threshold"]
    return model, steps, threshold, diff, saved


def fires_of_frame(cell, role):
    frame = cell.frames[role]
    pos = pd.Series(np.arange(len(frame)), index=frame.pixel_id)
    f = cell.fires_table[cell.fires_table.pixel_id.isin(frame.pixel_id)][["pixel_id", "day", "t_post_day"]].copy()
    f["pos"] = pos.reindex(f.pixel_id).to_numpy()
    return f.reset_index(drop=True)
""")

md(r"""
## 2. Prediction points of every run

For each cell and model: the alarm events of the run, then the heads at the two sets of points. Recorded points: every recorded fire of a test pixel with a t_post within the series of its role (as the regression samples of 07). Model points: the first alarm of every event. Each output row is one prediction point: `population` (`recorded` or `model`), `pixel_id`, `burned`, `event_day` (recorded fire date, or first alarm), `point_day`, `last` (last point of the pixel, which carries recovery and persistence), the four heads in target units (severity and recovery in NBR units of D, persistence in log days), and for model points the number of alarms, the last alarm and `matches_record` (an alarm in [fire date - 3 days, t_post] of a recorded fire of the pixel, the window of 08b).

Checks of every run: event-level detection equal to 08b (same model, threshold and steps); recovery and persistence at the recorded last points equal to the saved test predictions of 07 (99.9% of the samples within 2% of the target SD).
""")

code(r"""
ref_08b = pd.read_csv(EVENTS_08B) if EVENTS_08B.exists() else None
done = set(map(tuple, pd.read_csv(OUT_RUNS)[["cell", "model"]].astype(str).to_numpy())) if OUT_RUNS.exists() else set()


def heads_at(model, cell, frame, ds_reg, points):
    # predictions of the heads at the given points (pos, point_day) of the test frame
    cell.datasets["points"] = inference.point_samples(frame, points, ds_reg.arrays, ds_reg.label_end, HORIZONS,
                                                      RECORDS_END)
    try:
        pred = training.predict(model, None, cell.loader("points", BS, shuffle=False, num_workers=NW), DEVICE)
    finally:
        cell.datasets.pop("points")
    return inference.point_predictions(pred, cell.target_stats, HORIZONS, C.STEP_DAYS)


def check_against_07(rec, saved, target_stats):
    # recovery and persistence of the recorded last points against the saved test predictions of 07
    s = pd.DataFrame({"pos": np.asarray(saved["reg_pixel"], np.int64), "point_day": np.asarray(saved["reg_end_day"], np.int64),
                      "last": np.asarray(saved["reg_last_fire"], bool),
                      "p07": np.asarray(saved["persistence_pred"], float) * target_stats["persistence_log_days"][1]
                      + target_stats["persistence_log_days"][0]})
    for i, h in enumerate(HORIZONS):
        st_ = target_stats[f"recovery_{h}m"]
        s[f"r07_{h}"] = np.asarray(saved["recovery_pred"], float).reshape(len(s), -1)[:, i] * st_[1] + st_[0]
    m = rec[rec["last"]].merge(s[s["last"]], on=["pos", "point_day"], how="inner")
    assert len(m) >= 0.99 * int(s["last"].sum()), f"recorded last points missing: {len(m)} of {int(s['last'].sum())}"
    worst = 0.0
    for col, ref, key in [("persistence_pred", "p07", "persistence_log_days")] + \
            [(f"recovery_{h}m_pred", f"r07_{h}", f"recovery_{h}m") for h in HORIZONS]:
        q = float(np.quantile(np.abs(m[col] - m[ref]), 0.999) / target_stats[key][1])
        worst = max(worst, q)
    assert worst < 0.02, f"recorded points differ from the saved predictions of 07 ({worst:.4f} of the target SD)"
    return worst, len(m)


for cell_name in RUN_CELLS:
    todo = [m for m in MODELS if (cell_name, m) not in done and (run_dir(cell_name, m, SEED) / "summary.json").exists()]
    print(f"{cell_name}: {len(todo)} runs to do")
    if not todo:
        continue
    cell = None
    gc.collect()
    cell = cell_data(table, cell_name)
    check_cell(cell, cell_name)
    frame = cell.frames["test"]
    ds_reg = cell.datasets["test_reg"]
    fires_test = fires_of_frame(cell, "test")
    burned = frame.burned.to_numpy(bool)
    label_end = ds_reg.label_end
    rec_points = fires_test[fires_test.t_post_day.notna()].copy()
    rec_points = rec_points[rec_points.t_post_day.to_numpy() <= label_end[rec_points.pos.to_numpy()]]
    rec_points = rec_points.rename(columns={"t_post_day": "point_day", "day": "event_day"})
    for model_name in todo:
        t0 = time.time()
        model, steps, threshold, diff, saved = load_run(cell, cell_name, model_name, SEED)
        steps["day"] = inference.step_acquisition_day(steps["pixel"], steps["step"], frame, arrays["obs_day"],
                                                      C.STEP_DAYS)
        _, summ = inference.event_detection(steps, fires_test, threshold, burned, TOL, RECORDS_END)
        if ref_08b is not None:
            r = ref_08b[(ref_08b.cell == cell_name) & (ref_08b.model == model_name) & (ref_08b.seed == SEED)]
            if len(r):
                assert np.isclose(r.detection_rate.iloc[0], summ["detection_rate"], atol=0.01) and \
                    np.isclose(r.false_alarms_per_pixel_year.iloc[0], summ["false_alarms_per_pixel_year"],
                               rtol=0.05), "event-level detection differs from 08b"
        alarms, events = inference.alarm_events(steps, threshold, RECORDS_END, MAX_GAP_DAYS)
        events["matches_record"] = inference.match_recorded(alarms, events, fires_test, TOL)
        rec = heads_at(model, cell, frame, ds_reg, rec_points[["pos", "point_day"]])
        worst, n_check = check_against_07(rec, saved, cell.target_stats)
        rec = rec.merge(rec_points[["pos", "point_day", "event_day"]].drop_duplicates(["pos", "point_day"]),
                        on=["pos", "point_day"], how="left")
        mod_points = events.rename(columns={"first_alarm_day": "point_day"})
        mod = heads_at(model, cell, frame, ds_reg, mod_points[["pos", "point_day"]])
        mod = mod.merge(mod_points[["pos", "point_day", "event", "last_alarm_day", "n_alarms", "matches_record"]],
                        on=["pos", "point_day"], how="left")
        mod["event_day"] = mod.point_day
        out = pd.concat([rec.assign(population="recorded"), mod.assign(population="model")], ignore_index=True)
        out["pixel_id"] = frame.pixel_id.to_numpy()[out.pos.to_numpy()]
        out["burned"] = burned[out.pos.to_numpy()]
        out["cell"], out["model"], out["seed"], out["threshold"] = cell_name, model_name, SEED, threshold
        out.drop(columns="pos").to_parquet(OUT_DIR / f"{model_name}_{cell_name}.parquet", index=False)
        alarms.assign(pixel_id=frame.pixel_id.to_numpy()[alarms.pos.to_numpy()]).drop(columns="pos").to_parquet(
            OUT_DIR / f"alarms_{model_name}_{cell_name}.parquet", index=False)
        ev_px = events[events["last"]]
        append(OUT_RUNS, [{
            "cell": cell_name, "model": model_name, "seed": SEED, "threshold": threshold, "check_max_diff": diff,
            "check_07_q999_sd": worst, "check_07_samples": n_check, "detection_rate": summ["detection_rate"],
            "false_alarms_per_pixel_year": summ["false_alarms_per_pixel_year"], "alarms": len(alarms),
            "events": len(events), "events_matching_a_record": int(events.matches_record.sum()),
            "pixels_with_an_event": len(ev_px), "burned_pixels_with_an_event": int(burned[ev_px.pos.to_numpy()].sum()),
            "unburned_pixels_with_an_event": int((~burned[ev_px.pos.to_numpy()]).sum()),
            "recorded_points": int((out.population == "recorded").sum()),
            "minutes": (time.time() - t0) / 60}])
        print(f"{cell_name} {model_name}: threshold {threshold:.3f} | {len(alarms):,} alarms in {len(events):,} events "
              f"({int(events.matches_record.sum()):,} on a recorded fire) on {len(ev_px):,} pixels "
              f"({int((~burned[ev_px.pos.to_numpy()]).sum()):,} unburned) | recorded points {len(rec):,} | check vs 07 "
              f"{worst:.4f} SD | {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
""")

md(r"""
## 3. Summary

Runs of the five spatial cells, and the number of events at other gaps between alarms (`GAP_SENSITIVITY`), from the saved alarms: how much the grouping of alarms changes the number of model points.
""")

code(r"""
runs_ = pd.read_csv(OUT_RUNS)
print(runs_.drop(columns=["seed"]).round(4).to_string(index=False))
rows = []
for r in runs_.itertuples(index=False):
    a = pd.read_parquet(OUT_DIR / f"alarms_{r.model}_{r.cell}.parquet").sort_values(["pixel_id", "alarm_day"])
    gap = a.groupby("pixel_id").alarm_day.diff()
    for g in GAP_SENSITIVITY:
        rows.append({"cell": r.cell, "model": r.model, "gap_days": g, "events": int((gap.isna() | (gap >= g)).sum())})
gs = pd.DataFrame(rows)
gs.to_csv(C.TABLES / "08d_event_gap_sensitivity.csv", index=False)
print("\nevents at each gap (sum of the spatial cells):")
print(gs.pivot_table(index="model", columns="gap_days", values="events", aggfunc="sum").to_string())
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []},
                                   "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), indent=1, ensure_ascii=False)
print("written", OUT, len(cells), "cells")
