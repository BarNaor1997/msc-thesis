"""Builds the test-inference notebooks 08b (one per group of evaluation cells; GPU) in the folder of OUT."""
import copy
import json
import sys
from pathlib import Path

import nb_common

OUT = sys.argv[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# 08b - Test inference

Inference on the test pixels with the saved weights of the final runs of notebook 07 (kind `mt`), for the three analyses that need predictions the saved files do not hold. Definitions and methods: docstring of `src/inference.py`.

1. **Event-level detection** (every seed): probabilities on every clear step, including the steps within +-3 days of a recorded fire, which the step-level scores leave out. A fire is detected when an acquisition in [fire date - 3 days, t_post] reaches the validation threshold of the run (highest F1 on its validation steps); lag in days from the recorded date; false alarms: acquisitions of unburned test pixels at or above the threshold, per pixel-year up to the end of the KKL records.
2. **Conditional and end-to-end regression** (every seed): the regression heads given the recorded fire date (input ends at t_post, as trained and as scored in 08a) and given the model's own detection (input ends at the first alarm in the window), on the same detected fires.
3. **Grouped permutation importance** (seed 100, three repeats): drop of each primary metric when one input group is permuted: each of the six indices, the land-cover block, the calendar block.

The temporal cell scores fires, alarms and regression samples of the test period (from 1 January 2024) only. Before any analysis the model of every run is checked against its saved test predictions (same probabilities on the scored steps).

**Inputs:** `outputs/final/<cell>/` (notebook 07), `data/processed/model_inputs/` (notebook 05), `splits.parquet`, `outputs/tuning/tuning_selected.json`. **Outputs:** `outputs/tables/08b_*.csv`, `outputs/figures/08b_*.png`. Results are written run by run; a restarted session skips what is done, and a run counts as done only when it is in both the event table and the end-to-end table (a run that is redone replaces its earlier rows). The work is split into three notebooks by evaluation cell: {SESSIONS_LINE}. The three write to the same result tables, so they are run one after another, never at the same time (each session reads a table, adds its rows and writes it back; two sessions writing at once can overwrite each other's rows). Section 4 summarizes all results written so far and lists any run of notebook 07 missing from the tables.
""")

code(nb_common.setup_code("08b").replace("import tuning\n", "import tuning\nimport inference\nimport evaluation as E\n")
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

RUN_CELLS = {RUN_CELLS}
MODELS = list(C.MODELS_COMPARED)
SEEDS = list(C.FINAL["seeds"])
IMPORTANCE_SEED = SEEDS[0]
IMPORTANCE_REPEATS = 3
KIND = "mt"
BS = C.TRAINING["eval_batch_size"]
NW = C.TRAINING["num_workers"]
TOL = C.DATE_TOLERANCE_DAYS
RECORDS_END = meta["records_end_day"]
CUT_DAY = meta["temporal_cut_day"]
N_FEAT = len(C.MODEL_CHANNELS)
GROUPS = ([(name, "between_pixels", [c]) for c, name in enumerate(C.MODEL_CHANNELS)]
          + ([("calendar", "within_series", [N_FEAT, N_FEAT + 1])] if C.CALENDAR_CHANNELS else [])
          + ([("land cover", "pixels", None)] if C.LANDCOVER_CHANNELS else []))
PRIMARY = ["pr_auc", "r2_severity", "r2_recovery_12m", "r2_recovery_24m", "c_persistence"]
OUT_EVENTS = C.TABLES / "08b_event_detection.csv"
OUT_E2E = C.TABLES / "08b_end_to_end.csv"
OUT_IMP = C.TABLES / "08b_importance.csv"


def run_dir(cell_name, model_name, seed, kind=KIND):
    return C.FINAL_DIR / cell_name / f"{kind}_{model_name}_{seed}"


def done_keys(path, cols):
    return set(map(tuple, pd.read_csv(path)[cols].astype(str).to_numpy())) if path.exists() else set()


def append(path, rows):
    new = pd.DataFrame(rows)
    (pd.concat([pd.read_csv(path), new], ignore_index=True) if path.exists() else new).to_csv(path, index=False)


def replace_run(path, rows, cell_name, model_name, seed):
    # the rows of one run, replacing any earlier rows of the same run
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old.cell == cell_name) & (old.model == model_name) & (old.seed == seed))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


print(f"cells {list(RUN_CELLS)} | models {MODELS} | seeds {SEEDS} | importance: seed {IMPORTANCE_SEED}, "
      f"{IMPORTANCE_REPEATS} repeats, groups {[g[0] for g in GROUPS]}")
""")

md(r"""
## 1. Models and data of a cell

The cell is rebuilt as in notebook 07 (controls, targets and standardization of its training pixels) and checked against its `standardization.json`. The model of a run is rebuilt from its `summary.json` and weights; `load_run` also checks it: its probabilities on the scored test steps must equal the saved ones (99.9% of the steps within `check_tolerance` and correlation above 0.999; float16 storage and bfloat16 autocast, possibly on another GPU, leave small differences).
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
    # float16 storage and bfloat16 autocast (possibly on another GPU) leave small differences on single steps
    assert q999 < check_tolerance and np.corrcoef(mine, saved["det_prob"].astype(np.float32))[0, 1] > 0.999, \
        f"the rebuilt model differs from the saved predictions (99.9th percentile {q999:.4f}, max {diff:.4f})"
    val, _ = E.load_predictions(d / "val_predictions.npz")
    threshold = baselines.best_f1_threshold(val["det_prob"], val["det_label"] > 0.5)["threshold"]
    return model, steps, threshold, diff


def test_period_masks(pred, cell_name):
    # detection steps, severity targets and regression samples scored in the cell (temporal: test period only)
    if cell_name != "temporal":
        return None
    cut_step = CUT_DAY // C.STEP_DAYS
    return (pred["det_step"] >= cut_step if "det_step" in pred else None,
            pred["sev_step"] >= cut_step if "sev_step" in pred else None,
            pred["reg_end_day"] >= CUT_DAY if "reg_end_day" in pred else None)


def head_scores(pred, cell, cell_name):
    m = test_period_masks(pred, cell_name)
    if m is not None:
        pred = E.subset(pred, det=m[0], sev=m[1], reg=m[2])
    return training.scores(pred, cell.target_stats, "sev_pred" in pred, cell.cfg["horizons_months"])
""")

md(r"""
## 2. Event-level detection, conditional and end-to-end regression

Per run: the per-fire table gives the first alarm in [fire date - 3, t_post]; the summary (detection rate, median lag, share detected before t_post, false alarms per pixel-year, share of unburned pixels with an alarm) goes to `08b_event_detection.csv`. For the detected fires, the regression heads are scored twice on the same samples: input ending at t_post (conditional) and at the first alarm (end-to-end); `08b_end_to_end.csv`.
""")

code(r"""
def fires_of_frame(cell, role):
    frame = cell.frames[role]
    pos = pd.Series(np.arange(len(frame)), index=frame.pixel_id)
    f = cell.fires_table[cell.fires_table.pixel_id.isin(frame.pixel_id)][["pixel_id", "day", "t_post_day"]].copy()
    f["pos"] = pos.reindex(f.pixel_id).to_numpy()
    return f


def end_days(ds, fire_table, column):
    # (position, index of the fire in ds.fires[position]) -> new end day, for the fires with a value in `column`
    out = {}
    for pos, day, value in fire_table[["pos", "day", column]].itertuples(index=False):
        if pos in ds.fires and np.isfinite(value):
            k = np.flatnonzero(ds.fires[pos][:, 0] == day)
            if len(k):
                out[(int(pos), int(k[0]))] = float(value)
    return out


ev_done = done_keys(OUT_EVENTS, ["cell", "model", "seed"]) & done_keys(OUT_E2E, ["cell", "model", "seed"])
for cell_name in RUN_CELLS:
    todo = [(m, s) for m in MODELS for s in SEEDS if (cell_name, m, str(s)) not in ev_done
            and (run_dir(cell_name, m, s) / "summary.json").exists()]
    waiting = [(m, s) for m in MODELS for s in SEEDS if not (run_dir(cell_name, m, s) / "summary.json").exists()]
    print(f"{cell_name}: {len(todo)} runs to do" + (f" | not finished in 07: {waiting}" if waiting else ""))
    if not todo:
        continue
    cell = None
    gc.collect()
    cell = cell_data(table, cell_name)
    check_cell(cell, cell_name)
    frame = cell.frames["test"]
    fires_test = fires_of_frame(cell, "test")
    burned = frame.burned.to_numpy(bool)
    from_day = CUT_DAY if cell_name == "temporal" else None
    ds_reg = cell.datasets["test_reg"]
    for model_name, seed in todo:
        t0 = time.time()
        model, steps, threshold, diff = load_run(cell, cell_name, model_name, seed)
        steps["day"] = inference.step_acquisition_day(steps["pixel"], steps["step"], frame, arrays["obs_day"],
                                                      C.STEP_DAYS)
        per_fire, summ = inference.event_detection(steps, fires_test, threshold, burned, TOL, RECORDS_END, from_day)
        e2e_rows = []
        for mode, column in (("conditional", "t_post_day"), ("end_to_end", "first_alarm_day")):
            ends = end_days(ds_reg, per_fire[per_fire.detected], column)
            with inference.regression_ends(ds_reg, ends):
                pred = training.predict(model, None, cell.loader("test_reg", BS, shuffle=False, num_workers=NW),
                                        DEVICE)
            sc = training.scores(pred, cell.target_stats, True, cell.cfg["horizons_months"])
            e2e_rows.append({"cell": cell_name, "model": model_name, "seed": seed, "mode": mode,
                             "n_samples": len(ends), **{k: sc.get(k, np.nan) for k in PRIMARY[1:] + [
                                 "n_recovery_12m", "n_recovery_24m", "n_persistence", "mae_severity"]}})
        replace_run(OUT_E2E, e2e_rows, cell_name, model_name, seed)
        replace_run(OUT_EVENTS, [{"cell": cell_name, "model": model_name, "seed": seed, "threshold": threshold,
                                  "check_max_diff": diff, **summ}], cell_name, model_name, seed)
        print(f"{cell_name} {model_name} {seed}: detection rate {summ['detection_rate']:.3f}, false alarms "
              f"{summ['false_alarms_per_pixel_year']:.4f} per pixel-year, median lag {summ['lag_median_days']:.0f} d"
              f" | end-to-end r2 severity {e2e_rows[1]['r2_severity']:.3f} (conditional "
              f"{e2e_rows[0]['r2_severity']:.3f}) | {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
""")

md(r"""
## 3. Grouped permutation importance

Seed `IMPORTANCE_SEED`, kind `mt`, every model of the cell. Reference: the scores of the unpermuted inputs through the same path. Index channels are permuted among the pixels observed at the same step, in batches drawn in random order; the calendar channels among the clear steps of each series; the land-cover codes between pixels (`src/inference.py`). Drop = reference - permuted, per primary metric and repeat; `08b_importance.csv`.
""")

code(r"""
imp_done = done_keys(OUT_IMP, ["cell", "model", "group", "repeat"])


def permuted_scores(model, cell, cell_name, group, mode, channels, repeat):
    seed = 1000 + repeat
    det = cell.loader("test_det", BS, shuffle=True, seed=seed, num_workers=NW)
    reg = cell.loader("test_reg", BS, shuffle=True, seed=seed, num_workers=NW)
    if mode == "pixels":
        with inference.permuted_landcover([cell.datasets["test_det"], cell.datasets["test_reg"]], seed):
            pred = training.predict(model, det, reg, DEVICE, keep_steps=True)
    else:
        pred = training.predict(model, inference.PermutedBatches(det, channels, mode, seed),
                                inference.PermutedBatches(reg, channels, mode, seed), DEVICE, keep_steps=True)
    return head_scores(pred, cell, cell_name)


for cell_name in RUN_CELLS:
    todo = [m for m in MODELS if any((cell_name, m, g[0], str(r)) not in imp_done
                                     for g in GROUPS for r in range(IMPORTANCE_REPEATS))
            and (run_dir(cell_name, m, IMPORTANCE_SEED) / "summary.json").exists()]
    print(f"{cell_name}: importance of {todo or 'no model left'}")
    if not todo:
        continue
    if globals().get("cell") is None or getattr(cell, "_name", None) != cell_name:
        cell = None
        gc.collect()
        cell = cell_data(table, cell_name)
        check_cell(cell, cell_name)
    cell._name = cell_name
    for model_name in todo:
        t0 = time.time()
        model, _, _, _ = load_run(cell, cell_name, model_name, IMPORTANCE_SEED)
        ref = head_scores(training.predict(model, cell.loader("test_det", BS, shuffle=False, num_workers=NW),
                                           cell.loader("test_reg", BS, shuffle=False, num_workers=NW), DEVICE,
                                           keep_steps=True), cell, cell_name)
        rows = []
        for group, mode, channels in GROUPS:
            for repeat in range(IMPORTANCE_REPEATS):
                if (cell_name, model_name, group, str(repeat)) in imp_done:
                    continue
                sc = permuted_scores(model, cell, cell_name, group, mode, channels, repeat)
                rows.append({"cell": cell_name, "model": model_name, "seed": IMPORTANCE_SEED, "group": group,
                             "repeat": repeat, **{f"ref_{k}": ref[k] for k in PRIMARY},
                             **{f"perm_{k}": sc[k] for k in PRIMARY},
                             **{f"drop_{k}": ref[k] - sc[k] for k in PRIMARY}})
            print(f"  {cell_name} {model_name} {group}: drop of PR-AUC "
                  f"{np.mean([r['drop_pr_auc'] for r in rows if r['group'] == group]):.4f} | "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        append(OUT_IMP, rows)
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
""")

md(r"""
## 4. Summary

All results written so far (all three notebooks). Event-level detection and end-to-end: mean and SD over the seeds per cell; across the spatial folds, the corrected interval of `src/evaluation.py` (as in 08a). Importance: mean drop over the repeats per cell and model, then mean and corrected interval over the spatial folds; the temporal cell apart.
""")

code(r"""
_roles = [splits.cell_roles(table, c, C.N_FOLDS) for c in C.EVALUATION_CELLS if c != "temporal"]
RATIO = float(np.mean([(r == "test").sum() / (r == "train").sum() for r in _roles]))   # n_test / n_train


def fold_interval(frame_, value_cols, by):
    rows = []
    sp = frame_[frame_.cell != "temporal"]
    for key, g in sp.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        for col in value_cols:
            v = g.groupby("cell")[col].mean()
            rows.append({**dict(zip(by, key)), "metric": col, **E.corrected_interval(v.to_numpy(),
                                                                                    test_train_ratio=RATIO)})
    return pd.DataFrame(rows)


ALL_CELLS = [f"fold{i}" for i in range(C.N_FOLDS)] + ["temporal"]
finished = [(c_, m_, str(s_)) for c_ in ALL_CELLS for m_ in MODELS for s_ in SEEDS
            if (run_dir(c_, m_, s_) / "summary.json").exists()]
for path in (OUT_EVENTS, OUT_E2E):
    held = done_keys(path, ["cell", "model", "seed"])
    missing = [k for k in finished if k not in held]
    print(f"{path.name}: {len(held)} runs of {len(finished)} finished in 07"
          + (f"; missing: {missing}" if missing else ""))
if OUT_EVENTS.exists():
    ev = pd.read_csv(OUT_EVENTS)
    cols = ["detection_rate", "lag_median_days", "share_detected_before_t_post", "false_alarms_per_pixel_year",
            "share_unburned_with_alarm"]
    print("largest difference of a rebuilt model from its saved predictions:", round(ev.check_max_diff.max(), 4))
    print(ev.groupby(["model", "cell"])[cols].agg(["mean", "std"]).round(4).to_string())
    t = fold_interval(ev.groupby(["model", "cell", "seed"])[cols].mean().reset_index(), cols, ["model"])
    t.to_csv(C.TABLES / "08b_event_detection_intervals.csv", index=False)
    print(t.round(4).to_string(index=False))
if OUT_E2E.exists():
    e2e = pd.read_csv(OUT_E2E)
    w = e2e.pivot_table(index=["cell", "model", "seed"], columns="mode", values=PRIMARY[1:]).reset_index()
    print(e2e.groupby(["model", "mode"])[PRIMARY[1:] + ["n_samples"]].mean().round(3).to_string())
    diffs = pd.DataFrame({"cell": w.cell, "model": w.model, "seed": w.seed,
                          **{k: w[(k, "end_to_end")] - w[(k, "conditional")] for k in PRIMARY[1:]}})
    t = fold_interval(diffs, PRIMARY[1:], ["model"])
    t.to_csv(C.TABLES / "08b_end_to_end_intervals.csv", index=False)
    print("end-to-end minus conditional, spatial folds:\n", t.round(4).to_string(index=False))
if OUT_IMP.exists():
    imp = pd.read_csv(OUT_IMP)
    drops = [f"drop_{k}" for k in PRIMARY]
    per = imp.groupby(["cell", "model", "group"])[drops].mean().reset_index()
    t = fold_interval(per, drops, ["model", "group"])
    t.to_csv(C.TABLES / "08b_importance_intervals.csv", index=False)
    print(per[per.cell == "temporal"].round(4).to_string(index=False))
    sp_mean = t.pivot_table(index="group", columns=["model", "metric"], values="mean")
    fig, axes = plt.subplots(1, len(PRIMARY), figsize=(3.2 * len(PRIMARY), 3.6), sharey=True)
    groups = [g[0] for g in GROUPS]
    for ax, k in zip(axes, PRIMARY):
        for j, (model_name, color) in enumerate(zip(MODELS, ("#1f4e79", "#7f9fbf", "#000000"))):
            s = t[(t.model == model_name) & (t.metric == f"drop_{k}")].set_index("group").reindex(groups)
            y = np.arange(len(groups)) + (j - 1) * 0.25
            ax.barh(y, s["mean"], height=0.22, color=color, label=model_name)
            ax.errorbar(s["mean"], y, xerr=[s["mean"] - s["low"], s["high"] - s["mean"]], fmt="none",
                        ecolor="#555555", lw=0.8)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.set_title(k, fontsize=9); ax.set_xlabel("drop when permuted")
    axes[0].set_yticks(np.arange(len(groups))); axes[0].set_yticklabels(groups); axes[0].invert_yaxis()
    axes[0].legend(fontsize=7)
    fig.suptitle("Grouped permutation importance, spatial folds (mean, 95% corrected interval)", fontsize=10)
    fig.tight_layout(); save(fig, "importance")
""")

SESSIONS = {
    "08b1_test_inference_1": ("cells fold0 and fold1", ["fold0", "fold1"]),
    "08b2_test_inference_2": ("cells fold2 and fold3", ["fold2", "fold3"]),
    "08b3_test_inference_3": ("cells fold4 and temporal", ["fold4", "temporal"]),
}
sessions_line = "; ".join(f"{stem.split('_')[0]}, {title}" for stem, (title, _) in SESSIONS.items())
for stem, (title, run_cells) in SESSIONS.items():
    nb_cells = copy.deepcopy(cells)
    for c in nb_cells:
        c["source"] = (c["source"].replace("# 08b - Test inference", f"# {stem.split('_')[0]} - Test inference: {title}")
                       .replace("{SESSIONS_LINE}", sessions_line).replace("{RUN_CELLS}", repr(run_cells)))
    nb = {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}, "colab": {"provenance": []},
                                          "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    path = Path(OUT).parent / f"{stem}.ipynb"
    json.dump(nb, open(path, "w"), indent=1, ensure_ascii=False)
    print("written", path, len(nb_cells), "cells")
