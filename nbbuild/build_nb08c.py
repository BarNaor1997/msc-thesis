"""Builds notebook 08c (persistence against a baseline that knows the month of the fire; CPU) in the folder of OUT."""
import json
import sys
from pathlib import Path

OUT = sys.argv[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# 08c - Persistence against the month of the fire

**Question.** The return of D to the level before the first fire falls mostly in November to March (notebook 08a, section 1.5): the vegetation of the study area grows back with the winter rains, and most fires burn in the dry season. The number of days to the return therefore depends on the month of the fire as well as on the recovery of the pixel. The persistence baseline of notebooks 06-08 (Kaplan-Meier median of the training pixels by land-cover class and severity quartile, `src/baselines.py`) does not know the month of the fire; the models do (calendar channels, and an input that ends at t_post). This notebook measures how much of the concordance of the persistence head the month of the fire alone explains.

**Baselines** (fitted on the training pixels of each evaluation cell, like the baseline of `src/baselines.py`; Kaplan-Meier median of the standardized log days, censored pixels as right-censored times; a median that does not exist is set above every finite median):
- `class_severity`: the baseline of notebooks 06-08 (land-cover class of the first fire x severity quartile of the last fire), as saved with the predictions of notebook 07.
- `month`: month of the last fire (12 groups).
- `month_class_severity`: month of the last fire x land-cover class of the first fire x severity quartile of the last fire; a group with fewer than `baselines.MIN_GROUP` training pixels takes the `month` baseline.

**Scores** on the regression samples scored in notebook 08a (the last-fire samples with a defined persistence; temporal cell: samples whose end day is on or after 1 January 2024), for every run of kinds `mt` and `mt_nolc`:
- Harrell's C-index of the model and of each baseline (`lifelines.utils.concordance_index`, as in `src/training.scores`), and the skill of the model against each baseline, (C - C_base) / (1 - C_base).
- C-index **within the month of the fire**: the C-index computed separately in each month of the last fire and averaged with the number of comparable pairs of each month as weights (pairs of samples of different months are not compared), for the model and for the `class_severity` baseline. A model whose concordance comes from the calendar alone has a within-month C-index near 0.5.

Fold values are means over the seeds; across the five spatial folds, the mean and the corrected interval of `src/evaluation.py`; the differences model - baseline are paired by fold. The temporal cell is reported apart. No model is trained or run: the targets of each cell are rebuilt as in notebook 07 (`src/dataset.build_targets` with the controls of its training pixels) and checked against the targets saved with the test predictions.

**Inputs:** `data/processed/model_inputs/` (notebook 05), `splits.parquet`, `outputs/final/<cell>/` (notebook 07). **Outputs:** `outputs/tables/08c_persistence_month_runs.csv` (one row per run; a restarted session skips the cells already written), `outputs/tables/08c_persistence_month_summary.csv`, `outputs/tables/08c_persistence_month_tests.csv`, `outputs/tables/08c_persistence_by_fire_month.csv`.
""")

code(r"""
from google.colab import drive
drive.mount("/content/drive")
!pip -q install lifelines

import sys
sys.path.insert(0, "/content/drive/MyDrive/thesis_final/src")
import importlib
import config as C
import dataset
import splits
import baselines
import evaluation as E
for m in (C, dataset, splits, baselines, E):
    importlib.reload(m)

import gc
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

C.TABLES.mkdir(parents=True, exist_ok=True)
IN = C.MODEL_INPUTS_DIR
meta = json.loads((IN / "model_inputs.json").read_text())
CUT_DAY, SERIES_END = meta["temporal_cut_day"], meta["series_end_day"]
START = pd.Timestamp(C.DATE_START)
HORIZONS = list(C.RECOVERY_HORIZONS_MONTHS)
TARGET_CFG = {"tol": C.DATE_TOLERANCE_DAYS, "horizons_months": HORIZONS, "n_consecutive": C.RETURN_CONSECUTIVE,
              "max_gap_days": C.PERSISTENCE_MAX_GAP_DAYS}
KINDS = ["mt", "mt_nolc"]
MODELS = list(C.MODELS_COMPARED)
SEEDS = list(C.FINAL["seeds"])
SPATIAL = [c for c in C.EVALUATION_CELLS if c != "temporal"]
OUT_RUNS = C.TABLES / "08c_persistence_month_runs.csv"
OUT_SAMPLES = C.TABLES / "08c_persistence_test_samples.csv"

# The day of every clear acquisition and the D arrays of each cell are read from the local disk of the runtime
LOCAL = Path("/content/model_inputs_08c")
LOCAL.mkdir(exist_ok=True)


def local_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, dst)


local_copy(IN / "obs_day.npy", LOCAL / "obs_day.npy")
arrays = {"obs_day": np.load(LOCAL / "obs_day.npy", mmap_mode="r")}
pixels_all = pd.read_parquet(IN / "pixels.parquet")
pixels = pixels_all[pixels_all.excluded.isna()].reset_index(drop=True)
fires = pd.read_parquet(IN / "fires.parquet")
table = pd.read_parquet(C.SPLITS_FILE)
assert table.pixel_id.tolist() == pixels.pixel_id.tolist(), "split table and kept pixels differ"
print(f"kept pixels {len(pixels):,} ({int(pixels.burned.sum()):,} burned) | temporal cut day {CUT_DAY} | "
      f"kinds {KINDS} | models {MODELS} | seeds {SEEDS}")
""")

md(r"""
## 1. Targets of a cell and the baselines

`cell_targets` rebuilds the pixels, targets and baselines of a cell exactly as `src/training.CellData` does (the same pixels, label ends, `dataset.build_targets` and `baselines.regression_baselines`), without the samples, and checks the standardization of the targets against the `standardization.json` of notebook 07.
""")

code(r"""
def cell_targets(cell_name):
    folder = LOCAL / dataset.CONTROLS_SUBDIR / cell_name
    for name in dataset.CONTROL_ARRAYS:
        local_copy(IN / dataset.CONTROLS_SUBDIR / cell_name / f"{name}.npy", folder / f"{name}.npy")
    p, f, a = dataset.cell_inputs(IN, cell_name, pixels, fires, arrays, array_folder=LOCAL)
    roles = np.asarray(splits.cell_roles(table, cell_name, C.N_FOLDS), dtype=object)
    used = np.isin(roles, ("train", "val", "test"))
    px, roles = p[used].reset_index(drop=True), roles[used]
    label_end = dataset.label_end_day(roles, cell_name == "temporal", CUT_DAY, SERIES_END)
    px, stats = dataset.build_targets(px, f, a, roles, label_end, TARGET_CFG)
    train = roles == "train"
    px = baselines.regression_baselines(px, train & px.regression_sample.to_numpy(bool), HORIZONS)
    ref = json.loads((C.FINAL_DIR / cell_name / "standardization.json").read_text())
    assert np.allclose(stats["persistence_log_days"], ref["target_stats"]["persistence_log_days"], rtol=1e-6), \
        "standardization of persistence differs from notebook 07"
    return px, roles, stats


def fire_month(day):
    return (START + pd.to_timedelta(np.asarray(day, dtype=np.float64), unit="D")).month.to_numpy()


def km_group_baseline(keys, train, value, defined, censored, fallback):
    # Kaplan-Meier median of the training pixels of each group; groups with fewer than MIN_GROUP pixels take fallback;
    # a median that does not exist (fewer than half returned) is set above every finite median
    use = train & defined & np.isfinite(value)
    d = pd.DataFrame({"key": keys[use], "v": value[use], "e": ~censored[use]})
    med = {k: baselines.km_median(g.v, g.e) for k, g in d.groupby("key") if len(g) >= baselines.MIN_GROUP}
    out = np.array([med.get(k, np.nan) for k in keys], dtype=np.float64)
    out = np.where(np.isnan(out), fallback, out)
    finite = out[np.isfinite(out)]
    return np.where(np.isinf(out), (finite.max() if len(finite) else 0.0) + 1.0, out)


def month_baselines(px, roles):
    # the two baselines that know the month of the last fire, for every pixel of the cell
    train = roles == "train"
    value = px.persistence_target.to_numpy(np.float64)
    defined = px.persistence_mask.to_numpy(bool)
    cens = px.persistence_censored.to_numpy(bool)
    month = fire_month(px.last_fire_day.to_numpy(np.float64))
    month_key = np.where(np.isfinite(px.last_fire_day.to_numpy(np.float64)), month, -1).astype(str)
    use = train & defined & np.isfinite(value)
    overall = baselines.km_median(value[use], ~cens[use])
    b_month = km_group_baseline(month_key, train, value, defined, cens, overall)
    q = baselines.severity_groups(px, train)
    lc = px.lc_first_fire.to_numpy()
    key3 = np.array([f"{m}|{c}|{s}" for m, c, s in zip(month_key, lc, q)])
    b_month3 = km_group_baseline(key3, train, value, defined, cens, b_month)
    return b_month, b_month3, month


def comparable_pairs(t, e):
    # pairs (i, j) with an observed return at t_i and t_j > t_i
    ts = np.sort(t)
    return int(np.sum(len(ts) - np.searchsorted(ts, t[e], side="right")))


def within_group_c(t, pred, e, groups):
    # C-index computed within each group and averaged with the comparable pairs of each group as weights
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        w = comparable_pairs(t[m], e[m])
        if w == 0 or e[m].sum() < 1 or m.sum() < 2:
            continue
        num += w * concordance_index(t[m], pred[m], e[m])
        den += w
    return num / den if den else float("nan")
""")

md(r"""
## 2. Scores of every run

For each cell: the targets are rebuilt, the scored samples of each run are taken from its saved test predictions (`persistence_mask`; temporal cell: end day on or after 1 January 2024), and the saved targets and `class_severity` baseline are checked against the rebuilt ones. Runs that diverged in notebook 07 have no predictions and are listed.
""")

code(r"""
def skill(c, c_base):
    return (c - c_base) / (1 - c_base) if c_base < 1 else float("nan")


done = set(pd.read_csv(OUT_RUNS).cell) if OUT_RUNS.exists() else set()
if OUT_SAMPLES.exists():          # samples of a cell interrupted before its runs were written are dropped
    s_ = pd.read_csv(OUT_SAMPLES)
    s_[s_.cell.isin(done)].to_csv(OUT_SAMPLES, index=False)
for cell_name in C.EVALUATION_CELLS:
    if cell_name in done:
        print(f"{cell_name}: already written")
        continue
    px, roles, stats = cell_targets(cell_name)
    test = px[roles == "test"].reset_index(drop=True)
    b_month, b_month3, month = month_baselines(px, roles)
    test_pos = np.flatnonzero(roles == "test")
    b_month_t, b_month3_t, month_t = b_month[test_pos], b_month3[test_pos], month[test_pos]
    rows, missing = [], []
    for kind in KINDS:
        for model_name in MODELS:
            for seed in SEEDS:
                path = C.FINAL_DIR / cell_name / f"{kind}_{model_name}_{seed}" / "test_predictions.npz"
                if not path.exists():
                    missing.append((kind, model_name, seed))
                    continue
                pred, _ = E.load_predictions(path)
                assert np.array_equal(pred["pixel_id"], test.pixel_id.to_numpy()), "test pixels differ from 07"
                m = pred["persistence_mask"].astype(bool)
                if cell_name == "temporal":
                    m &= pred["reg_end_day"] >= CUT_DAY
                pos = pred["reg_pixel"][m]
                t = pred["persistence_true"][m].astype(np.float64)
                e = ~pred["persistence_censored"][m].astype(bool)
                assert np.allclose(t, test.persistence_target.to_numpy()[pos], atol=1e-5), \
                    "persistence targets differ from the saved test predictions"
                base_cs = pred["persistence_base"][m].astype(np.float64)
                assert np.allclose(base_cs, test.persistence_baseline.to_numpy()[pos], atol=1e-5), \
                    "class_severity baseline differs from the saved test predictions"
                y = pred["persistence_pred"][m].astype(np.float64)
                c = {"model": concordance_index(t, y, e), "class_severity": concordance_index(t, base_cs, e),
                     "month": concordance_index(t, b_month_t[pos], e),
                     "month_class_severity": concordance_index(t, b_month3_t[pos], e)}
                rows.append({"cell": cell_name, "kind": kind, "model": model_name, "seed": seed, "n": int(m.sum()),
                             "n_returned": int(e.sum()),
                             **{f"c_{k}": v for k, v in c.items()},
                             "skill_vs_class_severity": skill(c["model"], c["class_severity"]),
                             "skill_vs_month": skill(c["model"], c["month"]),
                             "skill_vs_month_class_severity": skill(c["model"], c["month_class_severity"]),
                             "c_model_within_month": within_group_c(t, y, e, month_t[pos]),
                             "c_class_severity_within_month": within_group_c(t, base_cs, e, month_t[pos])})
    # persistence of the test samples of the cell, in days, for section 4
    tm = test.persistence_mask.to_numpy(bool)
    if cell_name == "temporal":
        tm &= test.t_post_last_day.to_numpy(np.float64) >= CUT_DAY
    m_, s_ = stats["persistence_log_days"]
    samples = pd.DataFrame({"cell": cell_name, "month": month_t[tm],
                            "log_days": m_ + s_ * test.persistence_target.to_numpy(np.float64)[tm],
                            "returned": ~test.persistence_censored.to_numpy(bool)[tm]})
    new = pd.DataFrame(rows)
    # the samples are written first, so that a cell listed in OUT_RUNS always has its samples
    (pd.concat([pd.read_csv(OUT_SAMPLES), samples], ignore_index=True) if OUT_SAMPLES.exists() else samples).to_csv(
        OUT_SAMPLES, index=False)
    (pd.concat([pd.read_csv(OUT_RUNS), new], ignore_index=True) if OUT_RUNS.exists() else new).to_csv(OUT_RUNS,
                                                                                                    index=False)
    show = new.groupby(["kind", "model"])[["c_model", "c_class_severity", "c_month", "c_month_class_severity",
                                           "c_model_within_month"]].mean().round(3)
    print(f"{cell_name}: {len(new)} runs | scored samples {new.n.iloc[0]:,}"
          + (f" | no predictions (diverged in 07): {missing}" if missing else "") + "\n" + show.to_string())
    del px, test, roles
    gc.collect()
""")

md(r"""
## 3. Summary

Fold values are the means over the seeds. Spatial folds: mean and corrected 95% interval over the five folds, with n_test/n_train the mean ratio of the test fold to the three training folds of the spatial cells (as in notebook 08a). Paired comparisons by fold: model - `month`, model - `month_class_severity`, model - `class_severity` (C-index), and model within the month - 0.5; Holm-adjusted within each kind and comparison over the three models. The temporal cell: mean and SD over the seeds.
""")

code(r"""
runs = pd.read_csv(OUT_RUNS)
ratios = []
for k in range(C.N_FOLDS):
    r = np.asarray(splits.cell_roles(table, f"fold{k}", C.N_FOLDS), dtype=object)
    ratios.append((r == "test").sum() / (r == "train").sum())
RATIO = float(np.mean(ratios))
METRICS = ["c_model", "c_class_severity", "c_month", "c_month_class_severity", "c_model_within_month",
           "c_class_severity_within_month", "skill_vs_class_severity", "skill_vs_month",
           "skill_vs_month_class_severity"]
fold_means = runs.groupby(["cell", "kind", "model"])[METRICS].mean().reset_index()
sp = fold_means[fold_means.cell.isin(SPATIAL)]
summary = []
for (kind, model_name), g in sp.groupby(["kind", "model"]):
    for metric in METRICS:
        ci = E.corrected_interval(g[metric].to_numpy(), test_train_ratio=RATIO)
        summary.append({"kind": kind, "model": model_name, "metric": metric, **ci})
summary = pd.DataFrame(summary)
summary.to_csv(C.TABLES / "08c_persistence_month_summary.csv", index=False)
wide = summary.pivot_table(index=["kind", "model"], columns="metric", values="mean")[METRICS]
print(f"spatial folds, mean over the folds (n_test/n_train {RATIO:.3f}):\n", wide.round(3).to_string())

tests = []
for kind in KINDS:
    for label, a, b in (("model - month", "c_model", "c_month"),
                        ("model - month_class_severity", "c_model", "c_month_class_severity"),
                        ("model - class_severity", "c_model", "c_class_severity"),
                        ("model within month - 0.5", "c_model_within_month", None)):
        rows = []
        for model_name in MODELS:
            g = sp[(sp.kind == kind) & (sp.model == model_name)].set_index("cell").reindex(SPATIAL)
            other = np.full(len(g), 0.5) if b is None else g[b].to_numpy()
            rows.append({"kind": kind, "comparison": label, "model": model_name,
                         **E.paired_comparison(g[a].to_numpy(), other, test_train_ratio=RATIO)})
        for r, p in zip(rows, E.holm([r["p"] for r in rows])):
            r["p_holm"] = p
        tests += rows
tests = pd.DataFrame(tests)
tests.to_csv(C.TABLES / "08c_persistence_month_tests.csv", index=False)
print("\npaired by fold (corrected interval, Holm over the three models):\n",
      tests[["kind", "comparison", "model", "mean", "low", "high", "p", "p_holm", "k"]].round(4).to_string(index=False))

tmp = runs[runs.cell == "temporal"]
if len(tmp):
    print("\ntemporal cell (test period), mean and SD over the seeds:\n",
          tmp.groupby(["kind", "model"])[["c_model", "c_class_severity", "c_month", "c_month_class_severity",
                                          "c_model_within_month"]].agg(["mean", "std"]).round(3).to_string())
""")

md(r"""
## 4. Persistence by month of the last fire

The quantity the `month` baseline rests on, described on the test samples of the five spatial cells (each burned kept pixel is a test pixel of exactly one spatial cell; targets with the controls of that cell): last-fire samples with a defined persistence, the share that returned before the end of the series, and the Kaplan-Meier median in days.
""")

code(r"""
allp = pd.read_csv(OUT_SAMPLES)
allp = allp[allp.cell.isin(SPATIAL)]
print(f"test samples of the spatial cells: {len(allp):,} (cells {sorted(allp.cell.unique())})")
by_month = allp.groupby("month").apply(lambda g: pd.Series({
    "samples": len(g), "share_returned": g.returned.mean(),
    "km_median_days": float(np.exp(baselines.km_median(g.log_days, g.returned)))}), include_groups=False)
by_month.index = by_month.index.astype(int)
by_month.to_csv(C.TABLES / "08c_persistence_by_fire_month.csv")
print(by_month.round({"share_returned": 3, "km_median_days": 0}).to_string())
""")

code(r"""
# Kaplan-Meier median days to return by month of the last fire: training and test pixels of fold0
px, roles, stats = cell_targets("fold0")
m_, s_ = stats["persistence_log_days"]
value = px.persistence_target.to_numpy(np.float64)
month = fire_month(px.last_fire_day.to_numpy(np.float64))
ok = px.persistence_mask.to_numpy(bool) & np.isfinite(value) & np.isfinite(month)
days = np.exp(m_ + s_ * value)
returned = ~px.persistence_censored.to_numpy(bool)
rows = []
for role in ("train", "test"):
    for mo in np.unique(month[ok & (roles == role)]):
        g = ok & (roles == role) & (month == mo)
        rows.append({"role": role, "month": int(mo), "n": int(g.sum()),
                     "km_median_days": baselines.km_median(days[g], returned[g])})
print(pd.DataFrame(rows).pivot(index="month", columns="role", values=["n", "km_median_days"]).round(0).to_string())
""")

md(r"""
## 6. Test pixels of fold0 with the last fire in August

The fold0 test pixels whose last fire is in August, by year and date of the fire, by fire record (KKL `global_id`) and by land-cover class of the first fire, with the share that returned and the Kaplan-Meier median days in each group; the training pixels of fold0 with the last fire in August by year, for comparison.
""")

code(r"""
# Test pixels of fold0 whose last fire is in August: distribution by fire date, fire record and land cover
if "px" not in globals() or "month" not in globals():
    px, roles, stats = cell_targets("fold0")
    m_, s_ = stats["persistence_log_days"]
    value = px.persistence_target.to_numpy(np.float64)
    month = fire_month(px.last_fire_day.to_numpy(np.float64))
    ok = px.persistence_mask.to_numpy(bool) & np.isfinite(value) & np.isfinite(month)
    days = np.exp(m_ + s_ * value)
    returned = ~px.persistence_censored.to_numpy(bool)
ev = pd.read_parquet(C.FIRE_EVENTS_CLEAN_FILE, columns=["pixel_id", "global_id", "fire_date"])
ev["fire_date"] = pd.to_datetime(ev.fire_date).dt.normalize()


def august(role):
    sel = ok & (roles == role) & (month == 8)
    d = pd.DataFrame({"pixel_id": px.pixel_id.to_numpy()[sel],
                      "fire_date": (START + pd.to_timedelta(px.last_fire_day.to_numpy(np.float64)[sel], unit="D"))
                      .normalize(),
                      "lc": px.lc_first_fire.to_numpy()[sel], "days": days[sel], "returned": returned[sel]})
    d["year"] = d.fire_date.dt.year
    return d


def summary(d, key):
    out = d.groupby(key).apply(lambda g: pd.Series({
        "pixels": len(g), "share_of_august": len(g) / len(d), "share_returned": g.returned.mean(),
        "km_median_days": baselines.km_median(g.days.to_numpy(), g.returned.to_numpy())}), include_groups=False)
    out["pixels"] = out.pixels.astype(int)
    return out.sort_values("pixels", ascending=False)


aug = august("test")
print(f"fold0 test pixels with the last fire in August: {len(aug):,} | share returned {aug.returned.mean():.3f} | "
      f"KM median {baselines.km_median(aug.days.to_numpy(), aug.returned.to_numpy()):.0f} d")
print("\nby year of the fire:\n", summary(aug, "year").round(3).to_string())
print("\nby fire date (10 largest):\n", summary(aug, "fire_date").head(10).round(3).to_string())

# fire records (KKL global_id) of the last fire of each pixel; a pixel inside overlapping records of the same date
# is counted once, under the record listed first
rec = aug.merge(ev, on=["pixel_id", "fire_date"], how="left").drop_duplicates("pixel_id")
print(f"\npixels without a record of that date: {int(rec.global_id.isna().sum())}")
by_rec = summary(rec.dropna(subset=["global_id"]), "global_id")
cum = by_rec.pixels.cumsum() / by_rec.pixels.sum()
print(f"fire records: {len(by_rec)} | records holding 80% of the pixels: {int((cum < 0.8).sum()) + 1}")
dates = rec.dropna(subset=["global_id"]).groupby("global_id").fire_date.first()
print("\n10 largest records:\n", by_rec.head(10).join(dates).round(3).to_string())

lc_name = {k: v for k, v in C.LANDCOVER_CLASSES.items()}
print("\nby land-cover class of the first fire:\n",
      summary(aug.assign(lc=aug.lc.map(lambda c: f"{int(c)} {lc_name.get(int(c), '')}")), "lc").round(3).to_string())

aug_tr = august("train")
print(f"\nfor comparison, training pixels of fold0 with the last fire in August: {len(aug_tr):,}")
print("by year of the fire:\n", summary(aug_tr, "year").round(3).to_string())
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 0}
Path(OUT).write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("written", OUT)
