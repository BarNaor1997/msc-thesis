"""Builds notebook 08a (test scores, intervals and comparisons; CPU) in the folder of OUT."""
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
# 08a - Test scores

Scores every final run of notebook 07 on its test pixels, with the threshold and epoch chosen on its validation pixels, and compares the models, the ablations and the baselines across the evaluation cells. The evaluation protocol was fixed before any test result was scored; the targets, the labels and the splits are defined in the modules of `src/`.

- **Primary metrics** (the quantities of the tuning), each next to the same metric of its baseline: detection PR-AUC (baseline: drop of NBR and of D between consecutive clear acquisitions; the prevalence of the cell is the no-skill level); severity R^2 (baseline: dNBR from the same two acquisitions); recovery R^2 at 12 and 24 months (baseline: median of land cover x severity quartile of the training pixels); persistence C-index (baseline: Kaplan-Meier median of the same groups). The skill of the selection rule is a function of the two numbers: (R^2 - R^2_baseline) / (1 - R^2_baseline) and (C - C_baseline) / (1 - C_baseline).
- **Secondary metrics:** ROC AUC of detection (comparable with earlier work; it changes little with the share of fire steps, unlike PR-AUC); MAE, RMSE and bias in the units of each target (persistence: log days of the returned pixels; its MAE is also given in days, `mae_persistence_days`, from the exponential of the log-day values); precision, recall and F1 at the validation threshold; PR-AUC and F1 with the steps of unburned pixels weighted to the regional share of burned pixels, at a threshold chosen the same way on the validation pixels. Event-level detection and permutation importance are in notebook 08b.
- **Statistics:** mean and SD over the five seeds per cell; across the five spatial folds the mean and a 95% interval with the Nadeau-Bengio correction (the fold is the unit of replication: the seeds of a fold are averaged first, and their SD is reported as training variability, not as replicates; t with 4 degrees of freedom); paired fold differences between models per head, Holm-adjusted over the three pairs; the same for the ablations and for each model against the baseline of the head. The temporal cell is reported apart, by year.
- The regression targets are derived from the same Sentinel-2 series; only detection is scored against an external reference (the KKL records).

**Inputs:** `outputs/final/<cell>/<kind>_<model>_<seed>/` (notebook 07), `data/processed/model_inputs/` (notebook 05), `splits.parquet`, the cleaned fire records of notebook 04. **Outputs:** `outputs/tables/08a_*.csv`, `outputs/figures/08a_*.png`. Scores of every run are cached in `08a_run_scores.csv`; a restarted session scores only the runs not yet in it. Runs without a test predictions file are listed and skipped.
""")

code(r"""
from google.colab import drive
drive.mount("/content/drive")
!pip -q install lifelines

import sys
sys.path.insert(0, "/content/drive/MyDrive/thesis_final/src")
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as C
import baselines
import evaluation as E
import splits
import training
for m in (C, baselines, E, splits, training):
    importlib.reload(m)

NB = "08a"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
for p in (C.TABLES, C.FIGURES):
    p.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(C.FIGURES / f"{NB}_{name}.png", dpi=150, bbox_inches="tight")


IN = C.MODEL_INPUTS_DIR
meta = json.loads((IN / "model_inputs.json").read_text())
pixels_all = pd.read_parquet(IN / "pixels.parquet")
pixels = pixels_all[pixels_all.excluded.isna()].reset_index(drop=True)
fires = pd.read_parquet(IN / "fires.parquet")
fires = fires[fires.pixel_id.isin(pixels.pixel_id)].reset_index(drop=True)
table = pd.read_parquet(C.SPLITS_FILE)
events = pd.read_parquet(C.FIRE_EVENTS_CLEAN_FILE)

STEP = C.STEP_DAYS
CUT_DAY = meta["temporal_cut_day"]
CUT_STEP = CUT_DAY // STEP
START = pd.Timestamp(C.DATE_START)
# Regional share of burned pixels: burned and eligible pixels of the study area (notebook 01)
REGIONAL_BURNED, REGIONAL_ELIGIBLE = 277_993, 18_141_170
REGIONAL_ODDS = (REGIONAL_ELIGIBLE - REGIONAL_BURNED) / REGIONAL_BURNED
HORIZONS = tuple(C.RECOVERY_HORIZONS_MONTHS)
MODELS, KINDS, SEEDS = list(C.MODELS_COMPARED), list(C.FINAL["kinds"]), list(C.FINAL["seeds"])
SPATIAL = [c for c in C.EVALUATION_CELLS if c != "temporal"]
burned_of = dict(zip(pixels.pixel_id.to_numpy(), pixels.burned.to_numpy().astype(bool)))

import importlib.metadata as md_
import platform
print("python", platform.python_version(), "|", ", ".join(f"{p} {md_.version(p)}" for p in
                                                          ("numpy", "pandas", "scikit-learn", "lifelines", "scipy")))
print(f"kept pixels {len(pixels):,} | fires {len(fires):,} | temporal cut day {CUT_DAY} (step {CUT_STEP}) | "
      f"regional share of burned pixels {REGIONAL_BURNED / REGIONAL_ELIGIBLE:.4f} (odds {REGIONAL_ODDS:.1f})")
""")

md(r"""
## 1. Data checks

**1.1 Severity acquisition and the end of the regression input.** t_post, the end of the regression input of a fire, is its first clear acquisition from day +4; the post-fire value of the severity target is the first clear acquisition in days +4 to +33 that has a control median in the cell. Where t_post has no control median the target comes from a later acquisition, outside the input of that fire. The count per cell is reported; these targets stay in the evaluation and the count is stated with the results.
""")
code(r"""
top = fires[["pixel_id", "k", "day", "t_post_day"]]
rows = []
for cell_name in C.EVALUATION_CELLS:
    f = pd.read_parquet(IN / "controls" / cell_name / "fires.parquet", columns=["pixel_id", "k", "day_post",
                                                                               "severity_defined"])
    f = top.merge(f, on=["pixel_id", "k"], how="inner", validate="one_to_one")
    defined = f.severity_defined.astype(bool) & f.t_post_day.notna()
    post_day = f.day + f.day_post
    later = defined & (post_day > f.t_post_day)
    rows.append({"cell": cell_name, "fires_with_severity": int(defined.sum()), "post_after_input_end": int(later.sum()),
                 "share": later.sum() / max(defined.sum(), 1),
                 "median_extra_days": float((post_day - f.t_post_day)[later].median()) if later.any() else 0.0,
                 "post_before_t_post": int((defined & (post_day < f.t_post_day)).sum())})
tab_e4 = pd.DataFrame(rows)
tab_e4.to_csv(C.TABLES / "08a_severity_post_acquisition.csv", index=False)
print(tab_e4.round(4).to_string(index=False))
""")

md(r"""
**1.2 Acquisitions within three days of the fire date.** Clear acquisitions within +-3 days of a recorded fire date carry no detection label (the recorded dates are uncertain by a few days); the positive label of a fire is placed on its first clear acquisition from day +4 (t_post). Where the recorded date is exact and the pixel was imaged on days +1 to +3, the first post-fire image is therefore left unlabelled and the label waits for t_post. Per fire (kept pixels, fires up to the end of the KKL records): whether it keeps a positive label (t_post defined); whether a clear acquisition fell on the fire day or on days +1 to +3, and how many days the label waits after that acquisition; by year. Last, a check of the label mask: a 5-day step holds its last acquisition, but a step is scored when any of its acquisitions lies outside the +-3-day window; the count of scored steps whose held acquisition lies inside the window is reported.
""")
code(r"""
import shutil
local = Path("/content/obs_day.npy")        # read from the local disk of the runtime (many small reads)
if not local.exists() or local.stat().st_size != (IN / "obs_day.npy").stat().st_size:
    shutil.copyfile(IN / "obs_day.npy", local)
obs_day = np.load(local, mmap_mode="r")
TOL, END = C.DATE_TOLERANCE_DAYS, meta["records_end_day"]
pos = pixels.set_index("pixel_id")[["offset", "n_obs"]]
f = fires[fires.day <= END].reset_index(drop=True)
off, n = pos.loc[f.pixel_id, "offset"].to_numpy(np.int64), pos.loc[f.pixel_id, "n_obs"].to_numpy(np.int64)
fday = f.day.to_numpy(np.int64)
same_day = np.zeros(len(f), bool)
first_early = np.full(len(f), np.nan)          # first clear acquisition on days +1..+3
held_in_window_scored = 0
for i in range(len(f)):
    d = np.asarray(obs_day[off[i]:off[i] + n[i]], dtype=np.int64)
    same_day[i] = np.any(d == fday[i])
    e = d[(d >= fday[i] + 1) & (d <= fday[i] + TOL)]
    if len(e):
        first_early[i] = e[0]
    # steps scored although the acquisition they hold lies within the window of this fire
    win = (d >= fday[i] - TOL) & (d <= fday[i] + TOL)
    if win.any():
        steps = d // STEP
        held = np.r_[steps[1:] != steps[:-1], True]
        scored = set(steps[~win & (d <= END)])
        held_in_window_scored += sum(1 for s_ in steps[held & win] if s_ in scored)
early = np.isfinite(first_early)
wait = f.t_post_day.to_numpy() - first_early
tab_early = pd.DataFrame({
    "fires": [len(f)], "with_t_post (labelled)": [int(f.t_post_day.notna().sum())],
    "acquisition_on_fire_day": [int(same_day.sum())],
    "acquisition_days_1_to_3": [int(early.sum())], "share_days_1_to_3": [early.mean()],
    "label_wait_median_days": [float(np.nanmedian(wait[early]))] if early.any() else [np.nan],
    "label_wait_p90_days": [float(np.nanpercentile(wait[early], 90))] if early.any() else [np.nan],
    "scored_steps_holding_window_acquisition": [held_in_window_scored]})
tab_early.to_csv(C.TABLES / "08a_early_acquisitions.csv", index=False)
print(tab_early.round(4).T.to_string(header=False))
by_year = pd.DataFrame({"year": pd.to_datetime(f.fire_date).dt.year, "days_1_to_3": early}).groupby("year")\
    .days_1_to_3.agg(fires="size", share="mean")
print(by_year.round(3).to_string())
""")

md(r"""
**1.3 How much of the drop each image inside the window already shows.** For each fire, every clear acquisition on days -3 to +3 is placed on the scale of that fire's own drop: share of the drop = (D_pre - D at that acquisition) / (D_pre - D_post), where D_pre and D_post are the pre-fire and labelled (t_post) acquisitions of the severity target and D at the acquisition uses the controls of its date (all pixels). 0 = still at the pre-fire level; 1 = the full drop seen at t_post. The share is computed only for fires whose drop at t_post is clear, i.e. larger than the 95% quantile of the pseudo-fire severity of the unburned pixels of the same land-cover class; for a drop near zero the share is meaningless. Reported by day relative to the recorded date, and for the first image on days +1 to +3 (the image that would carry the label without the window).
""")
code(r"""
local_d = Path("/content/obs_d_date.npy")
if not local_d.exists() or local_d.stat().st_size != (IN / "obs_d_date.npy").stat().st_size:
    shutil.copyfile(IN / "obs_d_date.npy", local_d)
obs_d = np.load(local_d, mmap_mode="r")

unb = pixels[~pixels.burned.astype(bool) & pixels.S_pseudo.notna()]
noise_by_class = unb.groupby("lc_pseudo").S_pseudo.quantile(0.95)
noise_by_class = noise_by_class[unb.groupby("lc_pseudo").size() >= 50]
noise_pooled = float(unb.S_pseudo.quantile(0.95))

g = f[["pixel_id", "k"]].merge(fires[["pixel_id", "k", "lc", "D_pre", "D_post", "severity_defined"]],
                               on=["pixel_id", "k"], how="left", validate="one_to_one")
d_pre = g.D_pre.to_numpy(np.float64)
drop_post = d_pre - g.D_post.to_numpy(np.float64)
clear_drop = (g.severity_defined.fillna(False).astype(bool).to_numpy()
              & (drop_post > g.lc.map(noise_by_class).fillna(noise_pooled).to_numpy()))
print(f"fires with a clear drop at t_post: {int(clear_drop.sum()):,} of {len(f):,}")

rec_i, rec_day, rec_d = [], [], []          # every clear acquisition on days -3..+3 of each fire
for i in np.flatnonzero(clear_drop):
    d = np.asarray(obs_day[off[i]:off[i] + n[i]], dtype=np.int64)
    a, b = np.searchsorted(d, fday[i] - TOL), np.searchsorted(d, fday[i] + TOL, side="right")
    if b > a:
        rec_i.append(np.full(b - a, i)); rec_day.append(d[a:b] - fday[i])
        rec_d.append(np.asarray(obs_d[off[i] + a:off[i] + b], dtype=np.float64))
win = pd.DataFrame({"i": np.concatenate(rec_i), "rel_day": np.concatenate(rec_day), "D": np.concatenate(rec_d)})
win = win[win.D.notna()]
win["share_of_drop"] = (d_pre[win.i] - win.D) / drop_post[win.i]

q = lambda p_: (lambda s_: s_.quantile(p_))
tab_days = win.groupby("rel_day").share_of_drop.agg(
    fires="size", q25=q(0.25), median="median", q75=q(0.75),
    share_at_least_half=lambda s_: (s_ >= 0.5).mean(), share_at_least_80pct=lambda s_: (s_ >= 0.8).mean())
tab_days.to_csv(C.TABLES / "08a_window_share_of_drop_by_day.csv")
print(tab_days.round(3).to_string())

first = win[win.rel_day >= 1].sort_values(["i", "rel_day"]).groupby("i").first()
bins = [-np.inf, 0.25, 0.5, 0.8, np.inf]
labels = ["< 25%", "25-50%", "50-80%", ">= 80%"]
tab_first = (pd.crosstab(first.rel_day, pd.cut(first.share_of_drop, bins, labels=labels, right=False),
                         normalize="index", margins=True).reindex(columns=labels, fill_value=0.0).round(3))
tab_first.insert(0, "fires", first.groupby("rel_day").size().reindex(tab_first.index).fillna(len(first)).astype(int))
tab_first.to_csv(C.TABLES / "08a_window_first_image_share_of_drop.csv")
print("first image on days +1..+3, share of the t_post drop already seen (rows: day of that image):")
print(tab_first.to_string())
""")

md(r"""
**1.4 Fires without a positive detection label.** The positive label of a fire is placed on its t_post step only when t_post falls on or before the end of the KKL records (`dataset.Collate`); steps after that day are not scored. A fire whose t_post falls after the end of the records, or that has no t_post, therefore has no positive step. Its steps within +-3 days of the fire date are still left out, and it has no scored step after the fire (t_post is the first clear acquisition from day +4, so none lies between day +4 and the end of the records). Such fires still have regression samples where their targets are defined: the regression samples do not depend on the end of the records. Counts in the sample (kept pixels) and per evaluation cell among the fires of its test pixels; the temporal cell scores steps from 1 January 2024 only.
""")
code(r"""
END, SERIES_END = meta["records_end_day"], meta["series_end_day"]      # this cell needs only the setup cell
tp_ = fires.t_post_day.to_numpy(np.float64)
no_tpost = ~np.isfinite(tp_)
after_end = np.isfinite(tp_) & (tp_ > END)
print(f"end of the KKL records: day {END} ({(START + pd.Timedelta(days=int(END))).date()}) | end of the series: day "
      f"{SERIES_END} ({(START + pd.Timedelta(days=int(SERIES_END))).date()})")
print(f"fires dated after the end of the records: {int((fires.day > END).sum())}")


def label_counts(mask):
    m = np.asarray(mask, dtype=bool)
    f_ = fires[m]
    no_pos = no_tpost[m] | after_end[m]
    pix_pos = f_.pixel_id[~no_pos].unique()
    return {"fires": int(m.sum()), "with_positive": int((~no_pos).sum()),
            "t_post_after_records_end": int(after_end[m].sum()), "no_t_post": int(no_tpost[m].sum()),
            "burned_pixels_without_any_positive": int(f_.pixel_id.nunique() - len(pix_pos))}


rows = [{"set": "sample (kept pixels)", **label_counts(np.ones(len(fires), bool))}]
for cell_name in C.EVALUATION_CELLS:
    roles = pd.Series(splits.cell_roles(table, cell_name, C.N_FOLDS), index=table.pixel_id.to_numpy())
    test_ids = roles.index[roles.to_numpy() == "test"]
    rows.append({"set": f"{cell_name} test", **label_counts(fires.pixel_id.isin(test_ids).to_numpy())})
tab_nopos = pd.DataFrame(rows)
tab_nopos.to_csv(C.TABLES / "08a_fires_without_positive.csv", index=False)
print(tab_nopos.to_string(index=False))
late = fires[after_end]
if len(late):
    print(f"fires with t_post after the end of the records: fire dates {pd.to_datetime(late.fire_date).min().date()} "
          f"to {pd.to_datetime(late.fire_date).max().date()}, t_post {int(late.t_post_day.min() - END)} to "
          f"{int(late.t_post_day.max() - END)} days after the end of the records")
""")

md(r"""
**1.5 Month of the return.** The persistence target ends at the return: the first of three clear acquisitions in a row with D at or above D_pre1, the level before the first fire (consecutive acquisitions at most 30 days apart), counted from the last fire + 3 days to the end of the series. D has a seasonal course in some classes, so a return measured against a level taken in one season may be reached mainly in another. For the burned kept pixels that returned: the month of the return by the month of the last fire, and the share of returns in November to March, overall and by land-cover class (class of the year of the first fire, as for the target). Reference: the same return computed for the unburned kept pixels from their pseudo-date, with D_pre of the pseudo-date as the level and the class of the pseudo-date (as in the checks of notebook 05). D is the series on the controls of all pixels (`obs_d_event` of notebook 05); the evaluation targets use the controls of the training pixels of each cell, which differ only in the pixels that make up the control medians. No model output is used.
""")
code(r"""
import shutil
import dataset
importlib.reload(dataset)


def local_array(name):
    # copy of an array of notebook 05 on the local disk of the runtime (many small reads)
    dst = Path("/content") / f"{name}.npy"
    if not dst.exists() or dst.stat().st_size != (IN / f"{name}.npy").stat().st_size:
        shutil.copyfile(IN / f"{name}.npy", dst)
    return np.load(dst, mmap_mode="r")


arr_ret = {"obs_day": local_array("obs_day"), "obs_d_event": local_array("obs_d_event")}
SERIES_END = meta["series_end_day"]
PCFG = {"tol": C.DATE_TOLERANCE_DAYS, "n_consecutive": C.RETURN_CONSECUTIVE,
        "max_gap_days": C.PERSISTENCE_MAX_GAP_DAYS}
WET = [11, 12, 1, 2, 3]                     # November to March
MONTHS = list(range(1, 13))
month_of = lambda days: (START + pd.to_timedelta(np.asarray(days, dtype=np.int64), unit="D")).month.to_numpy()

groups = {
    "burned": pixels[pixels.burned.astype(bool)].reset_index(drop=True),
    "unburned (pseudo-date)": pixels[~pixels.burned.astype(bool) & pixels.pseudo_day.notna()].reset_index(drop=True)
        .assign(D_pre1=lambda f_: f_.D_pre_pseudo, last_fire_day=lambda f_: f_.pseudo_day,
                lc_first_fire=lambda f_: f_.lc_pseudo, burned=1)}
n_unb = int((~pixels.burned.astype(bool)).sum())
print(f"unburned kept pixels {n_unb:,} | with a pseudo-date {len(groups['unburned (pseudo-date)']):,} | "
      f"without one {n_unb - len(groups['unburned (pseudo-date)']):,}")
ret = {}
for name, fr in groups.items():
    days, censored, observed = dataset.persistence_days(fr, arr_ret, np.full(len(fr), SERIES_END), None, PCFG,
                                                        band=np.zeros(len(fr)))
    defined = np.isfinite(days) | censored
    r = pd.DataFrame({"pixel_id": fr.pixel_id, "lc": fr.lc_first_fire, "start_day": fr.last_fire_day,
                      "days": days, "defined": defined, "censored": censored})
    r = r[r.defined].reset_index(drop=True)
    r["returned"] = np.isfinite(r.days)
    r["start_month"] = month_of(r.start_day)
    r["return_month"] = np.where(r.returned, month_of((r.start_day + r.days.fillna(0)).to_numpy()), 0)
    r["return_wet"] = r.returned & r.return_month.isin(WET)
    print(f"{name}: {len(fr):,} pixels | return defined (returned or censored) {int(defined.sum()):,} | "
          f"undefined (no clear acquisition to start the count) {int((~defined).sum()):,}")
    ret[name] = r


def wet_summary(r):
    rr = r[r.returned]
    return pd.Series({"pixels": len(r), "returned": len(rr), "share_returned": rr.shape[0] / max(len(r), 1),
                      "median_days_returned": float(rr.days.median()) if len(rr) else np.nan,
                      "returns_nov_mar": int(rr.return_wet.sum()),
                      "share_returns_nov_mar": rr.return_wet.mean() if len(rr) else np.nan})


rows = []
for name, r in ret.items():
    rows.append({"group": name, "class": "all", **wet_summary(r)})
    for c_, rc in r.groupby("lc"):
        rows.append({"group": name, "class": C.LANDCOVER_CLASSES.get(int(c_), str(c_)), **wet_summary(rc)})
tab_wet = pd.DataFrame(rows)
tab_wet[["pixels", "returned", "returns_nov_mar"]] = tab_wet[["pixels", "returned", "returns_nov_mar"]].astype(int)
tab_wet.to_csv(C.TABLES / "08a_return_month_nov_mar.csv", index=False)
print("share of the returns that fall in November to March (calendar share of these months: 5/12 = 0.417):")
print(tab_wet.round(3).to_string(index=False))

for name, r in ret.items():
    rr = r[r.returned]
    ct = pd.crosstab(rr.start_month, rr.return_month).reindex(index=MONTHS, columns=MONTHS, fill_value=0)
    ct.index.name, ct.columns.name = "month of the last fire" if name == "burned" else "month of the pseudo-date", \
        "month of the return"
    by_start = r.groupby("start_month")
    ct["pixels"] = by_start.size().reindex(MONTHS, fill_value=0)
    ct["share_returned"] = by_start.returned.mean().reindex(MONTHS)
    ct["share_returns_nov_mar"] = rr.groupby("start_month").return_wet.mean().reindex(MONTHS)
    ct["median_days_returned"] = rr.groupby("start_month").days.median().reindex(MONTHS)
    tag = "burned" if name == "burned" else "unburned"
    ct.to_csv(C.TABLES / f"08a_return_month_by_start_month_{tag}.csv")
    print(f"\n{name}: returned pixels by month of the {'last fire' if tag == 'burned' else 'pseudo-date'} (rows) and "
          "month of the return (columns)")
    print(ct.round(3).to_string())
""")

md(r"""
## 2. Runs

Every run of notebook 07 with its files. A run counts once its `summary.json` and both prediction files exist. A run whose training diverged in notebook 07 has a `diverged.json` instead (no weights, no predictions); it is listed here and counted as a failed run.
""")
code(r"""
def run_dir(cell_name, kind, model_name, seed):
    return C.FINAL_DIR / cell_name / f"{kind}_{model_name}_{seed}"


runs = []
for cell_name in C.EVALUATION_CELLS:
    for kind in KINDS:
        for model_name in MODELS:
            for seed in SEEDS:
                d = run_dir(cell_name, kind, model_name, seed)
                ok = all((d / f).exists() for f in ("summary.json", "val_predictions.npz", "test_predictions.npz"))
                runs.append({"cell": cell_name, "kind": kind, "model": model_name, "seed": seed, "ready": ok,
                             "diverged": (d / "diverged.json").exists()})
runs = pd.DataFrame(runs)
print(f"runs ready: {int(runs.ready.sum())} of {len(runs)} | diverged in training: {int(runs.diverged.sum())}")
if runs.diverged.any():
    print(runs[runs.diverged][["cell", "kind", "model", "seed"]].to_string(index=False))
    runs[runs.diverged].to_csv(C.TABLES / "08a_diverged_runs.csv", index=False)
print(runs.pivot_table(index=["kind", "model"], columns="cell", values="ready", aggfunc="sum").to_string())
""")

md(r"""
## 3. Scores of every run

Per run: the validation thresholds (model, the two drop baselines, the model at the regional share) from its validation predictions, then the test scores (`evaluation.score_run`).

Subsets scored per run:
- `all`: every scored step and sample (spatial cells); for the temporal cell only steps from 1 January 2024 and regression samples whose end day is in 2024 or later.
- temporal cell: `year=2024`, `year=2025` (detection steps and samples by year), and `no_shared_history`: test pixels that share no fire with a training pixel (`splits.shared_history`).
- kind `mt` only: `high_confidence` (positive steps and severity targets of fires without an audit flag of notebook 04; negative steps unchanged) and one subset per land-cover class (`lc=<code>`: detection by the class of the year before the first fire or pseudo-date, severity by the class of the year of the fire, recovery and persistence by the class of the year of the first fire).
""")
code(r"""
CACHE_FILE = C.TABLES / "08a_run_scores.csv"
done = pd.read_csv(CACHE_FILE) if CACHE_FILE.exists() else pd.DataFrame(columns=["cell", "kind", "model", "seed",
                                                                                 "subset"])
if len(done) and "mae_persistence_days" not in done.columns:
    print(f"{CACHE_FILE.name} was written before the MAE of persistence in days: every run is scored again")
    done = done.iloc[0:0]
done_keys = set(map(tuple, done[["cell", "kind", "model", "seed", "subset"]].astype(str).to_numpy()))

rec = events[["pixel_id", "fire_date", "high_confidence", "global_id"]].assign(
    fire_date=lambda d: pd.to_datetime(d.fire_date)).drop_duplicates(["pixel_id", "fire_date"])
ev = fires.assign(fire_date=pd.to_datetime(fires.fire_date)).merge(rec, on=["pixel_id", "fire_date"], how="left",
                                                                  validate="many_to_one")
assert ev.high_confidence.notna().all(), "fires without a record of notebook 04"
ev["t_post_step"] = (ev.t_post_day // STEP)
ev["k_known"] = True
match_share = []        # share of the positive steps of a run that fall on the t_post step of a fire
lc_ref_of = dict(zip(pixels.pixel_id, pixels.lc_ref))
lc_first_of = dict(zip(pixels.pixel_id, pixels.lc_first_fire))


def fire_flags(pixel_ids, step, column):
    # value of `column` for the fire(s) of each (pixel, step); True only if every fire at that step has it
    key = pd.DataFrame({"pixel_id": pixel_ids, "t_post_step": step, "i": np.arange(len(step))})
    m = key.merge(ev[["pixel_id", "t_post_step", column]], on=["pixel_id", "t_post_step"], how="left")
    return m.groupby("i")[column].agg(lambda s: bool(s.notna().all() and s.astype(bool).all())).reindex(
        np.arange(len(step))).fillna(False).to_numpy()


def fire_values(pixel_ids, step, column):
    key = pd.DataFrame({"pixel_id": pixel_ids, "t_post_step": step, "i": np.arange(len(step))})
    m = key.merge(ev[["pixel_id", "t_post_step", column]], on=["pixel_id", "t_post_step"], how="left")
    return m.groupby("i")[column].first().reindex(np.arange(len(step))).to_numpy()


shared = {}
roles_t = pd.Series(splits.cell_roles(table, "temporal", C.N_FOLDS), index=table.pixel_id.to_numpy())
shared_t = splits.shared_history(events[["pixel_id", "global_id", "fire_date"]], roles_t, "test")
shared_ids = set(shared_t.index[shared_t.to_numpy()])
print(f"temporal test pixels sharing a fire with a training pixel: {len(shared_ids):,}")


def subsets_of(cell_name, kind, pred, frame_ids):
    # boolean masks (det, sev, reg) of every subset of a run
    empty = np.zeros(0, np.int64)
    for k in ("sev_pixel", "sev_step", "reg_pixel", "reg_end_day"):
        pred.setdefault(k, empty)        # runs without regression heads (kind det)
    det_ids, sev_ids, reg_ids = frame_ids[pred["det_pixel"]], frame_ids[pred["sev_pixel"]], frame_ids[pred["reg_pixel"]]
    det_all = np.ones(len(det_ids), bool)
    sev_all, reg_all = np.ones(len(sev_ids), bool), np.ones(len(reg_ids), bool)
    out = {}
    if cell_name == "temporal":
        det_all = pred["det_step"] >= CUT_STEP
        sev_all = pred["sev_step"] >= CUT_STEP
        reg_all = pred["reg_end_day"] >= CUT_DAY
        out["all"] = (det_all, sev_all, reg_all)
        det_year = (START + pd.to_timedelta(pred["det_step"] * STEP, unit="D")).year.to_numpy()
        sev_year = (START + pd.to_timedelta(pred["sev_step"] * STEP, unit="D")).year.to_numpy()
        reg_year = (START + pd.to_timedelta(pred["reg_end_day"], unit="D")).year.to_numpy()
        for y in (2024, 2025):
            out[f"year={y}"] = (det_all & (det_year == y), sev_all & (sev_year == y), reg_all & (reg_year == y))
        keep = lambda ids: ~np.isin(ids, list(shared_ids))
        out["no_shared_history"] = (det_all & keep(det_ids), sev_all & keep(sev_ids), reg_all & keep(reg_ids))
    else:
        out["all"] = (det_all, sev_all, reg_all)
    if kind == "mt":
        lab = pred["det_label"] > 0.5
        pos = np.flatnonzero(lab & det_all)
        matched = fire_flags(det_ids[pos], pred["det_step"][pos], "k_known")
        match_share.append(matched.mean() if len(pos) else 1.0)
        hc_pos = fire_flags(det_ids[pos], pred["det_step"][pos], "high_confidence")
        det_hc = det_all.copy()
        det_hc[pos[~hc_pos]] = False
        sev_hc = sev_all & fire_flags(sev_ids, pred["sev_step"], "high_confidence")
        out["high_confidence"] = (det_hc, sev_hc, reg_all)
        det_lc = np.array([lc_ref_of[i] for i in det_ids]) if len(det_ids) else np.array([])
        sev_lc = fire_values(sev_ids, pred["sev_step"], "lc")
        reg_lc = np.array([lc_first_of[i] for i in reg_ids], dtype=float)
        for c in sorted(set(np.unique(det_lc)) | set(pd.unique(reg_lc[np.isfinite(reg_lc)]))):
            out[f"lc={int(c)}"] = (det_all & (det_lc == c), sev_all & (sev_lc == c), reg_all & (reg_lc == c))
    return out


new_rows = []
n_scored, t0 = 0, time.time()
for r in runs[runs.ready].itertuples(index=False):
    if (r.cell, r.kind, r.model, str(r.seed), "all") in done_keys:
        continue        # the rows of a run are written together, so "all" marks a scored run
    d = run_dir(r.cell, r.kind, r.model, r.seed)
    summary = json.loads((d / "summary.json").read_text())
    with_heads = C.FINAL["kind_settings"][r.kind]["loss"] == "mt"
    val, _ = E.load_predictions(d / "val_predictions.npz")
    val_burned = np.array([burned_of[i] for i in val["pixel_id"]])
    th = E.validation_thresholds(val, val_burned, REGIONAL_ODDS)
    del val
    test, stats_ = E.load_predictions(d / "test_predictions.npz")
    frame_ids = test["pixel_id"]
    test_burned = np.array([burned_of[i] for i in frame_ids])
    for name, (dm, sm, rm) in subsets_of(r.cell, r.kind, test, frame_ids).items():
        key = (r.cell, r.kind, r.model, str(r.seed), name)
        if key in done_keys:
            continue
        part = E.subset(test, det=dm, sev=sm if with_heads else None, reg=rm if with_heads else None)
        sc = E.score_run(part, stats_, with_heads, th, test_burned, REGIONAL_ODDS, HORIZONS)
        new_rows.append({"cell": r.cell, "kind": r.kind, "model": r.model, "seed": r.seed, "subset": name,
                         "val_threshold": th["model"], "val_threshold_regional": th["model_regional"],
                         "val_pr_auc": summary["scores_val"]["pr_auc"], **sc})
        done_keys.add(key)
    del test
    if new_rows:
        pd.concat([done, pd.DataFrame(new_rows)], ignore_index=True).to_csv(CACHE_FILE, index=False)
    n_scored += 1
    if n_scored % 15 == 0:
        print(f"runs scored: {n_scored} | {(time.time() - t0) / 60:.1f} min", flush=True)
if match_share:
    print(f"positive steps on the t_post step of a fire: lowest share over runs {min(match_share):.4f}")
    assert min(match_share) > 0.99, "positive steps that match no fire: check det_step against t_post_day // STEP"
scores_all = pd.read_csv(CACHE_FILE)
print(f"runs scored in this session: {n_scored} | rows in {CACHE_FILE.name}: {len(scores_all)}")
""")

md(r"""
## 4. Scores per cell

Mean and SD over the seeds of every metric, per kind, model and cell (subset `all`), with the baselines of the heads. The baselines do not depend on the run; they are shown once per cell.
""")
code(r"""
PRIMARY = {"detection": ("pr_auc", "pr_auc_drop_nbr"), "severity": ("r2_severity", "r2_severity_baseline"),
           "recovery_12m": ("r2_recovery_12m", "r2_recovery_12m_baseline"),
           "recovery_24m": ("r2_recovery_24m", "r2_recovery_24m_baseline"),
           "persistence": ("c_persistence", "c_persistence_baseline")}
# Model metric computed on the same samples as the baseline (samples without a baseline value left out of both)
PAIRED = {"detection": "pr_auc", "severity": "r2_severity_paired", "recovery_12m": "r2_recovery_12m_paired",
          "recovery_24m": "r2_recovery_24m_paired", "persistence": "c_persistence"}
SECONDARY = ["roc_auc", "pr_auc_drop_d", "prevalence", "precision", "recall", "f1", "f1_drop_nbr", "f1_drop_d",
             "pr_auc_regional", "prevalence_regional", "precision_regional", "recall_regional", "f1_regional",
             "skill_severity", "skill_recovery", "skill_persistence", "mae_severity", "rmse_severity", "bias_severity",
             "mae_recovery_12m", "rmse_recovery_12m", "bias_recovery_12m", "mae_recovery_24m", "rmse_recovery_24m",
             "bias_recovery_24m", "r2_persistence", "mae_persistence_log_days", "mae_persistence_days", "n_recovery_12m", "n_recovery_24m",
             "n_persistence", "n_persistence_returned", "n_fire_steps", "n_detection_steps"]
base = scores_all[scores_all.subset == "all"]
metric_cols = list(dict.fromkeys([m for pair in PRIMARY.values() for m in pair] + list(PAIRED.values())
                                  + [c for c in SECONDARY if c in base.columns]))
per_cell = base.groupby(["kind", "model", "cell"])[metric_cols].agg(["mean", "std"])
per_cell.to_csv(C.TABLES / "08a_scores_per_cell.csv")
show = base[base.kind == "mt"].groupby(["model", "cell"])[["roc_auc"] + [m for pair in PRIMARY.values() for m in pair]].mean()
print("kind mt, mean over seeds (ROC AUC; model | baseline per head):\n", show.round(3).to_string())
""")

md(r"""
## 5. Spatial folds: intervals and comparisons

Fold values are the means over the seeds. Interval: corrected t interval over the five folds (`evaluation.corrected_interval`), with n_test/n_train the mean ratio of the pixel counts of the test fold and the three training folds of the spatial cells. Comparisons with a baseline use the model metric on the samples where the baseline is defined (paired). Comparisons (`evaluation.paired_comparison`), each family Holm-adjusted:
- models, per head and kind `mt`: the three pairs;
- each model against the baseline of the head (kind `mt`): the three models;
- ablations: `det` vs `mt` on detection PR-AUC, `mt_nolc` vs `mt` on every head: the three models.

Secondary rows of the same table (kind `mt`): detection PR-AUC and severity R² of the subset `high_confidence`, each with its comparison against the baseline of the same subset (each a family of three, Holm-adjusted), and the scores at the regional share of burned pixels (PR-AUC, precision, recall and F1 at the validation threshold of the regional share). The fold values of every row are the means over the seeds of the fold, so that a fold with fewer finished seeds weighs as much as the others. `08a_det_vs_mt_per_cell.csv`: detection PR-AUC of `det` and `mt` in every cell, with the number of seeds behind each mean.

A difference whose interval contains 0 is reported as not distinguishable, not as equivalence.
""")
code(r"""
# n_test / n_train of the spatial cells (test fold vs the three training folds), for the corrected variance
ratios = []
for c in SPATIAL:
    r = splits.cell_roles(table, c, C.N_FOLDS)
    ratios.append((r == "test").sum() / (r == "train").sum())
RATIO = float(np.mean(ratios))
print("n_test / n_train per spatial cell:", np.round(ratios, 3), f"| mean {RATIO:.3f}")
sp = base[base.cell.isin(SPATIAL)]
fold_means = sp.groupby(["kind", "model", "cell"])[metric_cols].mean()
n_seeds = sp.groupby(["kind", "model", "cell"]).seed.nunique()
short = n_seeds[n_seeds < len(SEEDS)]
if len(short):
    print("fold means over fewer seeds than planned (runs not finished or diverged):\n", short.to_string())

rows = []
for kind in KINDS:
    for model_name in MODELS:
        for head, (metric, base_metric) in list(PRIMARY.items()) + [("detection ROC AUC", ("roc_auc", None))]:
            if kind == "det" and not head.startswith("detection"):
                continue        # the detection-only model has no regression heads
            if (kind, model_name) not in fold_means.index.droplevel("cell") or metric not in fold_means:
                continue
            v = fold_means.loc[(kind, model_name)].reindex(SPATIAL)[metric]
            ci = E.corrected_interval(v.to_numpy(), test_train_ratio=RATIO)
            rows.append({"kind": kind, "model": model_name, "head": head, "metric": metric, **ci})
for r_ in rows:
    r_["subset"] = "all"
# secondary rows (kind mt): the high-confidence subset and the scores at the regional share of burned pixels
sp_hc = scores_all[(scores_all.subset == "high_confidence") & scores_all.cell.isin(SPATIAL) & (scores_all.kind == "mt")]
fold_means_hc = sp_hc.groupby(["model", "cell"])[["pr_auc", "pr_auc_drop_nbr", "r2_severity", "r2_severity_paired",
                                                  "r2_severity_baseline"]].mean()
SECONDARY_ROWS = [("high_confidence", "detection, high confidence", "pr_auc", fold_means_hc),
                  ("high_confidence", "severity, high confidence", "r2_severity", fold_means_hc)] + \
                 [("all", f"detection at the regional share: {label_}", m_, fold_means.loc["mt"])
                  for m_, label_ in (("pr_auc_regional", "PR-AUC"), ("precision_regional", "precision"),
                                     ("recall_regional", "recall"), ("f1_regional", "F1"))]
for subset_name, head, metric, fm in SECONDARY_ROWS:
    for model_name in MODELS:
        if model_name not in fm.index.get_level_values(0):
            continue
        v = fm.loc[model_name].reindex(SPATIAL)[metric]
        rows.append({"kind": "mt", "model": model_name, "head": head, "metric": metric, "subset": subset_name,
                     **E.corrected_interval(v.to_numpy(), test_train_ratio=RATIO)})
tab_ci = pd.DataFrame(rows)
tab_ci.to_csv(C.TABLES / "08a_spatial_intervals.csv", index=False)
print(tab_ci[tab_ci.kind == "mt"].round(4).to_string(index=False))


def compare(family, pairs):
    out = []
    for label, a, b in pairs:
        if a is None or b is None or len(a) != len(SPATIAL) or len(b) != len(SPATIAL):
            continue
        out.append({"family": family, "comparison": label, **E.paired_comparison(a, b, test_train_ratio=RATIO)})
    if out:
        adj = E.holm([o["p"] for o in out])
        for o, p_adj in zip(out, adj):
            o["p_holm"] = p_adj
    return out


def folds(kind, model_name, metric):
    try:
        return fold_means.loc[(kind, model_name)].reindex(SPATIAL)[metric].to_numpy()
    except KeyError:
        return None


rows = []
pairs_models = [(MODELS[i], MODELS[j]) for i in range(len(MODELS)) for j in range(i + 1, len(MODELS))]
for head, (metric, base_metric) in PRIMARY.items():
    rows += compare(f"models | {head}", [(f"{a} - {b}", folds("mt", a, metric), folds("mt", b, metric))
                                          for a, b in pairs_models])
    rows += compare(f"model vs baseline | {head}", [(f"{m} - baseline", folds("mt", m, PAIRED[head]),
                                                     folds("mt", m, base_metric)) for m in MODELS])
    rows += compare(f"mt_nolc vs mt | {head}", [(f"{m}: mt_nolc - mt", folds("mt_nolc", m, metric),
                                                 folds("mt", m, metric)) for m in MODELS])
rows += compare("det vs mt | detection", [(f"{m}: det - mt", folds("det", m, "pr_auc"), folds("mt", m, "pr_auc"))
                                          for m in MODELS])


def folds_hc(model_name, metric):
    try:
        return fold_means_hc.loc[model_name].reindex(SPATIAL)[metric].to_numpy()
    except KeyError:
        return None


rows += compare("model vs baseline | detection, high confidence",
                [(f"{m} - baseline", folds_hc(m, "pr_auc"), folds_hc(m, "pr_auc_drop_nbr")) for m in MODELS])
rows += compare("model vs baseline | severity, high confidence",
                [(f"{m} - baseline", folds_hc(m, "r2_severity_paired"), folds_hc(m, "r2_severity_baseline"))
                 for m in MODELS])
tab_cmp = pd.DataFrame(rows)
tab_cmp.to_csv(C.TABLES / "08a_spatial_comparisons.csv", index=False)
print(tab_cmp[["family", "comparison", "mean", "low", "high", "p", "p_holm"]].round(4).to_string(index=False))

# detection PR-AUC of det and mt in every cell (mean over the seeds that finished, with their number)
dm = base[base.kind.isin(["det", "mt"])].groupby(["model", "cell", "kind"]).agg(
    pr_auc=("pr_auc", "mean"), seeds=("seed", "nunique")).unstack("kind")
dm.columns = [f"{a}_{b}" for a, b in dm.columns]
dm["det_minus_mt"] = dm.pr_auc_det - dm.pr_auc_mt
dm = dm.reset_index()
dm.to_csv(C.TABLES / "08a_det_vs_mt_per_cell.csv", index=False)
print("\ndetection PR-AUC, det and mt per cell (08a_det_vs_mt_per_cell.csv):")
print(dm.round(4).to_string(index=False))
""")

md(r"""
## 6. Temporal cell

Test steps and samples from 1 January 2024 (`all`), by year, and without the test pixels that share a fire with a training pixel. Mean and SD over the seeds; no test (a single split).
""")
code(r"""
tmp = scores_all[scores_all.cell == "temporal"]
heads = [m for pair in PRIMARY.values() for m in pair]
tab_t = tmp[tmp.subset.isin(["all", "year=2024", "year=2025", "no_shared_history"])].groupby(
    ["kind", "model", "subset"])[heads + ["n_fire_steps", "n_recovery_12m", "n_recovery_24m"]].agg(["mean", "std"])
tab_t.to_csv(C.TABLES / "08a_temporal.csv")
print(tab_t.xs("mean", axis=1, level=1).round(3).to_string())
""")

md(r"""
## 7. Subsets of the multi-task model

High-confidence fire records (detection positives and severity targets of fires without an audit flag; negatives unchanged), and land-cover classes (orchards, 11, and bare ground, 60, reported apart as classes in which fires are hard to separate from unburned ground). Spatial cells: the mean of the five cell means (each the mean over the seeds of its cell), as in the interval table of section 5; the temporal cell apart (mean over its seeds).
""")
code(r"""
mt = scores_all[(scores_all.kind == "mt")]
mt_sp = mt[mt.cell.isin(SPATIAL)]
tab_hc = (mt_sp[mt_sp.subset.isin(["all", "high_confidence"])].groupby(["model", "subset", "cell"])[
    ["pr_auc", "n_fire_steps", "r2_severity"]].mean().groupby(["model", "subset"]).mean())
tab_hc.to_csv(C.TABLES / "08a_high_confidence.csv")
print(tab_hc.round(3).to_string())
lc_rows = mt[mt.subset.str.startswith("lc=")]
lc_cols = heads + ["n_fire_steps", "n_recovery_12m", "n_persistence"]
lc_cell = lc_rows.groupby(["model", "subset", "cell"])[lc_cols].mean().reset_index()      # mean over the seeds
lc_cell["test"] = np.where(lc_cell.cell == "temporal", "temporal", "spatial")
tab_lc = lc_cell.groupby(["model", "subset", "test"])[lc_cols].mean()                     # mean of the cell means
tab_lc.index = tab_lc.index.set_names(["model", "subset", "cell"])                         # cell: spatial or temporal
tab_lc.to_csv(C.TABLES / "08a_by_landcover.csv")
print(tab_lc.round(3).to_string())
""")

md(r"""
## 8. Rule fixed for BiGRU fold0 (tuning log, section 4.4)

One extra BiGRU fold0 run with the configuration of trial 14 is added only if BiGRU is within about 0.03 PR-AUC of the leading model. The rule is applied to the validation PR-AUC of the final runs (mean over the spatial folds and seeds), so that no test result enters it.
""")
code(r"""
val_pr = base[(base.kind == "mt") & base.cell.isin(SPATIAL)].groupby("model").val_pr_auc.mean()
leader = val_pr.drop("bigru", errors="ignore").max()
gap = leader - val_pr.get("bigru", np.nan)
print(val_pr.round(4).to_string())
print(f"gap of BiGRU to the leading other model (validation PR-AUC): {gap:.4f} -> "
      + ("add one BiGRU fold0 run with trial 14" if gap < 0.03 else "no extra run (one-sentence limitation)"))
""")

md(r"""
## 9. Numbers of scored steps and targets

Per cell (seed 100, kind `mt`, subset `all`): detection steps and fire steps, severity targets, recovery targets per horizon, persistence targets (returned and censored).
""")
code(r"""
n_cols = ["n_detection_steps", "n_fire_steps", "n_recovery_12m", "n_recovery_24m", "n_persistence",
          "n_persistence_returned"]
tab_n = base[(base.kind == "mt") & (base.seed == SEEDS[0])].groupby(["cell", "model"])[n_cols].first()
tab_n.to_csv(C.TABLES / "08a_counts.csv")
print(tab_n.to_string())
""")

md(r"""
## 10. Restoration Indicator Score: demonstration with illustrative weights

How the four indicators combine into one score, and how much the ranking of pixels depends on the weighting. The procedure, the weight profiles and the metrics are fixed in `config.py` (`RIS_*`) and printed below; nothing in this section is chosen from its results. It ranks the sampled test pixels only: it is not a regional map, the weights are illustrative, and the score is not validated against restoration outcomes, expert judgment or field data.

**10.1 Per evaluation cell: prediction against analytical score.**
- **Population** (per cell): the burned test pixels, one row per pixel from the regression sample of its last fire, kind `mt`, predictions averaged over the seeds; a pixel enters only if the severity, recovery (horizon of the variant) and persistence targets are all defined, and its class is not excluded from the prioritization (`NOT_PRIORITIZED_CLASSES`). The number of pixels dropped is printed per reason.
- **Indicators** (higher = more need): severity of the last fire; persistence (log days from the last fire); recovery at 24 months with the sign reversed; recurrence, the number of recorded fires of the pixel. Two versions of the same pixels: from the model predictions, and from the analytical targets (censored persistence as the observed follow-up, a lower bound). Recurrence is the same in both.
- **Common scale**: percentile rank (0-1, ties at their average rank) among the population pixels of the same land-cover class (class of the year of the last fire); the variant `rank_all_classes` ranks over all classes together and `recovery_12m` uses the 12-month horizon.
- **RIS** of a profile: weighted sum of the four ranks.
- **Reported** per model and cell: (1) agreement between profiles, Spearman correlation of the scores and Jaccard overlap of the top 10% of pixels, for every pair; (2) agreement of the score from the predictions with the score from the analytical targets, per profile; (3) composition of the top 10% by land-cover class and by number of fires, next to the population. Spatial cells: mean over the five folds and the corrected interval (as in section 5); the temporal cell apart. The analytical score is reported as model `analytical`.

**10.2 Out-of-fold score of every burned pixel.** Every burned kept pixel is a test pixel of exactly one spatial cell (checked). Its last-fire sample is taken from the test predictions of that cell (kind `mt`, seeds averaged) and converted from the standardization of the cell to target units before the cells are put together. A pixel is scored from its predictions whether or not its analytical targets are defined. A burned kept pixel is not scored when its last fire has no regression sample (no t_post), when it has no severity prediction (07 saves severity predictions only where the severity target is defined), when it has no land-cover class, or when its class is not prioritized; the number for each reason is printed. Scored pixels without an analytical recovery target at 24 months are counted by the year of the last fire and by reason (the 24-month window ends after the end of the series, i.e. the last fire is too recent; or the window holds too few clear acquisitions). Percentile ranks: within the land-cover class over all scored burned pixels of the five folds together; main horizon (24 months). Reported: one parquet per model (pixel, coordinates, class, number of fires, fold, the four indicators, their ranks, the RIS of every profile); agreement between the three models (Spearman and top-10% overlap, per profile); the distribution of each predicted indicator and of the RIS by fold, with the median prediction error by fold where the target is defined (a fold effect would show as a shift of the predictions that the targets do not show).

**Map.** Rule (Bar, 15 Dec 2026): if one model has the best mean over the spatial cells (kind `mt`, subset `all`, seeds averaged within each cell) of detection PR-AUC and of the primary metric of every regression head (severity R^2, recovery R^2 at 12 and at 24 months, persistence C-index), the map is drawn for that model only; otherwise for all three. The table that decides the rule is printed; `RIS_MAP_MODEL` (config) is then set by hand to the result: a model name, a list of names, or `"all"` (`None`: no map). The map shows every burned kept pixel: the equal-profile RIS of the scored pixels, and the pixels that are not scored in grey. Pixels removed by the sample design (notebook 01 exclusions) are not in it.

Tables: `08_ris_population.csv`, `08_ris_profiles.csv`, `08_ris_pred_vs_true.csv`, `08_ris_composition.csv` (per cell) and their spatial summaries `08_ris_*_spatial.csv`; `08_ris_pixels_<model>.parquet`, `08_ris_model_agreement.csv`, `08_ris_fold_check.csv`; figures `08a_ris_profile_overlap.png`, `08a_ris_map_<model>.png`. A restarted session computes only what is not yet saved.
""")
code(r"""
import ris
importlib.reload(ris)
PROFILES = C.RIS_PROFILES
ris.check_weights(PROFILES)
print("indicators (higher = more need): severity of the last fire | persistence | recovery, sign reversed | recurrence")
print("weights: severity / persistence / recovery / recurrence")
for name, w in PROFILES.items():
    print(f"  {name:22s} " + " / ".join(f"{x:.2f}" for x in w) + f"   sum {sum(w):.2f}")
print("variants (scope of the percentile ranks, recovery horizon in months):", C.RIS_VARIANTS)
print(f"map model {C.RIS_MAP_MODEL} | top share {C.RIS_TOP_SHARE} | classes flagged below {C.RIS_MIN_CLASS_PIXELS} pixels per cell | "
      f"classes not prioritized {C.NOT_PRIORITIZED_CLASSES} | fire-count bins {C.RIS_FIRE_COUNT_BINS} (last open)")
print("recurrence is the number of recorded fires: identical in the predicted and the analytical score")

PIXEL_LC = fires.sort_values("day").groupby("pixel_id").tail(1).set_index("pixel_id").lc
PIXEL_FIRES = fires.groupby("pixel_id").size()
RIS_KEYS = ("pixel_id", "reg_pixel", "reg_end_day", "reg_last_fire", "sev_pixel", "sev_step", "sev_pred", "sev_true",
            "persistence_pred", "persistence_true", "persistence_mask", "persistence_censored",
            "recovery_pred", "recovery_true", "recovery_mask")
RIS_FILES = {k: C.TABLES / f"08_ris_{k}.csv" for k in ("population", "profiles", "pred_vs_true", "composition")}
if "RATIO" not in globals():        # n_test / n_train of the spatial cells, as in section 5
    RATIO = float(np.mean([(lambda r: (r == "test").sum() / (r == "train").sum())(
        splits.cell_roles(table, c, C.N_FOLDS)) for c in SPATIAL]))


def ris_done():
    f = RIS_FILES["population"]
    return set(map(tuple, pd.read_csv(f)[["cell", "model"]].astype(str).to_numpy())) if f.exists() else set()


def ris_append(name, rows):
    if rows:
        f = RIS_FILES[name]
        pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)


def load_ris(cell_name, model_name):
    preds = []
    for seed in SEEDS:
        path = run_dir(cell_name, "mt", model_name, seed) / "test_predictions.npz"
        if path.exists():
            with np.load(path) as z:
                preds.append({k: z[k] for k in z.files if k in RIS_KEYS or k.startswith("stats_")})
    return preds


def ris_rows(cell_name, model_name, variant, frame, source, n_seeds, dropped, with_targets=False):
    scope = C.RIS_VARIANTS[variant][0]
    rk = ris.ranks(frame, source, scope)
    assert np.isfinite(rk).all() and (rk >= 0).all() and (rk <= 1).all(), "percentile ranks outside [0, 1]"
    ids = frame.pixel_id.to_numpy()
    scores = {name: ris.score(rk, w) for name, w in PROFILES.items()}
    key = {"cell": cell_name, "model": model_name, "variant": variant}
    names = list(PROFILES)
    prof = [{**key, "profile_a": a, "profile_b": b, **ris.agreement(scores[a], scores[b], ids, C.RIS_TOP_SHARE)}
            for i, a in enumerate(names) for b in names[i + 1:]]
    comp = []
    framed = frame.assign(land_cover=frame.lc.astype(str), fires=ris.fire_count_bin(frame.n_fires,
                                                                                    C.RIS_FIRE_COUNT_BINS))
    for name in names:
        top = ris.top_set(scores[name], ids, C.RIS_TOP_SHARE)
        for by in ("land_cover", "fires"):
            c = ris.composition(framed, top, by)
            comp += [{**key, "profile": name, "by": by, **r} for r in c.to_dict("records")]
    vs = []
    if with_targets:
        rk_t = ris.ranks(frame, "true", scope)
        vs = [{**key, "profile": name, **ris.agreement(scores[name], ris.score(rk_t, w), ids, C.RIS_TOP_SHARE)}
              for name, w in PROFILES.items()]
    counts = frame.lc.value_counts()
    small = sorted(int(c) for c in counts.index[counts < C.RIS_MIN_CLASS_PIXELS])
    pop = {**key, "n_seeds": n_seeds, "n_pixels": len(frame), **{f"dropped: {k}": v for k, v in dropped.items()},
           "persistence_censored": int(frame.persistence_censored.sum()),
           "classes_below_min": " ".join(map(str, small))}
    return pop, prof, vs, comp


within_class_checked = False
for cell_name in C.EVALUATION_CELLS:
    done = ris_done()
    todo = [m for m in MODELS if (cell_name, m) not in done]
    if not todo:
        continue
    need_true = (cell_name, "analytical") not in done
    for model_name in todo:
        preds = load_ris(cell_name, model_name)
        if not preds:
            print(f"{cell_name} {model_name}: no test predictions yet")
            continue
        if len(preds) < len(SEEDS):
            print(f"{cell_name} {model_name}: {len(preds)} of {len(SEEDS)} seeds (runs not finished)")
        rows = {"population": [], "profiles": [], "pred_vs_true": [], "composition": []}
        with_true, need_true = need_true, False
        for variant, (scope, horizon) in C.RIS_VARIANTS.items():
            frame, dropped = ris.population(preds, PIXEL_LC, PIXEL_FIRES, HORIZONS.index(horizon), C.STEP_DAYS,
                                            C.NOT_PRIORITIZED_CLASSES)
            if not within_class_checked and scope == "class" and len(frame):
                big = frame.lc.value_counts().index[0]
                sub = frame[frame.lc == big]
                assert np.allclose(ris.ranks(frame, "pred", "class")[frame.lc.to_numpy() == big],
                                   ris.ranks(sub, "pred", "all")), "ranks are not computed within the class"
                within_class_checked = True
                print(f"check: ranks of class {big} equal the ranks of that class alone")
            pop, prof, vs, comp = ris_rows(cell_name, model_name, variant, frame, "pred", len(preds), dropped,
                                           with_targets=True)
            rows["population"].append(pop); rows["profiles"] += prof
            rows["pred_vs_true"] += vs; rows["composition"] += comp
            if with_true:
                pop_t, prof_t, _, comp_t = ris_rows(cell_name, "analytical", variant, frame, "true", len(preds),
                                                    dropped)
                rows["population"].append(pop_t); rows["profiles"] += prof_t; rows["composition"] += comp_t
            if variant == "main":
                n_cls = frame.lc.value_counts().sort_index()
                print(f"{cell_name} {model_name}: {len(frame):,} pixels | dropped {dropped} | censored persistence "
                      f"{int(frame.persistence_censored.sum()):,} | pixels per class "
                      + ", ".join(f"{int(c)}: {n}" + (" (few)" if n < C.RIS_MIN_CLASS_PIXELS else "")
                                  for c, n in n_cls.items()))
        for name in ("profiles", "pred_vs_true", "composition", "population"):       # population last: marks done
            ris_append(name, rows[name])
""")
code(r"""
tabs = {k: pd.read_csv(f) for k, f in RIS_FILES.items() if f.exists()}


def spatial_summary(tab, keys, metrics):
    out = []
    sp = tab[tab.cell.isin(SPATIAL)]
    for k, g in sp.groupby(keys):
        for m in metrics:
            v = g.set_index("cell")[m].reindex(SPATIAL).to_numpy()
            out.append({**dict(zip(keys, k)), "metric": m, **E.corrected_interval(v, test_train_ratio=RATIO)})
    return pd.DataFrame(out)


if tabs:
    prof_sp = spatial_summary(tabs["profiles"], ["model", "variant", "profile_a", "profile_b"],
                              ["spearman", "top_jaccard"])
    prof_sp.to_csv(C.TABLES / "08_ris_profiles_spatial.csv", index=False)
    vs_sp = spatial_summary(tabs["pred_vs_true"], ["model", "variant", "profile"], ["spearman", "top_jaccard"])
    vs_sp.to_csv(C.TABLES / "08_ris_pred_vs_true_spatial.csv", index=False)
    comp_sp = (tabs["composition"][tabs["composition"].cell.isin(SPATIAL)]
               .groupby(["model", "variant", "profile", "by", "value"])[["share_top", "share_population"]].mean()
               .reset_index())
    comp_sp.to_csv(C.TABLES / "08_ris_composition_spatial.csv", index=False)

    print("Population per cell (variant main):")
    pop = tabs["population"]
    same = pop.groupby(["cell", "variant"]).n_pixels.nunique()
    print("check: the same pixels enter for every model and the analytical score:",
          bool((same == 1).all()) or same[same > 1].to_dict())
    print(pop[pop.variant == "main"].drop(columns=["variant"]).to_string(index=False))
    print("\nAgreement between profiles, spatial folds (variant main; mean and corrected 95% interval):")
    show = prof_sp[prof_sp.variant == "main"]
    print(show.pivot_table(index=["model", "profile_a", "profile_b"], columns="metric", values="mean").round(3)
          .to_string())
    print("\nPredicted vs analytical score, spatial folds (variant main):")
    show = vs_sp[vs_sp.variant == "main"][["model", "profile", "metric", "mean", "low", "high", "k"]]
    print(show.round(3).to_string(index=False))
    print("\nTemporal cell (variant main):")
    t_prof = tabs["profiles"][(tabs["profiles"].cell == "temporal") & (tabs["profiles"].variant == "main")]
    t_vs = tabs["pred_vs_true"][(tabs["pred_vs_true"].cell == "temporal") & (tabs["pred_vs_true"].variant == "main")]
    print(t_prof.drop(columns=["cell", "variant"]).round(3).to_string(index=False))
    print(t_vs.drop(columns=["cell", "variant"]).round(3).to_string(index=False))
    print("\nTop 10% by land-cover class, spatial mean (variant main):")
    c = comp_sp[(comp_sp.variant == "main") & (comp_sp.by == "land_cover")]
    print(c.pivot_table(index=["model", "profile"], columns="value", values="share_top").round(3).to_string())
    print("population share by class:",
          c.groupby("value").share_population.mean().round(3).to_dict())
    print("\nTop 10% by number of fires, spatial mean (variant main):")
    c = comp_sp[(comp_sp.variant == "main") & (comp_sp.by == "fires")]
    print(c.pivot_table(index=["model", "profile"], columns="value", values="share_top").round(3).to_string())
    print("population share by number of fires:",
          c.groupby("value").share_population.mean().round(3).to_dict())

    # pairwise overlap of the top 10% between profiles, spatial mean, variant main
    show = prof_sp[(prof_sp.variant == "main") & (prof_sp.metric == "top_jaccard")]
    panels = ["analytical"] + [m for m in MODELS if m in set(show.model)]
    names = list(PROFILES)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4), squeeze=False)
    for ax, model_name in zip(axes[0], panels):
        mat = np.eye(len(names))
        for r in show[show.model == model_name].itertuples():
            i, j = names.index(r.profile_a), names.index(r.profile_b)
            mat[i, j] = mat[j, i] = r.mean
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] > 0.6 else "black")
        labels = [n.replace("_dominant", "") for n in names]
        ax.set_xticks(range(len(names)), labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(names)), labels if ax is axes[0][0] else [], fontsize=7)
        ax.set_title(model_name, fontsize=9)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Jaccard overlap of the top 10%")
    fig.suptitle("Overlap of the top 10% of pixels between weight profiles (spatial folds, mean)", fontsize=9)
    save(fig, "ris_profile_overlap")
    plt.show()
""")

md(r"""
**10.2 Out-of-fold score of every burned pixel**, from the test predictions of the spatial cells (see the description at the top of section 10).
""")
code(r"""
H_MAIN = C.RIS_VARIANTS["main"][1]
PART_DIR = C.TABLES / "08_ris_pixel_parts"
PART_DIR.mkdir(parents=True, exist_ok=True)

# every burned kept pixel is a test pixel of exactly one spatial cell
burned_ids = pixels.pixel_id[pixels.burned.astype(bool)].to_numpy()
test_of = {}
for c in SPATIAL:
    roles = pd.Series(splits.cell_roles(table, c, C.N_FOLDS), index=table.pixel_id.to_numpy())
    test_of[c] = set(roles.index[roles.to_numpy() == "test"])
n_cover = pd.Series({pid: sum(pid in test_of[c] for c in SPATIAL) for pid in burned_ids})
assert (n_cover == 1).all(), f"burned pixels not in exactly one test fold: {n_cover.value_counts().to_dict()}"
FOLD_OF = pd.Series({pid: c for c in SPATIAL for pid in test_of[c]})
print(f"burned kept pixels: {len(burned_ids):,}, each a test pixel of exactly one spatial cell")

for cell_name in SPATIAL:
    for model_name in MODELS:
        part = PART_DIR / f"{model_name}_{cell_name}.parquet"
        if part.exists():
            continue
        preds = load_ris(cell_name, model_name)
        n_diverged = int(runs[(runs.kind == "mt") & (runs.cell == cell_name) & (runs.model == model_name)].diverged.sum())
        if len(preds) < len(SEEDS) - n_diverged:
            print(f"{cell_name} {model_name}: {len(preds)} of {len(SEEDS)} seeds, waiting for 07")
            continue
        if len(preds) < len(SEEDS):
            print(f"{cell_name} {model_name}: {len(preds)} of {len(SEEDS)} seeds (the others diverged in 07)")
        t = ris.last_fire_table(preds, C.STEP_DAYS, HORIZONS)
        t["cell"] = cell_name
        t.to_parquet(part, index=False)

sample = pd.read_parquet(C.SAMPLE_FILE)
XY = next(((a, b) for a, b in (("lon", "lat"), ("longitude", "latitude"), ("x", "y"), ("col", "row"))
           if a in sample.columns and b in sample.columns), None)
assert XY is not None, f"no coordinate columns in {C.SAMPLE_FILE.name}: {list(sample.columns)}"
COORDS = sample.set_index("pixel_id")[list(XY)]
print("coordinates:", XY)
last_day = fires.groupby("pixel_id").day.max()
LAST_YEAR = (START + pd.to_timedelta(last_day, unit="D")).dt.year

PIXEL_TABLES = {}
for model_name in MODELS:
    out = C.TABLES / f"08_ris_pixels_{model_name}.parquet"
    parts = [PART_DIR / f"{model_name}_{c}.parquet" for c in SPATIAL]
    if out.exists():
        PIXEL_TABLES[model_name] = pd.read_parquet(out)
        continue
    if not all(p.exists() for p in parts):
        print(f"{model_name}: per-pixel table waits for all five spatial cells")
        continue
    t = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    assert t.pixel_id.is_unique, "a pixel appears in more than one test fold"
    assert (t.cell.to_numpy() == FOLD_OF.reindex(t.pixel_id).to_numpy()).all(), "pixel taken from the wrong cell"
    missing = set(burned_ids) - set(t.pixel_id)
    t["lc"] = t.pixel_id.map(PIXEL_LC)
    t["n_fires"] = t.pixel_id.map(PIXEL_FIRES)
    t["last_fire_year"] = t.pixel_id.map(LAST_YEAR)
    t = t.rename(columns={"cell": "fold"}).join(COORDS, on="pixel_id")
    s = ris.pixel_scores(t, H_MAIN, PROFILES, C.NOT_PRIORITIZED_CLASSES)
    s.to_parquet(out, index=False)
    PIXEL_TABLES[model_name] = s

T_POST_LAST = pixels.set_index("pixel_id").t_post_last_day if "t_post_last_day" in pixels else None


def not_scored_reasons(s):
    # burned kept pixels that are not scored, by reason, in the order applied (a pixel is counted once)
    in_table = s.set_index("pixel_id")
    missing = pd.Index(burned_ids).difference(in_table.index)
    out = {"burned kept pixels": len(burned_ids), "scored": int(s.scored.sum()),
           "no last-fire regression sample": len(missing)}
    if T_POST_LAST is not None and len(missing):
        out["  of which: last fire without t_post"] = int(T_POST_LAST.reindex(missing).isna().sum())
    left = ~s.scored.to_numpy()
    for reason, bad in (("no severity prediction (severity target undefined)", s.severity_pred.isna().to_numpy()),
                        ("no land-cover class", s.lc.isna().to_numpy()),
                        ("class not prioritized", s.lc.isin(C.NOT_PRIORITIZED_CLASSES).to_numpy())):
        out[reason] = int((left & bad).sum())
        left &= ~bad
    out["other (an indicator not defined)"] = int(left.sum())
    return out


reasons = {m: not_scored_reasons(s) for m, s in PIXEL_TABLES.items()}
if reasons:
    tab_ns = pd.DataFrame(reasons)
    tab_ns.to_csv(C.TABLES / "08_ris_not_scored.csv")
    print("\nBurned kept pixels not scored, by reason (out-of-fold table, main horizon):")
    print(tab_ns.to_string())


def recovery_window_end(ids):
    # end day of the 24-month recovery window of each pixel (notebook 05), from the pixel table or the cell tables
    col = f"recovery_{H_MAIN}m_window_end_day"
    if col in pixels_all.columns:
        return pixels_all.set_index("pixel_id")[col].reindex(ids)
    parts = []
    for c in SPATIAL:
        try:
            parts.append(pd.read_parquet(IN / "controls" / c / "pixels.parquet", columns=["pixel_id", col]))
        except Exception:
            return None
    return pd.concat(parts).drop_duplicates("pixel_id").set_index("pixel_id")[col].reindex(ids)


for model_name, s in PIXEL_TABLES.items():
    sc = s[s.scored]
    no_t = sc[f"recovery_{H_MAIN}m_true"].isna()
    print(f"\n{model_name}: scored pixels without an analytical recovery target at {H_MAIN} months: "
          f"{int(no_t.sum()):,} of {len(sc):,}")
    print(pd.DataFrame({"without target": sc[no_t].groupby("last_fire_year").size(),
                        "with target": sc[~no_t].groupby("last_fire_year").size()}).fillna(0).astype(int).T
          .to_string())
    w_end = recovery_window_end(sc.pixel_id[no_t].to_numpy())
    if w_end is None:
        print("reason not available (no recovery window end in the pixel tables)")
    else:
        recent = int((w_end > meta["series_end_day"]).sum())
        print(f"reason: window ends after the end of the series (last fire too recent) {recent:,} | window complete "
              f"but fewer than {C.RECOVERY_MIN_OBS} clear acquisitions or no window end {int(no_t.sum()) - recent:,}")
    print("RIS (equal) of these pixels vs the others, median:",
          round(float(sc[no_t].ris_equal.median()), 3) if no_t.any() else "-", "|",
          round(float(sc[~no_t].ris_equal.median()), 3))
""")
code(r"""
C.RIS_MAP_MODEL = "all"
""")

code(r"""
# agreement between the three models on the out-of-fold table (pixels scored by every model)
rows = []
models_ready = [m for m in MODELS if m in PIXEL_TABLES]
if len(models_ready) >= 2:
    common = set.intersection(*[set(PIXEL_TABLES[m].pixel_id[PIXEL_TABLES[m].scored]) for m in models_ready])
    ids = np.array(sorted(common))
    sc = {m: PIXEL_TABLES[m].set_index("pixel_id").loc[ids] for m in models_ready}
    for name in PROFILES:
        for i, a in enumerate(models_ready):
            for b in models_ready[i + 1:]:
                rows.append({"profile": name, "model_a": a, "model_b": b, "n_pixels": len(ids),
                             **ris.agreement(sc[a][f"ris_{name}"].to_numpy(), sc[b][f"ris_{name}"].to_numpy(), ids,
                                             C.RIS_TOP_SHARE)})
    tab_models = pd.DataFrame(rows)
    tab_models.to_csv(C.TABLES / "08_ris_model_agreement.csv", index=False)
    print(f"Agreement between models ({len(ids):,} pixels scored by every model):")
    print(tab_models.round(3).to_string(index=False))

# distributions by fold: a fold effect would show as a shift of the predictions not shown by the targets
rows = []
for model_name, s in PIXEL_TABLES.items():
    sc = s[s.scored]
    for ind, pred_col, true_col in (("severity", "severity_pred", "severity_true"),
                                    ("persistence", "persistence_pred", "persistence_true"),
                                    (f"recovery_{H_MAIN}m", f"recovery_{H_MAIN}m_pred", f"recovery_{H_MAIN}m_true"),
                                    ("ris_equal", "ris_equal", None)):
        iqr = float(sc[pred_col].quantile(0.75) - sc[pred_col].quantile(0.25))
        for fold, g in sc.groupby("fold"):
            r = {"model": model_name, "indicator": ind, "fold": fold, "n": len(g),
                 "q25": g[pred_col].quantile(0.25), "median": g[pred_col].median(), "q75": g[pred_col].quantile(0.75),
                 "pooled_iqr": iqr}
            if true_col is not None:
                ok = g[true_col].notna()
                if ind == "persistence":
                    ok &= ~g.persistence_censored        # censored targets are lower bounds
                r["median_true"] = g.loc[ok, true_col].median()
                r["median_error"] = (g.loc[ok, pred_col] - g.loc[ok, true_col]).median()
            rows.append(r)
tab_fold = pd.DataFrame(rows)
if len(tab_fold):
    tab_fold.to_csv(C.TABLES / "08_ris_fold_check.csv", index=False)
    spread = tab_fold.groupby(["model", "indicator"]).agg(
        fold_median_range=("median", lambda v: v.max() - v.min()), pooled_iqr=("pooled_iqr", "first"),
        fold_error_range=("median_error", lambda v: v.max() - v.min()))
    spread["median_range / iqr"] = spread.fold_median_range / spread.pooled_iqr
    spread["error_range / iqr"] = spread.fold_error_range / spread.pooled_iqr
    print("\nBy fold (predicted values; error = prediction - target where the target is defined, persistence "
          "without censored targets):")
    print(tab_fold.round(3).to_string(index=False))
    print("\nRange of the fold medians relative to the pooled interquartile range:")
    print(spread.round(3).to_string())

# Rule for the map (Bar, 15 Dec 2026): one model if it has the best spatial mean of detection and of every
# regression head, otherwise all three
RULE_METRICS = {"detection": "pr_auc", "severity": "r2_severity", "recovery_12m": "r2_recovery_12m",
                "recovery_24m": "r2_recovery_24m", "persistence": "c_persistence"}
sc_all = pd.read_csv(C.TABLES / "08a_run_scores.csv") if (C.TABLES / "08a_run_scores.csv").exists() else None
rule_models = None
if sc_all is not None:
    b = sc_all[(sc_all.kind == "mt") & (sc_all.subset == "all") & sc_all.cell.isin(SPATIAL)]
    per_cell_mean = b.groupby(["model", "cell"])[list(RULE_METRICS.values())].mean()
    n_cells = per_cell_mean.groupby("model").size().reindex(MODELS).fillna(0).astype(int)
    tab_rule = per_cell_mean.groupby("model").mean().reindex(MODELS).T
    tab_rule.index = list(RULE_METRICS)
    tab_rule["best"] = tab_rule[MODELS].idxmax(axis=1)
    print("\nMap rule: mean over the spatial cells (kind mt, subset all, seeds averaged per cell); cells per model:",
          n_cells.to_dict())
    print(tab_rule.round(4).to_string())
    mt_runs = runs[(runs.kind == "mt") & runs.cell.isin(SPATIAL)]
    open_runs = mt_runs[~mt_runs.ready & ~mt_runs.diverged]
    if len(open_runs):
        print(f"rule: waits for {len(open_runs)} mt runs of the spatial cells not finished in 07")
    elif (n_cells == len(SPATIAL)).all():
        best = tab_rule.best.unique()
        rule_models = [best[0]] if len(best) == 1 else list(MODELS)
        tab_rule.to_csv(C.TABLES / "08_ris_map_rule.csv")
        print("rule:", f"{best[0]} is best on every head -> map of {best[0]} only" if len(best) == 1
              else "no model is best on every head -> maps of all three models")
    else:
        print("rule: waits for all five spatial cells of every model")

spec = C.RIS_MAP_MODEL
map_models = [] if spec is None else list(MODELS) if spec == "all" else [spec] if isinstance(spec, str) else list(spec)
if spec is None:
    print("map: RIS_MAP_MODEL is not set (config.py)"
          + (f"; by the rule set it to {rule_models[0]!r}" if rule_models and len(rule_models) == 1
             else "; by the rule set it to 'all'" if rule_models else "") + " and run this cell again")
elif rule_models is not None and sorted(map_models) != sorted(rule_models):
    print(f"note: RIS_MAP_MODEL {spec!r} differs from the rule ({rule_models})")
ready = [m for m in map_models if m in PIXEL_TABLES]
if map_models and len(ready) < len(map_models):
    print("map waits for the per-pixel tables of:", [m for m in map_models if m not in PIXEL_TABLES])
if ready:
    flip = -1 if XY == ("col", "row") else 1          # grid rows increase southward
    fig, axes = plt.subplots(1, len(ready), figsize=(6.0 * len(ready), 7), squeeze=False)
    for ax, model_name in zip(axes[0], ready):
        s = PIXEL_TABLES[model_name]
        sc = s[s.scored]
        ns = COORDS.reindex(pd.Index(burned_ids).difference(sc.pixel_id))     # every burned kept pixel not scored
        ax.scatter(ns[XY[0]], flip * ns[XY[1]], s=0.2, c="0.8", lw=0, rasterized=True)
        im = ax.scatter(sc[XY[0]], flip * sc[XY[1]], s=0.2, c=sc.ris_equal, cmap="viridis", vmin=0, vmax=1, lw=0,
                        rasterized=True)
        ax.set_aspect("equal")
        ax.set_xlabel(XY[0]); ax.set_ylabel(XY[1])
        ax.set_title(f"{model_name}: {len(sc):,} scored, {len(ns):,} not scored (grey)", fontsize=9)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.7, label="RIS, equal profile (percentile-rank scale)")
    fig.suptitle("Out-of-fold RIS of the burned kept pixels (equal weights; illustrative weights, not a regional map)",
                 fontsize=10)
    save(fig, "ris_map_" + ("_".join(ready) if len(ready) < len(MODELS) else "all"))
    plt.show()
""")

md(r"""
## 11. Recovery in the temporal cell by fire record (post hoc)

Added after the test scores (19 Dec 2026), to read the negative R² of recovery in the temporal cell; descriptive, no test. Scoring of the saved test predictions of notebook 07 only (kind `mt`, the five seeds of each model), on the regression samples of the subset `all` (end day from 1 January 2024):
- the number of recovery targets (12 and 24 months) per fire record, with its cleaned date and the spatial fold of its pixels;
- the analytical recovery target (NBR units) of the record with the most samples, of the other temporal test samples, and of the training samples of the temporal cell (mean and SD of the standardization of the targets);
- R², RMSE and bias (mean of prediction minus target) of each run on all samples and without that record, with the same for the baseline of the head (median of land cover x severity quartile of the training pixels).
""")
code(r"""
TMP_REG = runs[(runs.cell == "temporal") & (runs.kind == "mt") & runs.ready].sort_values(["model", "seed"])
rec_key = ev[["pixel_id", "t_post_day", "global_id", "fire_date"]].dropna(subset=["t_post_day"]).drop_duplicates(
    ["pixel_id", "t_post_day"])
fold_of_pixel = table.set_index("pixel_id").fold if "fold" in table else None


def temporal_recovery(d):
    # recovery samples of one temporal run (subset all): record of the fire, target, prediction and baseline in NBR
    # units, one block per horizon
    pred, stats_ = E.load_predictions(d / "test_predictions.npz")
    ids = pred["pixel_id"][pred["reg_pixel"]]
    keep = pred["reg_end_day"] >= CUT_DAY
    out = []
    for k, h in enumerate(HORIZONS):
        m = keep & pred["recovery_mask"][:, k].astype(bool)
        st = stats_[f"recovery_{h}m"]
        out.append(pd.DataFrame({"horizon": h, "pixel_id": ids[m], "t_post_day": pred["reg_end_day"][m],
                                 "true": E.unstandardize(pred["recovery_true"][m, k], st),
                                 "pred": E.unstandardize(pred["recovery_pred"][m, k], st),
                                 "base": E.unstandardize(pred["recovery_base"][m, k], st)}))
    s = pd.concat(out, ignore_index=True).merge(rec_key, on=["pixel_id", "t_post_day"], how="left")
    return s, {h: stats_[f"recovery_{h}m"] for h in HORIZONS}


def summary(t, p):
    r = E.regression_summary(t, p)
    return {"r2": r["r2"], "rmse": r["rmse"], "bias": r["bias"], "n": r["n"]}


samples, rows_t, ref = {}, [], None
for r in TMP_REG.itertuples(index=False):
    s, st = temporal_recovery(run_dir(r.cell, r.kind, r.model, r.seed))
    assert s.global_id.notna().mean() > 0.99, f"{r.model} {r.seed}: samples without a fire record"
    key = s[["horizon", "pixel_id", "t_post_day"]]
    if ref is None:
        ref, ref_stats = key, st
        TOP = (s[s.horizon == HORIZONS[0]].groupby(["global_id", "fire_date"]).size().sort_values(ascending=False)
               .index[0])
    assert key.equals(ref) and st == ref_stats, f"{r.model} {r.seed}: other samples or standardization than the first run"
    samples[(r.model, r.seed)] = s
    for h in HORIZONS:
        sh = s[s.horizon == h]
        top = (sh.global_id == TOP[0]) & (sh.fire_date == TOP[1])
        for subset_name, sel in (("all", np.ones(len(sh), bool)), ("without the largest record", ~top.to_numpy())):
            rows_t.append({"model": r.model, "seed": r.seed, "horizon": h, "samples": subset_name,
                           **{f"model_{k_}": v for k_, v in summary(sh.true[sel], sh.pred[sel]).items()},
                           **{f"baseline_{k_}": v for k_, v in summary(sh.true[sel], sh.base[sel]).items()
                              if k_ != "n"}})
tab_t_rec = pd.DataFrame(rows_t)

# check: on all samples the R² of every run equals the score of section 3
chk = scores_all[(scores_all.cell == "temporal") & (scores_all.kind == "mt") & (scores_all.subset == "all")]
for h in HORIZONS:
    a = tab_t_rec[(tab_t_rec.horizon == h) & (tab_t_rec.samples == "all")].set_index(["model", "seed"]).model_r2
    b = chk.set_index(["model", "seed"])[f"r2_recovery_{h}m"].reindex(a.index)
    assert np.allclose(a, b, atol=1e-4), f"R² of recovery {h} m differs from section 3"

# (a) recovery targets per fire record of the temporal test set
s0 = samples[next(iter(samples))]
by_rec = s0.groupby(["global_id", "fire_date", "horizon"]).size().unstack("horizon").fillna(0).astype(int)
by_rec.columns = [f"samples_{h}m" for h in by_rec.columns]
if fold_of_pixel is not None:
    by_rec["spatial_fold_of_its_pixels"] = s0.groupby(["global_id", "fire_date"]).pixel_id.agg(
        lambda p: ", ".join(str(int(f)) for f in sorted(fold_of_pixel.reindex(p).dropna().unique())))
by_rec = by_rec.sort_values(f"samples_{HORIZONS[0]}m", ascending=False).reset_index()
by_rec.to_csv(C.TABLES / "08a_temporal_recovery_by_record.csv", index=False)
tot = s0.groupby("horizon").size()
print(f"temporal test recovery samples: " + ", ".join(f"{h} m {tot[h]:,}" for h in HORIZONS) +
      f" | fire records {len(by_rec):,}")
print(f"largest record: {TOP[0]} of {pd.Timestamp(TOP[1]).date()}")
print(by_rec.head(10).assign(**{f"share_{h}m": by_rec[f"samples_{h}m"] / tot[h] for h in HORIZONS})
      .head(10).round(3).to_string(index=False))

# (b) the analytical recovery target of the largest record, the other temporal test samples and the training samples
rows_b = []
for h in HORIZONS:
    sh = s0[s0.horizon == h]
    top = (sh.global_id == TOP[0]) & (sh.fire_date == TOP[1])
    for label, v in (("largest record", sh.true[top]), ("other temporal test samples", sh.true[~top])):
        rows_b.append({"horizon": h, "samples": label, "n": len(v), "mean": float(v.mean()), "sd": float(v.std())})
    rows_b.append({"horizon": h, "samples": "training samples of the temporal cell", "n": np.nan,
                   "mean": ref_stats[h][0], "sd": ref_stats[h][1]})
tab_b = pd.DataFrame(rows_b)
tab_b.to_csv(C.TABLES / "08a_temporal_recovery_targets.csv", index=False)
print("\nanalytical recovery target (NBR units; training: the standardization of the targets of the cell):")
print(tab_b.round(4).to_string(index=False))

# (c) scores of every run with and without the largest record
tab_t_rec.to_csv(C.TABLES / "08a_temporal_recovery_without_record.csv", index=False)
show_c = tab_t_rec.groupby(["horizon", "samples", "model"])[["model_r2", "model_rmse", "model_bias", "baseline_r2",
                                                              "baseline_rmse", "baseline_bias", "model_n"]].mean()
print("\nmean over the five seeds (08a_temporal_recovery_without_record.csv holds every run):")
print(show_c.round(3).to_string())
""")
md(r"""
**Temporal test samples scored by the models of the spatial cells (post hoc).** The severity and recovery samples of the temporal test set (subset `all`) are scored with the saved test predictions of the final `mt` runs of the spatial cells: every temporal test pixel is a test pixel of exactly one spatial cell, and its samples are taken from that cell (matched by pixel and prediction point). Per seed, for the seeds whose run exists in all five spatial cells; no training. Each prediction is scored against the target of its own cell (the targets use the controls of the training pixels of each cell); the same spatial predictions against the target of the temporal cell are in the table as a check, with the agreement of the two targets. Groups: all temporal test samples, the record with the most recovery samples, the other samples, and the samples by spatial fold of the pixel (fold 0, folds 1-4). The spatial models are also scored with their seed-averaged prediction (one prediction per sample). Last, the step indices of the inputs: the L-TAE series encoder indexes its positions by step from the start of the grid (`models.LTAEEncoder`), so the largest step of the training inputs of the temporal cell is set against the steps of the temporal test inputs.
""")
code(r"""
from scipy.stats import spearmanr

HEADS_REG = ["severity"] + [f"recovery_{h}m" for h in HORIZONS]
KEY = ["head", "pixel_id", "key", "occ"]
# every fire record with its t_post (a pixel can have two records with the same t_post day or step)
rec_all = ev[["pixel_id", "t_post_day", "global_id", "fire_date"]].dropna(subset=["t_post_day"]).drop_duplicates()
rec_all["t_post_day"] = rec_all.t_post_day.astype(np.int64)
rec_all["step"] = rec_all.t_post_day // STEP
test_t_ids = roles_t.index[roles_t.to_numpy() == "test"]


def reg_samples(d, keep_ids):
    # severity and recovery samples of one run with a prediction point from the temporal cut on, in target units.
    # key: the t_post step (severity) or the t_post day (recovery); occ numbers the samples that share a key (two
    # fires of a pixel with the same t_post), in the order of the prediction file
    pred, st = E.load_predictions(d / "test_predictions.npz")
    ids = pred["pixel_id"]
    out = [pd.DataFrame({"head": "severity", "pixel_id": ids[pred["sev_pixel"]],
                         "key": pred["sev_step"].astype(np.int64),
                         "true": E.unstandardize(pred["sev_true"], st["severity"]),
                         "pred": E.unstandardize(pred["sev_pred"], st["severity"])})]
    out[0] = out[0][out[0].key >= CUT_STEP]
    rid, end = ids[pred["reg_pixel"]], pred["reg_end_day"].astype(np.int64)
    for k, h in enumerate(HORIZONS):
        m = pred["recovery_mask"][:, k].astype(bool) & (end >= CUT_DAY)
        sts = st[f"recovery_{h}m"]
        out.append(pd.DataFrame({"head": f"recovery_{h}m", "pixel_id": rid[m], "key": end[m],
                                 "true": E.unstandardize(pred["recovery_true"][m, k], sts),
                                 "pred": E.unstandardize(pred["recovery_pred"][m, k], sts)}))
    s = pd.concat(out, ignore_index=True)
    s = s[s.pixel_id.isin(keep_ids) & np.isfinite(s.true)].reset_index(drop=True)
    s["occ"] = s.groupby(["head", "pixel_id", "key"]).cumcount()
    return s


def scores_of(t, p):
    ok = np.isfinite(t) & np.isfinite(p)
    r = E.regression_summary(t[ok], p[ok])
    rho = spearmanr(t[ok], p[ok]).correlation if ok.sum() > 2 else np.nan
    return {"r2": r["r2"], "rmse": r["rmse"], "bias": r["bias"], "spearman": float(rho), "n": r["n"]}


# temporal test samples of the temporal cell (one frame per run; the samples are the same in every run)
tmp_runs = runs[(runs.cell == "temporal") & (runs.kind == "mt") & runs.ready]
tmp_pred = {(r.model, r.seed): reg_samples(run_dir(r.cell, r.kind, r.model, r.seed), test_t_ids)
            for r in tmp_runs.itertuples(index=False)}
ref_t = tmp_pred[next(iter(tmp_pred))][KEY + ["true"]]
for k_, s in tmp_pred.items():
    assert s[KEY].equals(ref_t[KEY]), f"{k_}: other samples"
shared_key = ref_t[ref_t.occ > 0].groupby("head").size()
print("samples that share their key with an earlier sample of the same pixel (two fires with the same t_post): " +
      (", ".join(f"{h} {n:,}" for h, n in shared_key.items()) if len(shared_key) else "none"))

# fire records and spatial fold of every sample; a key with two records belongs to the largest record when either is it
cand = pd.concat([
    ref_t[ref_t["head"] == "severity"][KEY].merge(rec_all, left_on=["pixel_id", "key"], right_on=["pixel_id", "step"],
                                                 how="left"),
    ref_t[ref_t["head"] != "severity"][KEY].merge(rec_all, left_on=["pixel_id", "key"],
                                                 right_on=["pixel_id", "t_post_day"], how="left")], ignore_index=True)
cand["is_top"] = (cand.global_id == TOP[0]) & (cand.fire_date == TOP[1])
groups_t = cand.groupby(KEY, sort=False).agg(records=("global_id", "nunique"), largest_record=("is_top", "any"))
groups_t = ref_t[KEY].merge(groups_t.reset_index(), on=KEY, how="left")
cell_of = {}
for cell_name in SPATIAL:
    roles = pd.Series(splits.cell_roles(table, cell_name, C.N_FOLDS), index=table.pixel_id.to_numpy())
    cell_of.update({p_: cell_name for p_ in roles.index[roles.to_numpy() == "test"].intersection(test_t_ids)})
groups_t["spatial_cell"] = groups_t.pixel_id.map(cell_of)
ids_of_cell = {c_: [p_ for p_, c2 in cell_of.items() if c2 == c_] for c_ in SPATIAL}
assert groups_t.spatial_cell.notna().all(), "temporal test pixels outside the test sets of the spatial cells"
print(f"temporal test samples: " + ", ".join(f"{h} {n:,}" for h, n in groups_t.groupby("head").size().items()) +
      f" | without a fire record: {int((groups_t.records == 0).sum())} | with two or more records: "
      f"{int((groups_t.records > 1).sum())}")
print(f"largest record {TOP[0]} of {pd.Timestamp(TOP[1]).date()}: " +
      ", ".join(f"{h} {n:,}" for h, n in groups_t[groups_t.largest_record].groupby("head").size().items()) +
      " | spatial cells of its samples: " +
      ", ".join(sorted(groups_t[groups_t.largest_record].spatial_cell.unique())))

GROUPS = {"all": lambda g: np.ones(len(g), bool),
          "largest record": lambda g: g.largest_record.to_numpy(),
          "other samples": lambda g: ~g.largest_record.to_numpy(),
          "fold0": lambda g: (g.spatial_cell == "fold0").to_numpy(),
          "folds 1-4": lambda g: (g.spatial_cell != "fold0").to_numpy()}

# spatial predictions of the same samples: per seed, every pixel from the spatial cell in which it is a test pixel
sp_runs = runs[runs.cell.isin(SPATIAL) & (runs.kind == "mt") & runs.ready]
rows, sp_pred, n_unmatched = [], {}, {}
for m in MODELS:
    for seed in SEEDS:
        have = sp_runs[(sp_runs.model == m) & (sp_runs.seed == seed)]
        if len(have) < len(SPATIAL):
            print(f"{m} seed {seed}: run missing in {len(SPATIAL) - len(have)} spatial cell(s), seed left out")
            continue
        s = pd.concat([reg_samples(run_dir(c_, "mt", m, seed), ids_of_cell[c_])
                       for c_ in SPATIAL], ignore_index=True)
        s = groups_t.merge(s.rename(columns={"true": "true_own"}), on=KEY, how="left")
        s = s.merge(ref_t.rename(columns={"true": "true_temporal"}), on=KEY, how="left")
        n_unmatched[(m, seed)] = int(s.pred.isna().sum())
        sp_pred[(m, seed)] = s

for (m, seed), s in tmp_pred.items():
    g = groups_t.merge(s, on=KEY, how="left")
    for head in HEADS_REG:
        gh = g[g["head"] == head]
        for name, sel in GROUPS.items():
            x = gh[sel(gh)]
            rows.append({"models_of": "temporal cell", "model": m, "seed": seed, "head": head, "samples": name,
                         "target": "own cell", **scores_of(x.true.to_numpy(), x.pred.to_numpy())})
for (m, seed), s in sp_pred.items():
    for head in HEADS_REG:
        gh = s[s["head"] == head]
        for name, sel in GROUPS.items():
            x = gh[sel(gh)]
            for target, col in (("own cell", "true_own"), ("temporal cell", "true_temporal")):
                rows.append({"models_of": "spatial cells", "model": m, "seed": seed, "head": head, "samples": name,
                             "target": target, **scores_of(x[col].to_numpy(), x.pred.to_numpy())})
tab_cross = pd.DataFrame(rows)
tab_cross.to_csv(C.TABLES / "08a_temporal_test_by_spatial_models.csv", index=False)
print("temporal test samples without a spatial prediction:",
      {f"{m} {s_}": n for (m, s_), n in n_unmatched.items() if n} or "none")
print("seeds per model:", tab_cross.groupby(["models_of", "model"]).seed.nunique().to_dict())

# check: the temporal-cell scores on all samples equal those of section 3
chk = scores_all[(scores_all.cell == "temporal") & (scores_all.kind == "mt") & (scores_all.subset == "all")]
a = tab_cross[(tab_cross.models_of == "temporal cell") & (tab_cross.samples == "all")]
for head in HEADS_REG:
    x = a[a["head"] == head].set_index(["model", "seed"]).r2
    y = chk.set_index(["model", "seed"])[f"r2_{head}"].reindex(x.index)
    assert np.allclose(x, y, atol=1e-4), f"R² of {head} differs from section 3"

# agreement of the targets of the spatial cells and of the temporal cell on the same samples
s0 = sp_pred[next(iter(sp_pred))]
agree = s0.groupby("head")[["true_own", "true_temporal"]].apply(lambda d: pd.Series({
    "n": int(d.true_own.notna().sum()), "pearson": d.true_own.corr(d.true_temporal),
    "median_abs_diff": float((d.true_own - d.true_temporal).abs().median()),
    "p95_abs_diff": float((d.true_own - d.true_temporal).abs().quantile(0.95))}))
print("\ntarget of the spatial cell against the target of the temporal cell (same samples):")
print(agree.round(4).to_string())

own = tab_cross[tab_cross.target == "own cell"].assign(
    samples=lambda d: pd.Categorical(d.samples, categories=list(GROUPS), ordered=True))
show = own.groupby(["head", "samples", "models_of", "model"], observed=True)[
    ["r2", "rmse", "bias", "spearman", "n"]].mean()
print("\nmean over seeds, each prediction against the target of its own cell "
      "(08a_temporal_test_by_spatial_models.csv holds every seed, and the spatial predictions against the temporal "
      "target):")
for head in HEADS_REG:
    print(f"\n{head}")
    print(show.loc[head].round(3).to_string())

# seed-averaged prediction of the spatial models (one prediction per sample)
rows_avg = []
for m in MODELS:
    ks = [k_ for k_ in sp_pred if k_[0] == m]
    if not ks:
        continue
    s = sp_pred[ks[0]][KEY + ["largest_record", "spatial_cell", "true_own"]].copy()
    s["pred"] = np.nanmean(np.stack([sp_pred[k_].pred.to_numpy() for k_ in ks]), axis=0)
    for head in HEADS_REG:
        gh = s[s["head"] == head]
        for name, sel in GROUPS.items():
            x = gh[sel(gh)]
            rows_avg.append({"model": m, "seeds": len(ks), "head": head, "samples": name,
                             **scores_of(x.true_own.to_numpy(), x.pred.to_numpy())})
tab_avg = pd.DataFrame(rows_avg)
tab_avg.to_csv(C.TABLES / "08a_temporal_test_by_spatial_models_seed_mean.csv", index=False)
print("\nspatial models, seed-averaged prediction, R²:")
print(tab_avg.pivot_table(index=["head", "samples"], columns="model", values="r2", sort=False).round(3).to_string())

# step indices of the inputs: training inputs of the temporal cell end on the day before the cut (dataset.label_end_day)
last_train_step = (CUT_DAY - 1) // STEP
rs = ref_t[ref_t["head"] != "severity"].merge(groups_t[KEY + ["largest_record"]], on=KEY)
end_steps = (rs.key // STEP).astype(int)
print(f"\nlargest step index of the inputs of the training pixels of the temporal cell: {last_train_step} "
      f"(day {CUT_DAY - 1}, {(START + pd.Timedelta(days=int(CUT_DAY - 1))).date()})")
print(f"last step of the recovery inputs of the temporal test samples (t_post): min {end_steps.min()}, median "
      f"{int(end_steps.median())}, max {end_steps.max()}; largest record {int(end_steps[rs.largest_record].median())} "
      f"| detection inputs of the test pixels end at the end of the series, step {meta['series_end_day'] // STEP}")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
path = Path(OUT).parent / "08a_test_scores.ipynb"
json.dump(nb, open(path, "w"), indent=1, ensure_ascii=False)
print("written", path, len(cells), "cells")
