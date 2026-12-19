"""Paths and constants shared by every notebook of the pipeline.

Notebooks add `<ROOT>/src` to `sys.path` and import this module, so that a path or a
constant is defined in exactly one place.
"""
import os
from datetime import date
from pathlib import Path

# ------------------------------------------------------------------ folders (Google Drive, mounted in Colab)
ROOT = Path("/content/drive/MyDrive/thesis_final")

DATA = ROOT / "data"
DATA_RAW = DATA / "raw"                  # inputs exactly as received; never modified
DATA_INTERIM = DATA / "interim"          # derived files that feed a later step
DATA_GEE = DATA / "gee_exports"          # tables and rasters exported from Earth Engine
DATA_PROCESSED = DATA / "processed"      # arrays ready for model training

OUTPUTS = ROOT / "outputs"
MODELS = OUTPUTS / "models"
RESULTS = OUTPUTS / "results"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"

# Drive folder used only as the landing place of Earth Engine Drive exports
# (Earth Engine writes to a top-level folder by name); files are moved from here into DATA_GEE or RESULTS.
GEE_DRIVE_LANDING = "thesis_final_gee_landing"
GEE_DRIVE_LANDING_PATH = Path("/content/drive/MyDrive") / GEE_DRIVE_LANDING

# ------------------------------------------------------------------ Earth Engine
GEE_PROJECT = "bar-project-457815"
GEE_ROOT = f"projects/{GEE_PROJECT}/assets/thesis_final"

KKL_ASSET = f"{GEE_ROOT}/fires_kkl"                 # created by notebook 00 from the corrected file
STUDY_AREA_ASSET = f"{GEE_ROOT}/study_area"          # created by notebook 00 from the corrected file
LANDCOVER_ASSET = f"{GEE_ROOT}/landcover_smoothed_yearly"   # copied by notebook 00; WGS 84; alignment checked

# Reference assets uploaded without the datum transformation; used only to compare georeferencing with the assets above.
OLD_KKL_ASSET = f"projects/{GEE_PROJECT}/assets/fires_scars_otef_6991"
OLD_STUDY_AREA_ASSET = f"projects/{GEE_PROJECT}/assets/gaza_envelope_for_decell_Dissolve"
SOURCE_LANDCOVER_ASSET = f"projects/{GEE_PROJECT}/assets/landcover_smoothed_yearly"   # copied unchanged into GEE_ROOT

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
# An acquisition is clear when its Cloud Score+ cs_cdf is at least CLEAR_THRESHOLD and every band holds a physical
# value; no other filter is applied. Single-acquisition noise that passes the threshold stays in the inputs; the
# controls (medians), recovery (median over a window) and persistence (three acquisitions in a row) are robust to it.
CLEAR_THRESHOLD = 0.70
# Single-acquisition NBR spikes, as described in notebook 03d (exploration only; not applied to the data): a departure
# of more than SPIKE_LEVEL from both neighbouring clear acquisitions, in the same direction, while the neighbours lie
# within SPIKE_MAX_GAP_DAYS days and differ by less than SPIKE_LEVEL / 2.
SPIKE_LEVEL = 0.10
SPIKE_MAX_GAP_DAYS = 12
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]   # every 10 m and 20 m band
S2_SCL_BAND = "SCL"                      # Scene Classification of the L2A product (ESA cloud and shadow classes)

# ------------------------------------------------------------------ spatial reference
CRS_UTM = "EPSG:32636"                   # WGS 84 / UTM zone 36N; analysis grid
CRS_WGS84 = "EPSG:4326"
CRS_KKL_SOURCE = "EPSG:6991"             # Israeli Grid 05/12, CRS of the KKL source file
CRS_STUDY_AREA_SOURCE = "EPSG:2039"      # Israeli TM Grid, CRS of the study-area source file
SCALE_M = 10
# The analysis grid is the 10 m lattice of EPSG:32636 (pixel edges at multiples of 10 m). Its extent covers the
# study area and is written by notebook 01 to GRID_FILE; every raster of the pipeline uses this grid.
GRID_FILE = DATA_INTERIM / "grid.json"

# ------------------------------------------------------------------ time
DATE_START = "2017-03-28"                # first date of COPERNICUS/S2_SR_HARMONIZED in the Earth Engine catalog
DATE_END = "2026-11-01"                  # exclusive; Sentinel-2 export runs to the end of October 2026

# ------------------------------------------------------------------ fire inventory
KKL_SOURCE_DIR = DATA_RAW / "kkl_fire_scars"
KKL_SOURCE_FILE = KKL_SOURCE_DIR / "fires_scars_otef_6991.shp"
KKL_CORRECTED_FILE = DATA_INTERIM / "fires_kkl_wgs84.gpkg"
KKL_VALID_DATE_MIN = "2016-01-01"        # earlier dates in the source are placeholders
# Last fire date of the KKL inventory. Fires after it are not recorded, so the detection labels of later acquisitions
# are unknown: those acquisitions are left out of the detection loss and scores (src/dataset.py).
KKL_RECORDS_END = "2025-04-22"

# ------------------------------------------------------------------ study area and land cover
STUDY_AREA_SOURCE_FILE = DATA_RAW / "study_area" / "gaza_envelope_for_decell_Dissolve.shp"
STUDY_AREA_CORRECTED_FILE = DATA_INTERIM / "study_area_wgs84.gpkg"
LANDCOVER_RAW_DIR = DATA_RAW / "landcover_smoothed"  # landcover_smoothed_<year>.tif and based_on_<year>.tif
LANDCOVER_CLASSES = {10: "forest", 11: "orchards", 20: "shrubland", 30: "grassland", 40: "cropland",
                     41: "covered agriculture", 50: "built-up", 60: "bare", 61: "fallow", 80: "water"}
EXCLUDED_CLASSES = [50]                  # built-up pixels are removed from the sample (notebook 01)
NOT_PRIORITIZED_CLASSES = [80]           # water: removed from the indicators, the models and the prioritization
UNMEASURABLE_CLASSES = [11, 60]          # orchards, bare: fires not separable from unburned ground (AUC < 0.7)

# ------------------------------------------------------------------ sample design (notebook 01)
LC_YEARS = list(range(2018, 2026))       # years of the land-cover product
ZONE_SIZE_M = 5000                       # north-south zones (rows of 5 km) and spatial blocks (5 km x 5 km)
FIRE_BUFFER_M = 30                       # unburned pixels lie farther than this from every KKL polygon
UNBURNED_PER_BURNED = 1                  # unburned pixels drawn per burned pixel in each stratum
SAMPLE_SEED = 0

GRID_LAYERS_FILE = DATA_GEE / "01_grid_layers.tif"          # study-area mask and yearly land cover on the grid
SAMPLE_FILE = DATA_INTERIM / "sample_pixels.parquet"        # one row per sampled pixel
FIRE_EVENTS_FILE = DATA_INTERIM / "sample_fire_events.parquet"   # one row per (sampled pixel, KKL polygon)
SAMPLE_ASSET = f"{GEE_ROOT}/sample_pixels"                  # pixel centres of the sample, property pixel_id

# ------------------------------------------------------------------ cleaning of the fire records (notebook 04, src/cleaning.py)
# A fire recorded twice: two records of the same pixel at most MERGE_MAX_GAP_DAYS apart whose polygons overlap by more
# than MERGE_MIN_OVERLAP of the smaller polygon form one event, dated by the earlier record (notebook 03b, section 9).
MERGE_MAX_GAP_DAYS = 7
MERGE_MIN_OVERLAP = 0.8
FIRE_EVENTS_CLEAN_FILE = DATA_INTERIM / "sample_fire_events_clean.parquet"   # FIRE_EVENTS_FILE after cleaning; read by notebook 05
MERGE_LOG_FILE = DATA_INTERIM / "04_merged_records.parquet"                 # one row per merged (pixel, record)
# One polygon drawn twice weeks apart: two records of the same pixel MERGE_MAX_GAP_DAYS + 1 to REMAP_MAX_GAP_DAYS apart
# whose polygons overlap by more than MERGE_MIN_OVERLAP of the smaller polygon, with intersection over union of at least
# REMAP_MIN_IOU and a persistent drop of D below REMAP_MAX_LATER_DROP at the later date, form one event dated by the
# earlier record (notebook 03b, section 12). The drop is read from the date review of notebook 03b (section 10), run on
# the recorded table.
REMAP_MAX_GAP_DAYS = 30
REMAP_MIN_IOU = 0.7
REMAP_MAX_LATER_DROP = 0.05
DATE_REVIEW_FILE = TABLES / "03b_date_review_all.csv"
REMAP_LOG_FILE = DATA_INTERIM / "04_remapped_records.parquet"              # one row per merged (pixel, record)
# Mapping problems noted on the records (not removed): a mapping date more than MAPPING_LAG_MAX_DAYS after the fire
# or before it, and the August 2020 batch of polygons without a fire report (notebook 03b, section 11)
MAPPING_LAG_MAX_DAYS = 30
DATE_FLAG_MIN_SHARE = 0.20               # notebook 04, section 5: share of pixels dropping at another date that flags a record
SMALL_POLYGON_HA = 0.25                  # notebook 04, section 5: polygons below this area are flagged
FIRE_RECORDS_MANIFEST = DATA_INTERIM / "04_fire_records_manifest.json"   # checksum of the frozen fire records

# ------------------------------------------------------------------ per-acquisition export (notebook 02)
GEE_HIGHVOLUME_URL = "https://earthengine-highvolume.googleapis.com"
PIXELS_PER_REQUEST = 20000               # sample pixels per Earth Engine request (consecutive pixel_id, one strip)
EXPORT_WORKERS = 16                      # parallel requests
DATES_PER_REQUEST = 6                    # acquisition dates per request (columns = dates x 14)
TIMESERIES_DIR = DATA_GEE / "02_timeseries"                 # one parquet file per (pixel strip, year)
ACQUISITIONS_FILE = DATA_GEE / "02_acquisitions.csv"        # one row per Sentinel-2 tile acquisition over the study area

# ------------------------------------------------------------------ indicators and features (notebooks 03 and 05)
# Every indicator is computed on D(t) = NBR - median NBR of the unburned pixels of the same north-south zone and
# land-cover class on the same date (src/indicators.py). Values set to None are chosen from notebook 03.
PRE_DAYS = 60                            # longest gap between the fire and the pre-fire acquisition
POST_DAYS = 30                           # longest gap between the fire and the post-fire acquisition
SEVERITY_PRE_DAYS_SHORT = 30            # sensitivity analysis: pre-fire acquisition within 30 days instead of PRE_DAYS
SEVERITY_MEDIAN_N = 3                    # sensitivity analysis: pre-fire level as the median D of the last 3 acquisitions
DATE_TOLERANCE_DAYS = 3                  # acquisitions within this many days of the KKL date are not used (date errors, notebook 03, section 6.3)
RETURN_CONSECUTIVE = 3                   # clear acquisitions in a row at or above the level before the first fire that mark the return (Zhu and Woodcock 2014)
# Controls: pixels not burned up to the date, by the KKL records: the unburned pixels of the sample, and the burned
# pixels on the dates more than DATE_TOLERANCE_DAYS before their first fire (model_inputs.control_observations). The
# choice of the controls uses no later information. A median rests on at least CONTROL_MIN_OBS clear controls; the
# share of D values this removes is reported in notebook 04c (section 3).
CONTROL_MIN_OBS = 20
END_WINDOW_DAYS = None                   # notebook 03 only: end state of the exploratory recovery (last clear acquisition)
SPECTRAL_FEATURES = ["NBR", "MIRBI", "BAIS2", "BAI", "SAVI", "ABAI"]   # chosen in notebook 04b; set to its selection
MODEL_CHANNELS = SPECTRAL_FEATURES        # input channels of the models: the selected indices only, no raw bands
# Channels stored as log(1 + value): BAI = 1 / ((0.1 - red)^2 + (0.06 - NIR)^2) reaches 10^6 where red and NIR are near
# its reference point, beyond the range of the float16 arrays (65,504), and its heavy tail would dominate the
# standardization. The logarithm keeps the order of the values.
LOG_CHANNELS = ["BAI"]
# Tails of the input channels (notebook 04b, section 5): a channel whose standard deviation changes by more than TAIL_SD_CHANGE when
# its values beyond the TAIL_QUANTILE and 1 - TAIL_QUANTILE quantiles are set to those quantiles is clipped at them.
TAIL_QUANTILE = 0.001
TAIL_SD_CHANGE = 0.20
CHANNEL_TREATMENT_FILE = DATA_INTERIM / "04b_channel_treatment.json"   # written by notebook 04b, read by notebook 05
SELECTED_FEATURES_FILE = DATA_INTERIM / "04b_selected_features.json"   # written by notebook 04b
# Choice of the spectral indices and of the channel treatment (notebook 04b, src/feature_selection.py), on the years
# of training and validation only: fires before FEATURE_SELECTION_END on pixels not burned again from that date on,
# and clear acquisitions before it. 2017-2023 are training and validation in every temporal split under discussion.
FEATURE_SELECTION_END = "2024-01-01"
MIN_SEPARATION = 0.70                    # step 1: separation of fires from pseudo-fires (AUC), as for the classes in 03
MAX_REDUNDANCY = 0.90                    # step 2: largest |Spearman| with an index already kept
MAX_VIF = 10                             # step 3: largest variance inflation factor (ranks)
MIN_CLASS_FIRES = 100                    # land-cover classes with at least this many fires enter step 1 by class
N_VALUE_SAMPLE = 300_000                 # clear acquisitions drawn for steps 2-3 and the channel treatment
CONTROL_MEDIANS_FILE = DATA_INTERIM / "05_control_medians.parquet"  # median NBR of the controls, written by notebook 05
# Controls of each evaluation cell: from the training pixels of the cell only (notebook 05, section 2). The targets
# and D of every pixel of a cell rest on them (data/processed/model_inputs/controls/<cell>/, src/dataset.cell_inputs);
# the controls of all pixels (CONTROL_MEDIANS_FILE) serve the exclusions and the descriptive checks of notebook 05.
CONTROL_MEDIANS_CELL_FILE = DATA_INTERIM / "05_control_medians_{cell}.parquet"
MODEL_INPUTS_DIR = DATA_PROCESSED / "model_inputs"                 # arrays and tables of notebook 05 (src/dataset.py)
PSEUDO_DATE_SEED = 0                     # random draw of the pseudo-dates and of the matched exclusions (notebook 05)

# ------------------------------------------------------------------ models (src/models.py, src/losses.py)
STEP_DAYS = 5                            # time step of the model input grid, from DATE_START
N_GRID_STEPS = -(-(date.fromisoformat(DATE_END) - date.fromisoformat(DATE_START)).days // STEP_DAYS)
MODELS_COMPARED = ["ltae", "bigru", "tempcnn"]

# Starting values of the hyperparameters; the tuned values replace them (tuning script).
# L-TAE positional period: the longest wavelength of the encoding, 2 pi T^((d - 2) / d) for d channels per head,
# must exceed the span of the positions. The authors' default T = 1000 was set for one season of acquisitions;
# the whole series spans N_GRID_STEPS * STEP_DAYS (about 3,500 days), which needs T = 10,000 for d >= 8,
# while the +-60-day window is covered by T = 1000. src/models.LTAEEncoder checks both.
MODEL_DEFAULTS = {
    "ltae": {"d_embed": 128, "n_head": 16, "d_k": 8, "d_out": 128, "dropout": 0.2, "window_days": 60,
             "period_series": 10000, "period_window": 1000, "head_hidden": 64},
    "bigru": {"hidden_dim": 128, "n_layers": 1, "dropout": 0.2, "head_hidden": 64},
    "tempcnn": {"hidden_dim": 128, "kernel_size": 5, "dropout": 0.2, "head_hidden": 64},
}
LOSS_DEFAULTS = {"alpha": 0.75, "gamma": 2.0, "lambda_reg": 0.3}

# ------------------------------------------------------------------ inputs and targets of training (src/dataset.py)
# Input channels are standardized with the mean and SD of the training pixels of each evaluation cell (one linear
# scale per channel; the shape of every series is unchanged). The channels differ in range by orders of magnitude
# (NBR within [-1, 1], BAI in the tens to hundreds), and unscaled inputs would let one channel dominate the gradients.
INPUT_STANDARDIZATION = True
# Detection samples end at a day drawn at random every epoch, independent of the labels, or at the end of the series
# in this share of the draws, so that every fire is labelled in at least this share of the epochs (src/dataset.py).
DETECTION_FULL_SERIES_SHARE = 0.5
# Seasonal channels: sin and cos of the day of the year of every clear step, for the three models. Absolute time is
# not an input; the L-TAE keeps the positional encoding of its authors (days since DATE_START). Whether the models
# learn a calendar prior of the fires of this record is assessed by the temporal test, reported by year.
CALENDAR_CHANNELS = True
# Land cover as input: the one-hot class (LANDCOVER_CLASSES) of the map of the calendar year of each acquisition,
# added to every clear step (src/dataset.landcover_map_year): 2017 takes the 2018 map (the first of the product), 2026
# the 2025 map (the last). It characterizes the land cover of the pixel in the observation year. The annual product is
# retrospective, so the channels may carry information acquired after a given step of the same year.
# Control strata of the targets (indicators.add_strata) use the same annual assignment: the map of the year of the fire
# (severity of each fire), of the first fire (recovery and persistence, fixed over the series) or of the pseudo-date
# (unburned pixels); the D of the detection baseline uses the map of the year of each date. Recorded by notebook 05 in
# model_inputs.json and checked by notebooks 06-07.
LANDCOVER_CHANNELS = True
LANDCOVER_INPUT_YEAR = "same_year"
CONTROL_LANDCOVER_YEAR = "event_year"
# Recovery at h months, R_h = median D over [t_last + h - w, t_last + h + w] - D_pre of the first fire, in NBR units
# (0 = back at the level before the first fire). The target is masked when the window is not complete or holds fewer
# than RECOVERY_MIN_OBS clear acquisitions.
RECOVERY_HORIZONS_MONTHS = (12, 24)
RECOVERY_WINDOW_DAYS = 30
RECOVERY_MIN_OBS = 3
# Persistence (full return): days from the last fire to the first of RETURN_CONSECUTIVE clear acquisitions in a row
# with D >= D_pre of the first fire, consecutive acquisitions of the run at most PERSISTENCE_MAX_GAP_DAYS apart; the
# gap is fixed from the check of notebook 05 (section 5.4) on the training pixels of the temporal split.
PERSISTENCE_MAX_GAP_DAYS = 30
# Sensitivity of the definition (notebook 05, section 5.4): a return within a tolerance, the
# PERSISTENCE_TOLERANCE_QUANTILE quantile of D_pre - D(t) after the pseudo-date of the unburned training pixels, per
# land-cover class ("constant") or per class and lag bin ("lag"). The form is constant over the lag when the largest
# quantile of the lag bins of every class is at most TOLERANCE_STABLE_RATIO times the smallest.
PERSISTENCE_TOLERANCE_QUANTILE = 0.95
PERSISTENCE_TOLERANCE_FORM = "lag"
PERSISTENCE_LAG_BINS_DAYS = (0, 91, 365, 730)   # lower edges of the lag bins: 0-3 months, 3-12 months, 1-2 years, >2 years
# Rule of the gap check: 30 days stands when, against 20 days and against no limit, the return day of fewer than
# GAP_CHANGE_SHARE of the pixels that return moves by more than GAP_CHANGE_DAYS days.
TOLERANCE_STABLE_RATIO = 1.25
GAP_CHANGE_SHARE = 0.05
GAP_CHANGE_DAYS = 30

# ------------------------------------------------------------------ evaluation cells (src/splits.py)
# Spatial: 5 km blocks (split_zone, split_block of notebook 01; fires that share pixels joined into one block) assigned
# to N_FOLDS folds, balancing burned pixels (notebook 04b).
# Cell fold k: test = fold k, validation = fold k + 1, training = the other folds.
# Temporal: by the year of the last fire (pseudo-date of an unburned pixel): training up to 2020, validation 2021-2023
# (chronological, with targets mature at 24 months), test 2024-2025. No training or validation label rests on an
# acquisition from TEMPORAL_CUT on: detection windows end before it, recovery targets whose window reaches it are
# masked, and persistence is censored at it. Test labels use the whole series.
N_FOLDS = 5
TEMPORAL_VALIDATION_YEARS = (2021, 2023)
TEMPORAL_TEST_FROM_YEAR = 2024
TEMPORAL_CUT = "2024-01-01"
EVALUATION_CELLS = [f"fold{k}" for k in range(N_FOLDS)] + ["temporal"]
SPLITS_FILE = MODEL_INPUTS_DIR / "splits.parquet"                  # written by notebook 06
FOLDS_FILE = DATA_INTERIM / "04b_spatial_folds.parquet"            # spatial folds, written by notebook 04b

# ------------------------------------------------------------------ training (src/training.py)
# autocast: forward passes under bfloat16 autocast on GPUs with bfloat16 support (src/training.forward); losses and
# scores in float32. eval_batch_size: batch of the validation and test passes (evaluation mode: the outputs do not
# depend on it). num_workers: data-loader processes, one less than the CPUs of the machine (2 to 8); the random ends of
# the detection samples depend on (seed, epoch, sample) only, so the batches do not depend on it.
# cache_eval_batches: the validation batches of a cell are collated once and kept in memory for every later
# validation of the session (training.CachedBatches; identical outputs), as long as at least cache_min_free_gb of
# memory stays available.
TRAINING = {"optimizer": "AdamW", "schedule": "cosine", "grad_clip": 1.0, "eval_batch_size": 1024,
            "num_workers": max(2, min(8, (os.cpu_count() or 2) - 1)), "autocast": True,
            "cache_eval_batches": True, "cache_min_free_gb": 8}

# ------------------------------------------------------------------ hyperparameter tuning (src/tuning.py, notebook 06)
# One study per model and evaluation cell, of the multi-task model (mt: detection with the regression heads).
# Every trial trains on `fidelity` of the training pixels of its cell (below) and is scored on all validation pixels
# of the cell; test pixels are not read. The first trial of every study is the starting configuration (MODEL_DEFAULTS, TUNING_DEFAULTS).
#
# Weight of the regression term: lambda_reg = lambda_ratio x lambda_0, where lambda_0 is the weight at which the two
# terms of the loss are equal for a constant predictor on the training pixels of the cell (detection: the share of
# fire steps; regression: the mean of each standardized target). lambda_0 depends on the data of the cell and on the
# focal-loss parameters, not on the model, so lambda_ratio = 1 is the same balance for every model.
#
# Selection thresholds, measured before the search (notebook 06, section 2): the starting configuration of every
# model is trained with each seed of seed_runs on the cell seed_run_cell; tolerance = SD of its validation PR-AUC
# across the seeds; head_guard = SD of each head score of the rule across the seeds (per model). After the search, the
# rerun_top trials ranked first by the rule and the starting configuration are trained again with every seed of
# seed_runs, and the rule applied to the means over the seeds makes the final choice (src/tuning.py).
# Number of trials: `trials` completed trials; while the selected trial is among the last `recent` completed
# trials, `extension` more are added, up to `max_trials`.
# Fidelity of the search (src/tuning.py): seed runs, trials and reruns train on `fidelity` of the training pixels
# (stratified by the number of fires). No pruning: Optuna does not support it in multi-objective studies.
# Training length, the same for every model, trial, seed run, rerun and final model: at most `epochs` epochs,
# validation every `eval_every` epochs, early stopping once `patience` validations have followed the epoch chosen by
# the rule (training.stop_now; Prechelt 1998; Pelletier et al. 2019 use at most 20 epochs with early stopping).
# Fidelity check: the `fidelity_check_top` trials ranked first in each mt study of `fidelity_check_cell`, trained on
# all pixels. Kinds searched: the multi-task model only; the detection-only model is an ablation of it (FINAL).
TUNING = {"kinds": ["mt"], "trials": 24, "extension": 8, "recent": 4, "max_trials": 40, "epochs": 20,
          "eval_every": 2, "patience": 3, "n_startup_trials": 8, "seed": 42, "seed_runs": [0, 1, 2, 3, 4], "seed_run_cell": "fold0",
          "rerun_top": 2, "fidelity": 0.15, "fidelity_check_cell": "fold0", "fidelity_check_top": 5}
TUNING_DEFAULTS = {"lr": 5e-4, "weight_decay": 1e-4, "batch_size": 128, "alpha": LOSS_DEFAULTS["alpha"],
                   "gamma": LOSS_DEFAULTS["gamma"], "lambda_ratio": 1.0}
# Search space: ("log", low, high), ("float", low, high, step) or ("choice", [values]).
TUNING_SPACE = {
    "common": {"lr": ("log", 1e-4, 3e-3), "weight_decay": ("log", 1e-6, 1e-2), "dropout": ("float", 0.0, 0.5, 0.05),
               "batch_size": ("choice", [64, 128, 256]), "alpha": ("float", 0.25, 0.95, 0.05)},
    "mt": {"lambda_ratio": ("log", 0.1, 10.0)},
    # L-TAE: 8 channels per head as in the authors' configuration (128 channels, 16 heads), d_out = d_embed.
    "ltae": {"d_embed": ("choice", [64, 128, 256]), "d_k": ("choice", [8, 16, 32])},
    "bigru": {"hidden_dim": ("choice", [64, 128, 256]), "n_layers": ("choice", [1, 2])},
    "tempcnn": {"hidden_dim": ("choice", [64, 128, 256]), "kernel_size": ("choice", [3, 5, 7])},
}
LTAE_CHANNELS_PER_HEAD = 8
TUNING_DIR = OUTPUTS / "tuning"                                    # journals, trials and the selected settings

# ------------------------------------------------------------------ final training (notebook 07)
# Every model, kind and evaluation cell is trained with its selected hyperparameters once per seed, with the epochs
# and validation schedule of the search; the epoch is chosen by the selection rule on the validation pixels. The
# seeds were not used in the search or in measuring its thresholds.
# Final training (notebook 07): every model and cell, once per seed, for three kinds, all with the configuration
# selected for mt in its study: mt; det, the ablation of the regression heads (heads off, no gradient; the epoch
# chosen by detection PR-AUC); mt_nolc, the ablation of the land-cover channels (the same model without them).
# kind_settings: the loss of every kind (tuning.make_criterion) and whether the land-cover channels are input.
FINAL = {"seeds": [100, 101, 102, 103, 104], "kinds": ["mt", "det", "mt_nolc"],
         "kind_settings": {"mt": {"loss": "mt", "landcover": True}, "det": {"loss": "det", "landcover": True},
                           "mt_nolc": {"loss": "mt", "landcover": False}}}
FINAL_DIR = OUTPUTS / "final"                                      # weights, histories and predictions of every run

# ------------------------------------------------------------------ RIS demonstration (notebook 08a, section 10)
# The four indicators combined into a Restoration Indicator Score (RIS) on the burned test pixels, under illustrative
# weight profiles fixed before the section is run; not an operational prioritization and not a validated score.
# One row per pixel: the regression sample of its last fire. Indicators, oriented so that a higher value means more
# need: severity S of the last fire; persistence (log days from the last fire); recovery R at the horizon of the
# variant, sign reversed; recurrence, the number of recorded fires of the pixel. Each indicator is converted to its
# percentile rank (0-1, average rank for ties) among the population pixels of the same land-cover class (class of
# the year of the last fire) or of all classes together; the RIS of a profile is the weighted sum of the four ranks.
RIS_INDICATORS = ("severity", "persistence", "recovery", "recurrence")
RIS_PROFILES = {                          # weights of severity / persistence / recovery / recurrence
    "equal": (0.25, 0.25, 0.25, 0.25),
    "severity_dominant": (0.50, 0.20, 0.20, 0.10),
    "persistence_dominant": (0.20, 0.50, 0.20, 0.10),
    "recovery_dominant": (0.20, 0.20, 0.50, 0.10),
    "recurrence_dominant": (0.20, 0.20, 0.10, 0.50),
}
# Variants: (scope of the percentile ranks, recovery horizon in months). "main" is the reported score; the others are
# checks of the normalization and of the horizon.
RIS_VARIANTS = {"main": ("class", 24), "rank_all_classes": ("all", 24), "recovery_12m": ("class", 12)}
RIS_TOP_SHARE = 0.10                      # share of the highest-scoring pixels compared between scores
RIS_MIN_CLASS_PIXELS = 100                # classes with fewer population pixels in a cell are flagged
RIS_FIRE_COUNT_BINS = (1, 2, 3, 4)        # composition by number of recorded fires; the last bin is "4 or more"
# Out-of-fold score of every burned pixel: each burned pixel is scored from the test predictions of the one spatial
# cell whose test fold holds it (kind mt, seeds averaged, values in target units), at the main horizon, with
# percentile ranks within the land-cover class over all burned pixels of the five folds together.
# Model of the map of the out-of-fold score: set after the model comparison of section 5 (None: no map is drawn).
RIS_MAP_MODEL = None
