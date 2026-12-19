# thesis_final

Pipeline of the M.Sc. thesis: Sentinel-2 time series and deep learning for post-fire restoration priorities in the Western Negev.

## Layout

```
thesis_final/
  notebooks/   one numbered notebook per pipeline step, run in order
  src/         shared Python modules: config.py (every path and constant), spectral.py (indices,
               clear-observation mask), indicators.py (fire events, controls, control-normalized NBR measures),
               exploration.py (notebook 03 strip by strip, histogram medians), cleaning.py (date review and
               merging of fire records), feature_selection.py (choice of the spectral indices), model_inputs.py (controls, series and
               indicator quantities of every pixel), dataset.py (targets of a cell, detection and regression
               samples, batches), baselines.py (baselines of every head), models.py (L-TAE, BiGRU and TempCNN
               encoders with common heads), losses.py (multi-task loss), splits.py (spatial folds and temporal
               split), training.py (data of an evaluation cell, training loop, prediction, scores relative to
               the baselines), tuning.py (Optuna search, the selection rule and the rerun of the candidates)
  third_party/ ltae/: the authors' L-TAE module, unchanged, with its MIT licence and provenance
  tests/       checks of the record merging, the choice of the indices, models, losses, samples, targets, baselines, splits, scores and the selection rule
               (python -m pytest tests/ -q)
  data/        not in this repository (see Rules)
    raw/          inputs exactly as received; never modified
    interim/      derived files that feed a later step
    gee_exports/  tables and rasters exported from Earth Engine
    processed/    arrays ready for model training
  outputs/     not in this repository (see Rules)
    models/  results/  figures/  tables/
```

Rules:
- Every notebook reads its inputs from `data/` or from Earth Engine assets under `projects/bar-project-457815/assets/thesis_final/`, and writes only to its own named outputs. Nothing is edited by hand between steps.
- Paths and constants live in `src/config.py` only.
- `data/` holds licensed inventory data (JNF) and is never published; `outputs/` and the notebook outputs derive from it and are not published either.

## Notebooks

Run in the order of the table. Every notebook answers one question; the decisions it sets live in `src/config.py` or in a file that a later notebook reads, so that each decision can be traced to the notebook that justifies it.

| # | Notebook | Question | Decisions and outputs read later |
|---|---|---|---|
| 00 | `00_reference_layers.ipynb` | Are the JNF inventory, the study area and the land cover on the right datum and aligned with Sentinel-2? | corrected layers, Earth Engine assets |
| 01 | `01_sample_design.ipynb` | Which pixels enter the study? | 10 m grid, sample of all burned pixels and matched unburned pixels, 5 km blocks (`sample_pixels.parquet`, `sample_fire_events.parquet`) |
| 02 | `02_export_acquisitions.ipynb` | What did Sentinel-2 observe at every sample pixel? | every acquisition 2017-2026, ten bands, SCL and Cloud Score+, no mask at export |
| 03 | `03_data_exploration.ipynb` | What do the data and the indicators look like? | the indicator definitions on D, `PRE_DAYS`, `POST_DAYS`, `DATE_TOLERANCE_DAYS`, the block size |
| 03b | `03b_fires_below_noise.ipynb` | Why do some JNF fires show no spectral drop? | the date review and the close-record pairs read by notebook 04 |
| 03c | `03c_manual_date_review.ipynb` | For the 32 high-confidence records with a burn at another date, what is the right date? | the decision on each record (`date_review_04.py`), applied in notebook 04 |
| 03d | `03d_haze_check.ipynb` | Does haze or thin cloud pass the cloud mask and bias the severity? | `CLEAR_THRESHOLD` 0.70, the spike filter (`SPIKE_LEVEL`, `SPIKE_MAX_GAP_DAYS`) |
| 03e | `03e_channel_values.ipynb` | Do the candidate indices hold extreme or non-finite values, and why? | `LOG_CHANNELS`, the tail rule (`TAIL_QUANTILE`, `TAIL_SD_CHANGE`); descriptive, writes no file |
| 04 | `04_data_cleaning.ipynb` | Which fire records must be corrected, and how reliable is each record? | re-dated records, merged duplicate and re-mapped records (each event lists the records it absorbed), notes on mapping problems, quality flags and the high-confidence set; the cleaned table is frozen with its checksum (`sample_fire_events_clean.parquet`, `04_fire_records_manifest.json`) |
| 04b | `04b_folds_and_features.ipynb` | Which pixels form each spatial fold, and which spectral indices do the models receive? | folds by fire group (`04b_spatial_folds.parquet`), the indices and the treatment of their tails, chosen on fires and acquisitions before `FEATURE_SELECTION_END` (`04b_selected_features.json`, `04b_channel_treatment.json`) |
| 04c | `04c_observation_checks.ipynb` | Do the cloud threshold and the controls hold up: threshold confirmed on the training data of every cell, availability by season and land cover, the number and the definition of the controls, the choice of the temporal validation years? | tables for the decisions of the protocol; changes no setting |
| 05 | `05_model_inputs.ipynb` | What is the series and the target of every pixel? | controls not burned up to the date (at least 20), the whole series of every pixel with D, the detection step and the prediction point of every fire, severity with its baseline and variants, recovery at 12 and 24 months from the last fire, exclusions (`data/processed/model_inputs/`); checks of the largest gap of persistence, of the sensitivity of its definition and of the fire signal against the variation without a fire |
| 06 | `06_tuning.ipynb` | Which hyperparameters, chosen on validation only? | evaluation cells (`splits.parquet`: five spatial folds; temporal training to 2020, validation 2021-2023, test from 2024), the short run (leakage, scales of the losses, detection by the position of the fire), thresholds of the selection rule from five seeds |
| 06a-06e2 | `06a_search_ltae_1.ipynb`, `06b_search_ltae_2.ipynb`, `06c_search_bigru_1.ipynb`, `06d_search_bigru_2.ipynb`, `06d2_search_bigru_3.ipynb`, `06e_search_tempcnn.ipynb`, `06e2_search_tempcnn_2.ipynb` | The search of each model on its evaluation cells | Optuna studies, the selection rule, reruns of the top candidates on five seeds |
| 06f | `06f_summary.ipynb` | Which configuration for each model, kind and cell? | `tuning_selected.json`, read by notebook 07 |
| 07a-07c | `07a_final_training_1.ipynb`, `07b_final_training_2.ipynb`, `07c_final_training_3.ipynb` | Final models | weights, predictions and detection thresholds of every model, kind (`mt`, `det`, `mt_nolc`), cell and seed (five seeds) |
| 08a | `08a_test_scores.ipynb` | How well do the models do on the test pixels, against the baselines and the ablations? | test scores of every run, threshold and epoch chosen on validation |
| 08b1-08b3 | `08b1_test_inference_1.ipynb`, `08b2_test_inference_2.ipynb`, `08b3_test_inference_3.ipynb` | Analyses that need predictions the saved files do not hold | event-level detection, lag and false alarms (method in the docstring of `src/inference.py`) |
| 08c | `08c_persistence_month_baseline.ipynb` | How much of the persistence skill comes from the month of the fire? | persistence baseline by month of the fire |
| 08d | `08d_operational_inference.ipynb` | What do the regression heads predict at the model's own alarms? | predictions at the recorded fires and at the first alarm of every alarm event, seed 100 |
| 09 | `09_figures_methods.ipynb` | Figures and tables of the thesis | figures (PNG, 300 dpi, and PDF) with their captions, and the read-only checks behind numbers quoted in the thesis |

## Encoders

| Model | Encoder | Source |
|---|---|---|
| L-TAE | `third_party/ltae/ltae.py`, unchanged; padding mask on the attention scores added in `src/models.py` | Sainte Fare Garnot and Landrieu (2020), github.com/VSainteuf/lightweight-temporal-attention-pytorch, commit d8f99bd, MIT; mask as in Sainte Fare Garnot and Landrieu (2021), github.com/VSainteuf/utae-paps |
| BiGRU | `torch.nn.GRU`, bidirectional, packed sequences | PyTorch |
| TempCNN | three blocks Conv1d, BatchNorm1d, ReLU, Dropout | Pelletier et al. (2019); equal to the BreizhCrops block (`tests/check_tempcnn_reference.py`) |

The focal loss is `torchvision.ops.sigmoid_focal_loss` (Lin et al. 2017).

## External layers

Every Earth Engine asset of the pipeline lives in `projects/bar-project-457815/assets/thesis_final/`; assets outside that folder belong to the earlier pipeline.


Three external layers enter the pipeline; each has an alignment check in code.

| Layer | Source file (`data/raw`) | CRS of the source | Earth Engine asset | Alignment |
|---|---|---|---|
| JNF fire-scar inventory | `kkl_fire_scars/fires_scars_otef_6991.shp` | Israeli Grid 05/12 (EPSG:6991) | `thesis_final/fires_kkl`, created by notebook 00 | notebook 00, section 5 |
| Study-area boundary | `study_area/gaza_envelope_for_decell_Dissolve.shp` | Israeli TM Grid (EPSG:2039) | `thesis_final/study_area`, created by notebook 00 | administrative line; converted with the official transformation |
| Land cover, yearly 2018-2025 | `landcover_smoothed/landcover_smoothed_<year>.tif`, `based_on_<year>.tif` | WGS 84 | `thesis_final/landcover_smoothed_yearly`, copied unchanged by notebook 00 | checked 19 Nov 2026 per source layer at 10 m: best fit at offset (0, 0) |

Assets of the earlier pipeline that were uploaded directly from the Israeli grids (`fires_scars_otef_6991`, `gaza_envelope_for_decell_Dissolve`) are displaced by about 65 m west and 43 m south and are used only for comparison in notebook 00.

## Masks

Built-up land cover (class 50) is removed from the analysis. No other mask is used: the earlier infrastructure mask is not part of this pipeline. Roads narrower than a 10 m pixel are not removed; OpenStreetMap roads are used only in the evaluation, to test whether false detections concentrate near roads.
