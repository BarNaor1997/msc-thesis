"""Hyperparameter search (Optuna) and the selection rule (notebook 06; the rule also chooses the epoch in 07).

Studies: one per kind, model and evaluation cell, named '<kind>|<model>|<cell>'.
Weight of the regression term: lambda_reg = lambda_ratio x lambda_0 (training.CellData.lambda_0: the weight at which
detection and regression losses are equal for a constant predictor), so lambda_ratio is comparable across models.
    mt   multi-task (detection and the three regression heads). The sampler is guided by two validation objectives:
         detection PR-AUC and the mean skill of the three heads relative to their baselines (multi-objective TPE).
    det  detection only (regression heads with weight 0, not trained). One objective: validation PR-AUC.
The first trial of every study is the starting configuration (config.MODEL_DEFAULTS and config.TUNING_DEFAULTS).

Selection rule, fixed before the search (applied to the evaluated epochs of a trial, then to the trials of a study).
Head scores: training.SELECTION_SCORES (skill of recovery and persistence relative to their baselines, R^2 of
severity); their mean is the selection score.
    candidates  detection PR-AUC no more than `tolerance` below the best (tolerance: SD of the PR-AUC of the starting
                configuration over the seeds of TUNING["seed_runs"], per model);
    guard       (mt) no head score more than one SD (over the same seeds) below that of the starting configuration;
                if no candidate passes, the guard is dropped and this is recorded;
    choice      the highest selection score (det: the highest PR-AUC).
Rerun: the TUNING["rerun_top"] trials ranked first by the rule, and the starting configuration, are trained again
with every seed of TUNING["seed_runs"]; the rule applied to the means over the seeds makes the final choice.
Divergence: a trial whose training produces a non-finite loss or non-finite validation outputs stops at once and is
recorded as failed (it does not count towards the trials of the study, as a trial that runs out of GPU memory); a
rerun candidate whose training diverges with any seed is not eligible.

Fidelity of the search (fixed before it): every trial, seed run and rerun trains on TUNING["fidelity"] of the
training pixels of the cell (training.CellData.use_train_fraction, stratified by the number of fires) and is scored
on all validation pixels; the final models (notebook 07) train on all pixels (multi-fidelity optimization: Klein et
al. 2017, Bischl et al. 2023).

Training length (fixed before the search, the same for every model, trial, seed run, rerun and final model): at most
TUNING["epochs"] epochs, validation every TUNING["eval_every"] epochs, early stopping once TUNING["patience"]
validations have followed the epoch chosen by the rule (training.stop_now; Prechelt 1998, as Pelletier et al. 2019
for TempCNN). The epoch is chosen on the validation pixels by the rule (seed runs: the highest PR-AUC).
"""
import json
import shutil
from pathlib import Path

import numpy as np
import optuna

import losses
import models
import training

KINDS = ("mt", "det")
HEADS = training.HEADS


# ------------------------------------------------------------------ names
def study_name(kind, model_name, cell):
    return f"{kind}|{model_name}|{cell}"


def parse_study(name):
    kind, model_name, cell = name.split("|")
    return kind, model_name, cell


# ------------------------------------------------------------------ search space
def space_for(space, model_name, kind):
    """Search space of one study: the common parameters, lambda_reg for mt, and the model's own parameters."""
    out = dict(space["common"])
    if kind == "mt":
        out.update(space["mt"])
    out.update(space[model_name])
    return out


def suggest(trial, space):
    params = {}
    for name, spec in space.items():
        if spec[0] == "log":
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif spec[0] == "float":
            params[name] = trial.suggest_float(name, spec[1], spec[2], step=spec[3])
        elif spec[0] == "choice":
            params[name] = trial.suggest_categorical(name, list(spec[1]))
        else:
            raise ValueError(f"unknown kind of parameter {spec[0]}")
    return params


def starting_params(space, model_defaults, tuning_defaults):
    """Values of the starting configuration for the parameters of a study's search space."""
    known = {**model_defaults, **tuning_defaults}
    params = {name: known[name] for name in space}
    for name, spec in space.items():
        v = params[name]
        inside = (v in spec[1]) if spec[0] == "choice" else (spec[1] <= v <= spec[2])
        if not inside:
            raise ValueError(f"starting value {name}={v} lies outside the search space {spec}")
    return params


def model_hparams(model_name, params, model_defaults, ltae_channels_per_head):
    """Hyperparameters for models.build_model: the defaults, overridden by the parameters of the trial."""
    hp = dict(model_defaults)
    hp.update({k: v for k, v in params.items() if k in hp})
    if model_name == "ltae":
        hp["n_head"] = hp["d_embed"] // ltae_channels_per_head
        hp["d_out"] = hp["d_embed"]
    return hp


def lambda_reg(kind, params, gamma, cell):
    """Weight of the regression term of a trial: lambda_ratio x lambda_0 for mt, 0 for det."""
    return params["lambda_ratio"] * cell.lambda_0(params["alpha"], gamma) if kind == "mt" else 0.0


def make_criterion(kind, params, gamma, cell):
    weights = None if kind == "mt" else {h: 0.0 for h in HEADS}
    return losses.MultiTaskLoss(alpha=params["alpha"], gamma=gamma, lambda_reg=lambda_reg(kind, params, gamma, cell),
                                regression_weights=weights)


# ------------------------------------------------------------------ selection rule
def rule_pick(det, skill=None, heads=None, ref_heads=None, tolerance=None, head_guard=None):
    """Index chosen by the selection rule. det: detection PR-AUC per candidate; skill: mean skill of the three
    heads (None: detection only); heads: skill of each head (n x 3); ref_heads: those of the starting configuration
    (None: no guard); tolerance: largest shortfall of PR-AUC from the best; head_guard: largest shortfall of each
    head's skill from the starting configuration (3 values).
    Returns (index, guard_met), guard_met None when no guard applies and False when no candidate passed it (the guard
    is then dropped)."""
    det = np.asarray(det, dtype=float)
    if skill is None:
        return int(np.nanargmax(det)), None
    if tolerance is None or (ref_heads is not None and head_guard is None):
        raise ValueError("tolerance (and head_guard with ref_heads) must be given")
    skill = np.asarray(skill, dtype=float)
    eligible = det >= np.nanmax(det) - tolerance
    guard_met = None
    if ref_heads is not None:
        h = np.asarray(heads, dtype=float)
        ok = np.all(np.nan_to_num(h, nan=-np.inf) >= np.asarray(ref_heads, dtype=float) - np.asarray(head_guard), axis=1)
        guard_met = bool(np.any(eligible & ok))
        if guard_met:
            eligible &= ok
    cand = np.flatnonzero(eligible)
    if np.all(np.isnan(skill[cand])):
        return int(cand[np.nanargmax(det[cand])]), guard_met
    return int(cand[np.nanargmax(skill[cand])]), guard_met


def epoch_selector(with_heads, tolerance):
    """Function choosing the epoch from a training history (list of score dicts) with the selection rule, without
    the guard: PR-AUC within `tolerance` of the best epoch, then the highest selection score (detection only: the
    highest PR-AUC)."""
    def select(history):
        det = [h["pr_auc"] for h in history]
        skill = [training.selection_score(h) for h in history] if with_heads else None
        return rule_pick(det, skill, tolerance=tolerance)[0]
    return select


def thresholds_from_seed_runs(runs):
    """Thresholds of the selection rule of every model from runs of its starting configuration with several seeds.
    runs: {model: [scores of each seed]}. tolerance = SD of the validation PR-AUC across the seeds; score_tolerance =
    SD of the selection score; head_guard = SD of each head score of the rule (training.SELECTION_SCORES)."""
    out = {}
    for m, v in runs.items():
        heads = np.array([training.selection_heads(r) for r in v], dtype=float)
        sel = [training.selection_score(r) for r in v]
        out[m] = {"tolerance": float(np.nanstd([r["pr_auc"] for r in v], ddof=1)),
                  "score_tolerance": float(np.nanstd(sel, ddof=1)),
                  "head_guard": [float(x) for x in np.nanstd(heads, axis=0, ddof=1)],
                  "pr_auc_mean": float(np.nanmean([r["pr_auc"] for r in v])),
                  "selection_score_mean": float(np.nanmean(sel)),
                  "head_scores_mean": {training.SELECTION_SCORES[h]: float(x)
                                       for h, x in zip(HEADS, np.nanmean(heads, axis=0))}}
    return out


def _arrays(trials, kind):
    det = [t.user_attrs["pr_auc"] for t in trials]
    if kind == "det":
        return det, None, None
    return det, [training.selection_score(t.user_attrs) for t in trials], \
        [training.selection_heads(t.user_attrs) for t in trials]


def select_trial(trials, kind, th):
    """Applies the rule to the completed trials of a study (list of optuna FrozenTrial); th: thresholds of the model
    (thresholds_from_seed_runs). Returns (trial, guard_met)."""
    if not trials:
        return None, None
    det, skill, heads = _arrays(trials, kind)
    if kind == "det":
        return trials[rule_pick(det)[0]], None
    start = [i for i, t in enumerate(trials) if t.user_attrs.get("starting_configuration")]
    ref = heads[start[0]] if start else None
    i, guard_met = rule_pick(det, skill, heads, ref, th["tolerance"], th["head_guard"])
    return trials[i], guard_met


def top_trials(trials, kind, th, k):
    """The k trials ranked first by the rule: the trial chosen by the rule, then the trial it chooses among the
    others, and so on; the starting configuration stays the reference of the guard."""
    start = [t for t in trials if t.user_attrs.get("starting_configuration")]
    ref = _arrays(start, kind)[2][0] if start and kind == "mt" else None
    left, out = list(trials), []
    while left and len(out) < k:
        det, skill, heads = _arrays(left, kind)
        i = rule_pick(det)[0] if kind == "det" else rule_pick(det, skill, heads, ref, th["tolerance"],
                                                               th["head_guard"])[0]
        out.append(left.pop(i))
    return out


def select_after_rerun(mean_scores, kind, th, start_key):
    """Final choice of a study from the means over the seeds of the rerun candidates (and of the starting
    configuration, the reference of the guard): {key: mean scores}. A candidate whose training diverged with any
    seed (mean of 'diverged' above 0) is not eligible. Returns (key, guard_met)."""
    keys = [k for k in mean_scores if k == start_key or not mean_scores[k].get("diverged", 0) > 0]
    det = [mean_scores[k]["pr_auc"] for k in keys]
    if kind == "det":
        return keys[rule_pick(det)[0]], None
    skill = [training.selection_score(mean_scores[k]) for k in keys]
    heads = [training.selection_heads(mean_scores[k]) for k in keys]
    ref = training.selection_heads(mean_scores[start_key])
    i, guard_met = rule_pick(det, skill, heads, ref, th["tolerance"], th["head_guard"])
    return keys[i], guard_met


def rerun_means(reruns, numbers, seeds):
    """Means over the seeds of the rerun scores of each trial: {number: {score: mean}}. reruns: the saved reruns of
    a study ({'<trial>|<seed>': scores}); only numeric scores are averaged."""
    out = {}
    for n in numbers:
        runs = [reruns[f"{n}|{s}"] for s in seeds]
        out[n] = {k: float(np.nanmean([r[k] for r in runs])) for k in runs[0] if isinstance(runs[0][k], (int, float))}
    return out


def selection_sensitivity(reruns, numbers, start_number, seeds, kind, th):
    """Choice of a study after the rerun under the thresholds of the protocol (th, measured on the starting
    configuration in cell TUNING["seed_run_cell"]) and under thresholds measured in the same way in the study's own cell:
    the SD over the rerun seeds of the starting configuration (thresholds_from_seed_runs). The candidates, rerun
    scores and rule are the same; only the tolerance and head guards differ. A post-hoc sensitivity analysis: the
    choice of the protocol is the one used by the final models."""
    means = rerun_means(reruns, numbers, seeds)
    cell_th = thresholds_from_seed_runs({"start": [reruns[f"{start_number}|{s}"] for s in seeds]})["start"]
    chosen, guard_met = select_after_rerun(means, kind, th, start_number)
    chosen_cell, guard_met_cell = select_after_rerun(means, kind, cell_th, start_number)
    return {"chosen": chosen, "guard_met": guard_met, "tolerance": th["tolerance"], "head_guard": th["head_guard"],
            "chosen_cell": chosen_cell, "guard_met_cell": guard_met_cell, "tolerance_cell": cell_th["tolerance"],
            "head_guard_cell": cell_th["head_guard"], "changed": chosen_cell != chosen, "means": means}


def required_trials(done, kind, th, cfg):
    """Trials a study needs: cfg['trials']; while the trial selected among the first `required` trials is one of
    the last cfg['recent'] of them, cfg['extension'] more, up to cfg['max_trials']. done: completed trials in order
    of their number."""
    required = cfg["trials"]
    while len(done) >= required and required < cfg["max_trials"]:
        first = done[:required]
        chosen, _ = select_trial(first, kind, th)
        if chosen is None or first.index(chosen) < required - cfg["recent"]:
            break
        required = min(required + cfg["extension"], cfg["max_trials"])
    return required


def chosen_scores(history, chosen, lambda_reg, n_trainable, with_heads, n_evaluations=None):
    """Scores of the chosen epoch with the size of the model, the weight of the regression term, its share in the
    training loss of that epoch (mt) and the last trained epoch (history[n_evaluations - 1]; default: the last of
    the history)."""
    best = dict(history[chosen])
    best["n_trainable"] = n_trainable
    best["lambda_reg"] = lambda_reg
    best["last_epoch"] = history[(n_evaluations or len(history)) - 1]["epoch"]
    if with_heads and best["train_loss_total"] > 0:
        best["regression_share"] = lambda_reg * best["train_loss_regression"] / best["train_loss_total"]
    return best


def diverged_scores(err, model, criterion, train_loader, val_det, val_reg, device, select, cell, with_heads,
                    horizons, n_trainable):
    """Scores of a trial whose training diverged (training.Diverged): the keys of a regular result, every score
    not a number (NaN), last_epoch the epoch at which training diverged and diverged True. The keys are taken from
    the evaluated epochs before the divergence, or, if there were none, from an evaluation of the weights of the
    last epoch with a finite loss. A study records such a trial as failed (its objective values are NaN)."""
    history = err.history
    if not history:
        model.load_state_dict(err.state)
        pred = training.predict(model, val_det, val_reg if with_heads else None, device)
        rec = training.scores(pred, cell.target_stats, with_heads, horizons)
        loss = training.run_epoch(model, criterion, train_loader, device)
        history = [dict(rec, epoch=0, **{f"train_loss_{k}": v for k, v in loss.items()})]
    best = chosen_scores(history, select(history), criterion.lambda_reg, n_trainable, with_heads)
    kept = ("n_trainable", "lambda_reg")
    best = {k: (float("nan") if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in kept else v)
            for k, v in best.items()}
    if with_heads:
        best.setdefault("regression_share", float("nan"))
    best["last_epoch"] = err.epoch
    best["diverged"] = True
    return best


def seed_run_scores(run, patience):
    """Scores of a seed run (stored {"best", "history"}) under early stopping with the epoch of the highest PR-AUC
    (the selector of the seed runs), replayed on its history (early_stopping_choice): a run trained without early
    stopping gives the scores it would have given with it."""
    select = epoch_selector(True, 0.0)
    chosen, n = early_stopping_choice(run["history"], select, patience)
    return chosen_scores(run["history"], chosen, run["best"]["lambda_reg"], run["best"]["n_trainable"], True, n)


def severity_rule_report(histories):
    """Report (not a rule) on severity in the selection score, from training histories (one list of score dicts per
    run, the evaluated epochs of each): the linear relation of the skill of severity against dNBR to its R^2 (on
    one validation set the two differ by a scale and an offset), and for the score with R^2 (the rule) and with the
    skill, the share of the variance of the combined score from each head score (cov(c / 3, total) / var(total)) and
    the Spearman correlation of the two scores over all evaluated epochs."""
    from scipy.stats import spearmanr
    rows = [h for run in histories for h in run]
    r2 = np.array([h["r2_severity"] for h in rows], dtype=float)
    sk = np.array([h["skill_severity"] for h in rows], dtype=float)
    rec = np.array([h["skill_recovery"] for h in rows], dtype=float)
    per = np.array([h["skill_persistence"] for h in rows], dtype=float)
    ok = np.isfinite(r2) & np.isfinite(sk) & np.isfinite(rec) & np.isfinite(per)
    r2, sk, rec, per = r2[ok], sk[ok], rec[ok], per[ok]
    slope, intercept = np.polyfit(r2, sk, 1)
    out = {"points": int(ok.sum()), "slope": float(slope), "intercept": float(intercept),
           "max_abs_residual": float(np.max(np.abs(sk - (intercept + slope * r2))))}
    for name, sev in (("r2", r2), ("skill", sk)):
        comps = np.stack([sev, rec, per])
        total = comps.mean(0)
        var = total.var(ddof=1)
        for head, c in zip(("severity", "recovery", "persistence"), comps):
            out[f"share_{head}_{name}"] = float(np.cov(c / 3, total)[0, 1] / var) if var > 0 else float("nan")
    a, b = np.mean([r2, rec, per], 0), np.mean([sk, rec, per], 0)
    out["spearman_r2_vs_skill"] = float(spearmanr(a, b)[0])
    return out


def early_stopping_choice(history, select, patience):
    """Replays early stopping (training.stop_now) on a history evaluated beyond the stop. Returns (chosen index, number
    of evaluations up to the stop). A history from training.fit with the same select and patience is returned
    unchanged."""
    for n in range(1, len(history) + 1):
        chosen = select(history[:n])
        if training.stop_now(n, chosen, patience):
            return chosen, n
    return select(history), len(history)


# ------------------------------------------------------------------ one trial
def train_trial(model_name, kind, params, cell, device, n_steps, step_days, model_defaults, ltae_channels_per_head,
                gamma, epochs, eval_every, tolerance, seed, grad_clip, num_workers=0, eval_batch_size=256,
                return_model=False, patience=None, cache_eval=False, cache_min_free_gb=8):
    """Trains one configuration on the training samples of the cell (all pixels, or the share set by
    cell.use_train_fraction) for at most `epochs` epochs with early stopping (patience: validations after the chosen
    epoch), and scores it on all its validation pixels. With cache_eval, the validation batches of the cell are
    collated once per session and reused (CellData.eval_loader; identical scores). Returns (scores of the chosen
    epoch, history), and the model with the weights of that epoch if return_model."""
    training.set_seed(seed)
    hp = model_hparams(model_name, params, model_defaults, ltae_channels_per_head)
    horizons = cell.cfg["horizons_months"]
    model = models.build_model(model_name, cell.n_channels, n_steps, step_days, hp, len(horizons)).to(device)
    criterion = make_criterion(kind, params, gamma, cell)
    with_heads = kind == "mt"
    train_loader = cell.loader("train_mt" if with_heads else "train_det", params["batch_size"], shuffle=True,
                               seed=seed, num_workers=num_workers)
    val_det = cell.eval_loader("val_det", eval_batch_size, num_workers, cache_eval, cache_min_free_gb)
    val_reg = cell.eval_loader("val_reg", eval_batch_size, num_workers, cache_eval, cache_min_free_gb)
    select = epoch_selector(with_heads, tolerance)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    try:
        history, chosen = training.fit(model, criterion, train_loader, val_det, val_reg, device, params["lr"],
                                       params["weight_decay"], epochs, training.eval_epochs(epochs, eval_every),
                                       select, cell.target_stats, with_heads, grad_clip, horizons, patience=patience)
    except training.Diverged as err:
        if return_model:
            raise
        best = diverged_scores(err, model, criterion, train_loader, val_det, val_reg, device, select, cell,
                               with_heads, horizons, n_trainable)
        del model
        return best, err.history
    best = chosen_scores(history, chosen, criterion.lambda_reg, n_trainable, with_heads)
    best["diverged"] = False
    if return_model:
        return best, history, model
    del model
    return best, history


# ------------------------------------------------------------------ storage
def journal_storage(path):
    """Optuna journal storage in a local file (one file per study)."""
    from optuna.storages.journal import JournalFileBackend
    return optuna.storages.JournalStorage(JournalFileBackend(str(path)))


def load_study(name, local_journal, n_startup_trials, seed):
    """Study with a multivariate TPE sampler. Every study starts with the same seed, so the random start-up trials
    of an uninterrupted study are the same points of the common parameters for every model and cell. A study
    resumed from its journal draws with seed + the number of trials in the journal: the random state of the sampler
    is not stored, and the same seed would repeat the start-up trials already run."""
    kind = parse_study(name)[0]
    directions = ["maximize", "maximize"] if kind == "mt" else ["maximize"]

    def sampler(s):
        return optuna.samplers.TPESampler(seed=s, multivariate=True, n_startup_trials=n_startup_trials)

    study = optuna.create_study(study_name=name, storage=journal_storage(local_journal), directions=directions,
                                sampler=sampler(seed), load_if_exists=True)
    if study.trials:
        study.sampler = sampler(seed + len(study.trials))
    return study


def copy_file(src, dst):
    """Copy through a temporary name, so that an interrupted copy never replaces a complete file."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def journal_file(name):
    return name.replace("|", "__") + ".log"


def completed_trials(study):
    return study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=float))
