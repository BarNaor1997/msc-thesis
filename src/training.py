"""Data of an evaluation cell, the training loop, prediction and validation scores (notebooks 06-08).

Within a cell, the standardization of the input channels and of the regression targets and the baselines use the
training pixels only; validation pixels choose the epoch, the hyperparameters and the detection threshold; test
pixels are used only for reporting.

Scores (scikit-learn and lifelines implementations), on the validation or test pixels of a cell:
    pr_auc, roc_auc        detection over the clear steps of the whole series (average precision, ROC AUC), and
                           pr_auc_drop_d, pr_auc_drop_nbr of the two detection baselines (src/baselines.py)
    f1, threshold          the highest F1 over the thresholds, and the threshold (chosen on the validation pixels)
    r2_<head>, mae_<head>  severity (fires of the regression samples, at the detection step), recovery at each horizon
                           (recovery_<h>m), persistence (log days, pixels that returned); MAE in the units of the target
    c_persistence          concordance index of persistence over the regression samples with a defined value,
                           pixels that did not return counted as censored (Harrell et al. 1982), and of its baseline
    skill_<head>           score relative to the baseline of the head: 1 - MSE / MSE_baseline for severity and recovery
                           (recovery: the mean over the horizons), (C - C_baseline) / (1 - C_baseline) for persistence
    skill_mean             mean of the three skills
    selection_score        mean of the head scores of the selection rule (SELECTION_SCORES)
"""
import copy
import random
import time

import psutil

import numpy as np
import torch
from lifelines.utils import concordance_index
from torchvision.ops import sigmoid_focal_loss
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score

import baselines
import dataset

HEADS = ("severity", "recovery", "persistence")
# Score of each head in the selection rule of notebook 06: a score relative to a baseline, on comparable scales.
# Severity enters by R^2 (baseline: the mean of the target). Its spectral baseline, dNBR, is nearly the target itself
# (Spearman 0.956, notebook 05), so 1 - MSE / MSE_dNBR divides by a very small error: across the seeds of the starting
# configurations its SD is 0.07-0.18, against 0.01-0.03 for the other heads and 0.006-0.015 for the R^2 of severity.
# The skill of severity against dNBR is reported in the evaluation (notebook 08).
SELECTION_SCORES = {"severity": "r2_severity", "recovery": "skill_recovery", "persistence": "skill_persistence"}


def selection_heads(scores_):
    """Scores of the three heads in the selection rule, from a dict of scores."""
    return [scores_[SELECTION_SCORES[h]] for h in HEADS]


def selection_score(scores_):
    """Mean of the head scores of the selection rule."""
    return float(np.mean(selection_heads(scores_)))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ data of an evaluation cell
class CellData:
    """Pixels of one evaluation cell with their targets, baselines and samples.

    pixels: kept pixels (no exclusion reason), aligned with roles ('train', 'val', 'test' or None).
    cfg: step_days, tol, standardize, calendar_start (None or day of the year), landcover (None or the settings of
    the land-cover channels, src/dataset.Collate; the pixels then carry lc_<year> columns), temporal (bool), cut_day,
    series_end_day, records_end_day, horizons_months, full_share, and the persistence settings of
    src/dataset.build_targets (n_consecutive, max_gap_days).

    Samples (src/dataset.PixelSeries): 'train_mt' (detection with random ends and regression samples), 'train_det'
    (detection only), and for each role r of 'val' and 'test', 'r_det' (detection on the whole series) and 'r_reg'
    (regression samples)."""

    def __init__(self, pixels, fires, arrays, roles, cfg):
        roles = np.asarray(roles, dtype=object)
        used = np.isin(roles, ("train", "val", "test"))
        px, roles = pixels[used].reset_index(drop=True), roles[used]
        self.cfg = cfg
        label_end = dataset.label_end_day(roles, cfg["temporal"], cfg["cut_day"], cfg["series_end_day"])
        px, self.target_stats = dataset.build_targets(px, fires, arrays, roles, label_end, cfg)
        train = roles == "train"
        px = baselines.regression_baselines(px, train & px.regression_sample.to_numpy(bool), cfg["horizons_months"])
        n_features = arrays["obs_features"].shape[1]
        if cfg["standardize"]:
            self.feature_mean, self.feature_sd = dataset.feature_statistics(px[train], arrays, label_end[train])
        else:
            self.feature_mean, self.feature_sd = np.zeros(n_features, np.float32), np.ones(n_features, np.float32)
        self._n_features = n_features
        self.use_landcover(cfg.get("landcover") is not None)
        self.frames = {r: px[roles == r].reset_index(drop=True) for r in ("train", "val", "test")}
        self.fires_table = fires
        ends = {r: label_end[roles == r] for r in ("train", "val", "test")}
        common = dict(fires=fires, arrays=arrays, horizons_months=cfg["horizons_months"],
                      records_end_day=cfg["records_end_day"])
        self._train_samples = {"train_mt": dict(detection="random", regression=True, full_share=cfg["full_share"]),
                               "train_det": dict(detection="random", full_share=cfg["full_share"])}
        self._common, self._train_end = common, ends["train"]
        self.datasets = {name: dataset.PixelSeries(self.frames["train"], label_end=ends["train"], **kw, **common)
                         for name, kw in self._train_samples.items()}
        for r in ("val", "test"):
            self.datasets[f"{r}_det"] = dataset.PixelSeries(self.frames[r], label_end=ends[r], detection="full",
                                                            **common)
            self.datasets[f"{r}_reg"] = dataset.PixelSeries(self.frames[r], label_end=ends[r], regression=True,
                                                            **common)
        self.full_train = {k: self.datasets[k] for k in ("train_mt", "train_det")}
        self.train_fraction = 1.0
        self.constant_predictor = self._constant_predictor(cfg.get("num_workers", 0))

    def use_landcover(self, enabled):
        """Batches with (enabled) or without the land-cover channels of cfg["landcover"]; sets self.collate and
        self.n_channels. Loaders made before a change keep the former batches."""
        cfg = self.cfg
        self.landcover = bool(enabled) and cfg.get("landcover") is not None
        self.collate = dataset.Collate(cfg["step_days"], cfg["tol"], self.feature_mean, self.feature_sd,
                                       *self.target_stats["severity"], len(cfg["horizons_months"]),
                                       cfg["records_end_day"], calendar_start=cfg["calendar_start"],
                                       landcover=cfg["landcover"] if self.landcover else None)
        self.n_channels = self.collate.n_channels(self._n_features)
        self._eval_cache = {}

    def use_train_fraction(self, fraction, seed=0):
        """Trains on a share of the training pixels (reduced fidelity of the search): `fraction` of the pixels of
        every stratum of the number of fires (0, 1, 2, 3 or more), drawn once with `seed`; 1.0 restores all pixels.
        Standardization, targets, baselines and lambda_0 stay those of all training pixels of the cell, and the
        validation and test samples are unchanged."""
        self.train_fraction = float(fraction)
        if fraction >= 1.0:
            self.datasets.update(self.full_train)
            return
        frame = self.frames["train"]
        n_fires = frame.pixel_id.map(self.fires_table.pixel_id.value_counts()).fillna(0).to_numpy(np.int64)
        stratum = np.minimum(n_fires, 3)
        rng = np.random.default_rng(seed)
        keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(stratum == k),
                                                  int(round(fraction * np.sum(stratum == k))), replace=False)
                                       for k in np.unique(stratum)]))
        for name, kw in self._train_samples.items():
            self.datasets[name] = dataset.PixelSeries(frame.iloc[keep], label_end=self._train_end[keep], **kw,
                                                      **self._common)

    def counts(self):
        """Samples and targets of every role: pixels, regression samples (one per event), last-fire samples (those
        with recovery and persistence) and the valid targets of each head (eligible events and pixels per
        target)."""
        out = {}
        for r, f in self.frames.items():
            reg = f.regression_sample.to_numpy(bool)
            ds = self.full_train["train_mt"] if r == "train" else self.datasets[f"{r}_reg"]
            out[r] = {"pixels": len(f), "burned": int(f.burned.sum()),
                      "regression_samples (events)": int(len(ds.reg_pixel)),
                      "last-fire samples": int(ds.reg_last.sum()), "pixels with a last-fire sample": int(reg.sum()),
                      **{f"recovery_{h}m": int(f[f"recovery_{h}m_mask"].sum()) for h in self.cfg["horizons_months"]},
                      "persistence": int(f.persistence_mask.sum()),
                      "persistence_censored": int(f.persistence_censored.sum())}
        return out

    def _constant_predictor(self, num_workers):
        """Counts of fire and non-fire steps of detection_mask over the training samples, and the regression loss of
        a constant predictor (the training mean, 0 for standardized targets) for each head, as in
        losses.MultiTaskLoss (recovery: mean over the horizons; persistence: one-sided term for censored pixels)."""
        n_fire = n_steps = 0
        sums = {"severity": 0.0, "persistence": 0.0}
        counts = {"severity": 0, "persistence": 0}
        h = len(self.cfg["horizons_months"])
        rec_sum, rec_n = np.zeros(h), np.zeros(h)
        for _, t in self.loader("train_mt", 512, shuffle=False, num_workers=num_workers):
            m = t["detection_mask"]
            n_fire += float(t["detection"][m].sum())
            n_steps += int(m.sum())
            sev = t["severity"][t["severity_mask"]]
            pm, cens = t["persistence_mask"], t["persistence_censored"]
            per = torch.where(cens, torch.clamp(t["persistence"], min=0.0), t["persistence"])[pm]
            for name, v in (("severity", sev), ("persistence", per)):
                sums[name] += float((v.double() ** 2).sum())
                counts[name] += int(v.numel())
            rm = t["recovery_mask"]
            rec_sum += ((t["recovery"].double() ** 2) * rm).sum(0).numpy()
            rec_n += rm.sum(0).numpy()
        regression = {k: sums[k] / counts[k] for k in sums if counts[k]}
        if rec_n.sum():
            regression["recovery"] = float(np.mean([s / n for s, n in zip(rec_sum, rec_n) if n]))
        return {"n_fire_steps": n_fire, "n_steps": n_steps, "regression": regression}

    def lambda_0(self, alpha, gamma):
        """Weight of the regression term at which detection and regression losses are equal for a constant predictor
        on the training samples: detection predicts the share of fire steps at every step (focal loss of Lin et al.
        2017, torchvision); regression predicts the training mean (equal weights over the heads)."""
        c = self.constant_predictor
        share = c["n_fire_steps"] / c["n_steps"]
        logit = torch.full((2,), float(np.log(share / (1 - share))), dtype=torch.float64)
        per_label = sigmoid_focal_loss(logit, torch.tensor([1.0, 0.0], dtype=torch.float64), alpha=alpha,
                                       gamma=gamma, reduction="none")
        detection = float(share * per_label[0] + (1 - share) * per_label[1])
        regression = float(np.mean(list(c["regression"].values())))
        return detection / regression

    def loader(self, name, batch_size, shuffle, seed=0, num_workers=0):
        """Data loader of the samples `name`. The workers are created anew for every epoch, so that the random ends
        drawn for that epoch (PixelSeries.set_epoch) reach them."""
        ds = self.datasets[name]
        ds.seed = seed
        generator = torch.Generator()
        generator.manual_seed(seed)
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=self.collate,
                                           generator=generator, num_workers=num_workers, persistent_workers=False,
                                           pin_memory=torch.cuda.is_available())

    def eval_loader(self, name, batch_size, num_workers=0, cache=False, min_free_gb=8):
        """Loader of the validation or test samples `name` in their fixed order. With cache, the batches are collated
        once and reused by every later call with the same name and batch size until the land-cover setting changes
        (CachedBatches)."""
        loader = self.loader(name, batch_size, shuffle=False, num_workers=num_workers)
        if not cache:
            return loader
        key = (name, batch_size)
        if key not in self._eval_cache:
            self._eval_cache[key] = CachedBatches(loader, min_free_gb)
        return self._eval_cache[key]


class CachedBatches:
    """Batches of a loader that is not shuffled, collated at the first complete pass and kept in memory, then served
    in the same order at every later pass, so that the outputs of a pass are identical to those of the loader.
    Caching is abandoned, and the loader serves every pass, when the available memory falls below min_free_gb."""

    def __init__(self, loader, min_free_gb):
        self.loader, self.min_free = loader, float(min_free_gb) * 1e9
        self.batches, self.complete, self.abandoned = [], False, False

    def __iter__(self):
        if self.complete:
            yield from self.batches
            return
        if self.abandoned:
            yield from self.loader
            return
        kept = []
        for item in self.loader:
            if not self.abandoned:
                if psutil.virtual_memory().available < self.min_free:
                    self.abandoned, kept = True, []
                else:
                    kept.append(item)
            yield item
        if not self.abandoned:
            self.batches, self.complete = kept, True

    def __len__(self):
        return len(self.loader)


def to_device(batch, targets, device):
    return ({k: v.to(device, non_blocking=True) for k, v in batch.items()},
            {k: v.to(device, non_blocking=True) for k, v in targets.items()})


# ------------------------------------------------------------------ training
# Forward pass under bfloat16 autocast on GPUs that support it (A100); set from config.TRAINING["autocast"].
AUTOCAST = True


def bf16_native(device):
    """True on a GPU with native bfloat16 arithmetic (compute capability 8.0 or higher, e.g. A100; not T4)."""
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


def forward(model, batch):
    """Outputs of the model for a batch. With AUTOCAST on a GPU with native bfloat16 the forward pass runs under
    torch.autocast(bfloat16) and every output is returned in float32, so that losses and scores are computed in
    float32. A model whose forward pass fails under autocast is run in float32 from then on."""
    x = batch["x"]
    if AUTOCAST and bf16_native(x.device) and not getattr(model, "float32_only", False):
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, batch["observed"], batch["length"])
            return {k: v.float() for k, v in out.items()}
        except RuntimeError as err:
            if "bfloat16" not in str(err).lower():
                raise
            model.float32_only = True
    return model(x, batch["observed"], batch["length"])


def make_optimizer(model, lr, weight_decay, epochs):
    """AdamW (Loshchilov and Hutter 2019) with a cosine learning-rate schedule over the epochs, stepped per epoch."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


def run_epoch(model, criterion, loader, device, optimizer=None, grad_clip=None):
    """One pass over the loader; trains when an optimizer is given. Returns the mean of every loss term, weighted
    by the number of samples of each batch."""
    model.train(optimizer is not None)
    sums, n = {}, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch, targets in loader:
            batch, targets = to_device(batch, targets, device)
            out = forward(model, batch)
            loss = criterion(out, targets)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss["total"].backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            b = batch["x"].shape[0]
            for k, v in loss.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach()) * b
            n += b
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def predict(model, det_loader, reg_loader, device, keep_steps=False):
    """Outputs of the model on the samples of a role (loaders not shuffled), with the targets and the baselines.

    Detection (det_loader, whole series): probabilities, labels and the two baseline drops at the steps of
    detection_mask; with keep_steps, also the position of the pixel in the frame of the role and the step.
    Regression (reg_loader, one sample per event): severity at the steps of severity_mask (standardized, with its
    baseline and the pixel), and per sample the pixel, the end day (prediction point of the event), whether it is the
    sample of the last fire, and recovery (n, horizons) and persistence with masks and baselines (masked outside the
    last-fire samples). Either loader may be None."""
    model.eval()
    out = {}

    def add(key, value):
        out.setdefault(key, []).append(value)

    if det_loader is not None:
        for batch, targets in det_loader:
            batch, targets = to_device(batch, targets, device)
            o = forward(model, batch)
            dm = targets["detection_mask"]
            add("det_prob", torch.sigmoid(o["detection_logit"][dm]))
            add("det_label", targets["detection"][dm])
            for k, name in ((0, "det_drop_d"), (1, "det_drop_nbr")):
                add(name, baselines.detection_drop(targets["aux"][..., k], batch["observed"])[dm])
            if keep_steps:
                rows, steps = torch.nonzero(dm, as_tuple=True)
                add("det_pixel", targets["pixel"][rows])
                add("det_step", steps)
    if reg_loader is not None:
        for batch, targets in reg_loader:
            batch, targets = to_device(batch, targets, device)
            o = forward(model, batch)
            sm = targets["severity_mask"]
            add("sev_pred", o["severity"][sm])
            add("sev_true", targets["severity"][sm])
            add("sev_base", targets["severity_baseline"][sm])
            rows, steps = torch.nonzero(sm, as_tuple=True)
            add("sev_pixel", targets["pixel"][rows])
            add("sev_step", steps)
            add("reg_pixel", targets["pixel"])
            add("reg_end_day", targets["end_day"])
            add("reg_last_fire", targets["last_fire"])
            for h in ("recovery", "persistence"):
                add(f"{h}_pred", o[h])
                add(f"{h}_true", targets[h])
                add(f"{h}_mask", targets[f"{h}_mask"])
                add(f"{h}_base", targets[f"{h}_baseline"])
            add("persistence_censored", targets["persistence_censored"])
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def save_predictions(path, pred, frame, target_stats):
    """Writes the output of predict to a compressed npz: detection probabilities as float16, the other values as
    returned, the pixel_id of every position of the frame, and the standardization of the targets."""
    out = {k: (v.astype(np.float16) if k == "det_prob" else v) for k, v in pred.items()}
    out["pixel_id"] = frame.pixel_id.to_numpy()
    for k, (m, sd) in target_stats.items():
        out[f"stats_{k}"] = np.array([m, sd])
    np.savez_compressed(path, **out)


def _skill_mse(pred, true, base):
    ok = np.isfinite(base) & np.isfinite(true)
    if ok.sum() < 2:
        return float("nan")
    mse_base = float(np.mean((base[ok] - true[ok]) ** 2))
    return 1.0 - float(np.mean((pred[ok] - true[ok]) ** 2)) / mse_base if mse_base > 0 else float("nan")


def _regression(pred, true, scale):
    if len(true) < 2:
        return float("nan"), float("nan")
    return float(r2_score(true, pred)), float(mean_absolute_error(true, pred) * scale)


def scores(pred, target_stats, with_heads, horizons_months=(12, 24)):
    """Validation or test scores from the output of predict (see the module docstring)."""
    res = {}
    if "det_label" in pred:
        lab, prob = pred["det_label"] > 0.5, pred["det_prob"]
        two = 0 < lab.sum() < len(lab)
        res.update({"pr_auc": float(average_precision_score(lab, prob)) if two else float("nan"),
                    "roc_auc": float(roc_auc_score(lab, prob)) if two else float("nan"),
                    "n_detection_steps": int(len(lab)), "n_fire_steps": int(lab.sum())})
        for name in ("drop_d", "drop_nbr"):
            res[f"pr_auc_{name}"] = (float(average_precision_score(lab, pred[f"det_{name}"])) if two
                                     else float("nan"))
        best = baselines.best_f1_threshold(prob, lab)
        res.update({"f1": best["f1"], "threshold": best["threshold"], "precision": best["precision"],
                    "recall": best["recall"]})
    if not with_heads or "sev_true" not in pred:
        return res
    st, sp, sb = pred["sev_true"], pred["sev_pred"], pred["sev_base"]
    res["r2_severity"], res["mae_severity"] = _regression(sp, st, target_stats["severity"][1])
    res["skill_severity"] = _skill_mse(sp, st, sb)
    rec_skill, rec_r2 = [], []
    for k, h in enumerate(horizons_months):
        m = pred["recovery_mask"][:, k]
        t, p, b = pred["recovery_true"][m, k], pred["recovery_pred"][m, k], pred["recovery_base"][m, k]
        res[f"r2_recovery_{h}m"], res[f"mae_recovery_{h}m"] = _regression(p, t, target_stats[f"recovery_{h}m"][1])
        res[f"skill_recovery_{h}m"] = _skill_mse(p, t, b)
        res[f"n_recovery_{h}m"] = int(m.sum())
        rec_skill.append(res[f"skill_recovery_{h}m"])
        rec_r2.append(res[f"r2_recovery_{h}m"])
    res["skill_recovery"] = float(np.nanmean(rec_skill)) if np.isfinite(rec_skill).any() else float("nan")
    res["r2_recovery"] = float(np.nanmean(rec_r2)) if np.isfinite(rec_r2).any() else float("nan")
    m, cens = pred["persistence_mask"], pred["persistence_censored"]
    returned = m & ~cens
    res["r2_persistence"], res["mae_persistence"] = _regression(pred["persistence_pred"][returned],
                                                                pred["persistence_true"][returned],
                                                                target_stats["persistence_log_days"][1])
    res["n_persistence"], res["n_persistence_returned"] = int(m.sum()), int(returned.sum())
    if returned.sum() >= 2:
        t, e = pred["persistence_true"][m], ~cens[m]
        res["c_persistence"] = float(concordance_index(t, pred["persistence_pred"][m], e))
        res["c_persistence_baseline"] = float(concordance_index(t, pred["persistence_base"][m], e))
        cb = res["c_persistence_baseline"]
        res["skill_persistence"] = (res["c_persistence"] - cb) / (1 - cb) if cb < 1 else float("nan")
    else:
        res["c_persistence"] = res["c_persistence_baseline"] = res["skill_persistence"] = float("nan")
    res["skill_mean"] = float(np.mean([res[f"skill_{h}"] for h in HEADS]))
    res["selection_score"] = selection_score(res)
    res["r2_mean"] = float(np.mean([res[f"r2_{h}"] for h in HEADS]))
    return res


class Diverged(RuntimeError):
    """Training diverged: a non-finite training loss or non-finite validation outputs. Carries the epoch, the
    history of the evaluated epochs before it and the weights after the last epoch with a finite loss (the initial
    weights if the first epoch diverged)."""

    def __init__(self, epoch, history, state):
        super().__init__(f"training diverged at epoch {epoch}")
        self.epoch, self.history, self.state = epoch, history, state


OUTPUTS_CHECKED = ("det_prob", "sev_pred", "recovery_pred", "persistence_pred")


def finite_outputs(pred):
    """True if every model output of a prediction (OUTPUTS_CHECKED present in pred) is finite."""
    return all(np.isfinite(pred[k]).all() for k in OUTPUTS_CHECKED if k in pred)


def stop_now(n_evaluations, chosen, patience):
    """Early stopping (Prechelt 1998; Pelletier et al. 2019): True once `patience` validations have followed the
    epoch chosen by the selection rule without changing the choice. patience None: never."""
    return patience is not None and n_evaluations - 1 - chosen >= patience


def cpu_state(model):
    """Copy of the weights of a model on the CPU."""
    return copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})


def fit(model, criterion, train_loader, val_det_loader, val_reg_loader, device, lr, weight_decay, epochs,
        eval_epochs, select, target_stats, with_heads, grad_clip, horizons_months=(12, 24), log=None, progress=True,
        patience=None):
    """Trains for at most `epochs` epochs and scores the validation pixels after each epoch in eval_epochs. The random
    ends of the detection samples are drawn anew for every epoch. Training stops early once `patience` validations
    have followed the epoch chosen by select(history) (an index into the history; stop_now). The learning-rate
    schedule spans `epochs` whether or not training stops early, so a stopped run equals the first epochs of the full
    run. The model is returned with the weights of the chosen epoch. With progress, prints the training loss and the
    duration of every epoch and of every validation. Returns (history, chosen index).

    A non-finite training loss, or non-finite outputs on the validation pixels, stops training and raises Diverged
    (no further epoch can recover from non-finite weights)."""
    optimizer, scheduler = make_optimizer(model, lr, weight_decay, epochs)
    history, states = [], []
    last_finite = cpu_state(model)
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loader.dataset.set_epoch(epoch)
        train_loss = run_epoch(model, criterion, train_loader, device, optimizer, grad_clip)
        scheduler.step()
        if progress:
            print(f"  epoch {epoch}/{epochs}: training loss {train_loss['total']:.4f} | "
                  f"{(time.time() - start) / 60:.1f} min", flush=True)
        if not np.isfinite(train_loss["total"]):
            if progress:
                print(f"  training diverged at epoch {epoch} (non-finite training loss)", flush=True)
            raise Diverged(epoch, history, last_finite)
        if epoch in eval_epochs:
            start = time.time()
            pred = predict(model, val_det_loader, val_reg_loader if with_heads else None, device)
            if not finite_outputs(pred):
                if progress:
                    print(f"  training diverged at epoch {epoch} (non-finite validation outputs)", flush=True)
                raise Diverged(epoch, history, last_finite)
            rec = scores(pred, target_stats, with_heads, horizons_months)
            if progress:
                print(f"  validation after epoch {epoch}: PR-AUC {rec['pr_auc']:.4f} | "
                      f"{(time.time() - start) / 60:.1f} min", flush=True)
            rec.update(epoch=epoch, **{f"train_loss_{k}": v for k, v in train_loss.items()})
            history.append(rec)
            states.append(cpu_state(model))
            if log is not None:
                log(rec)
            if stop_now(len(history), select(history), patience):
                if progress:
                    print(f"  early stop after epoch {epoch}: chosen epoch {history[select(history)]['epoch']}",
                          flush=True)
                break
        last_finite = cpu_state(model)
    chosen = select(history)
    model.load_state_dict(states[chosen])
    return history, chosen


@torch.no_grad()
def position_check(model, cell, device, role="val", near_days=30, batch_size=256, seed=0):
    """Detection by the position of the fire in the sample: detection samples of `role` with random ends (no
    full-series draws); the fire steps within near_days of the end of their sample and the other fire steps are each
    scored against every non-fire step. ROC AUC does not depend on the share of fire steps, so it compares the two
    groups directly; PR-AUC does, so it is reported with the share of fire steps (its value for a random score) and
    the ratio of the two (lift). Similar ROC AUC and lift show that detection does not rest on the fire lying at the
    end of the input."""
    import dataset as ds
    base = cell.datasets[f"{role}_det"]
    frame = cell.frames[role]
    windows = ds.PixelSeries(frame, cell.fires_table, base.arrays, base.label_end, cell.cfg["horizons_months"],
                             cell.cfg["records_end_day"], detection="random", full_share=0.0, seed=seed)
    loader = torch.utils.data.DataLoader(windows, batch_size=batch_size, shuffle=False, collate_fn=cell.collate)
    model.eval()
    prob, label, near = [], [], []
    for batch, targets in loader:
        batch, targets = to_device(batch, targets, device)
        o = forward(model, batch)
        dm = targets["detection_mask"]
        last_step = (batch["length"] - 1).unsqueeze(1).expand_as(dm)
        steps = torch.arange(dm.shape[1], device=dm.device).expand_as(dm)
        prob.append(torch.sigmoid(o["detection_logit"][dm]))
        label.append(targets["detection"][dm])
        near.append(((last_step - steps) * cell.cfg["step_days"] <= near_days)[dm])
    prob, label, near = (torch.cat(v).cpu().numpy() for v in (prob, label, near))
    pos, neg = label > 0.5, label <= 0.5
    out = {}
    for name, sel in (("fires near the end", pos & near), ("other fires", pos & ~near)):
        use = sel | neg
        if not sel.any():
            out[name] = {"fire steps": 0, "roc_auc": np.nan, "pr_auc": np.nan, "fire share": np.nan, "lift": np.nan}
            continue
        y, p = label[use] > 0.5, prob[use]
        pr, share = float(average_precision_score(y, p)), float(y.mean())
        out[name] = {"fire steps": int(sel.sum()), "roc_auc": float(roc_auc_score(y, p)), "pr_auc": pr,
                     "fire share": share, "lift": pr / share}
    return out


def loss_and_gradients(model, criterion, batch, targets, shared):
    """Every loss term on one batch and the norm of its gradient on the shared parameters (the encoder): the scales
    of the terms, including the censored persistence loss, before the weight of the regression term."""
    out = model(batch["x"], batch["observed"], batch["length"])
    loss = criterion(out, targets)
    params = [p for p in shared.parameters() if p.requires_grad]
    rows = {}
    for name in ("detection",) + HEADS:
        g = torch.autograd.grad(loss[name], params, retain_graph=True, allow_unused=True)
        norm = torch.sqrt(sum((x.detach() ** 2).sum() for x in g if x is not None)) if any(x is not None for x in g) \
            else torch.tensor(0.0)
        rows[name] = {"loss": float(loss[name].detach()), "gradient norm (encoder)": float(norm)}
    return rows


def eval_epochs(epochs, every):
    """Epochs after which the validation pixels are scored: every `every` epochs and the last."""
    return sorted(set(range(every, epochs + 1, every)) | {epochs})
