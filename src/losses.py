"""Multi-task loss: focal loss for detection, squared error for the regression heads, each on its own mask.

Targets (built in notebook 05; regression targets standardized with the training pixels of each fold):
    detection            (B, T) float  1 on the t_post step of each fire, 0 on other clear steps
    detection_mask       (B, T) bool   clear steps of detection samples outside [t_k - tol, t_k + tol] of every
                                       recorded fire date (empty for regression samples)
    severity             (B, T) float  severity of each fire, on its t_post step
    severity_mask        (B, T) bool   t_post steps
    recovery             (B, H) float  recovery at each horizon (12 and 24 months)
    recovery_mask        (B, H) bool   regression samples with a defined recovery at the horizon
    persistence          (B,)   float  log(days) to the return; for pixels not returned, log(days) observed
    persistence_mask     (B,)   bool   regression samples with a defined persistence
    persistence_censored (B,)   bool   not returned by the end of the follow-up
Every loss is the mean over the valid entries of its own mask; the recovery loss is the mean of the losses of the
horizons that have valid entries.
Masked entries of a target may hold any value, including NaN.
"""
import torch
import torch.nn as nn
from torchvision.ops import sigmoid_focal_loss

REGRESSION_HEADS = ("severity", "recovery", "persistence")


def masked_mean(values, mask):
    """Mean of values over the True entries of mask; zero if there are none."""
    m = mask.to(values.dtype)
    return (torch.where(mask, values, torch.zeros_like(values)) * m).sum() / m.sum().clamp(min=1.0)


def squared_error(pred, target, mask):
    return masked_mean((pred - torch.where(mask, target, pred)) ** 2, mask)


def horizon_squared_error(pred, target, mask):
    """Mean over the horizons (last dimension) of the squared error of each, over the horizons with a valid entry."""
    per = torch.stack([squared_error(pred[:, k], target[:, k], mask[:, k]) for k in range(pred.shape[-1])])
    has = mask.any(dim=0).to(per.dtype)
    return (per * has).sum() / has.sum().clamp(min=1.0)


def censored_squared_error(pred, target, mask, censored):
    """Squared error for pixels that returned; for censored pixels only the part of the prediction below the time
    observed is penalised, since the true time is known to be longer (regression with censored targets,
    Shivaswamy, Chu and Jansche 2007)."""
    target = torch.where(mask, target, pred)
    error = pred - target
    loss = torch.where(censored, torch.clamp(-error, min=0.0) ** 2, error ** 2)
    return masked_mean(loss, mask)


class MultiTaskLoss(nn.Module):
    """total = detection + lambda_reg * weighted mean of the regression losses.

    detection: focal loss of Lin et al. (2017), torchvision.ops.sigmoid_focal_loss, averaged over detection_mask.
    regression_weights: weight of each regression head; a head with weight 0 is not trained."""

    def __init__(self, alpha, gamma, lambda_reg, regression_weights=None):
        super().__init__()
        self.alpha, self.gamma, self.lambda_reg = alpha, gamma, lambda_reg
        self.weights = dict(regression_weights or {name: 1.0 for name in REGRESSION_HEADS})
        if set(self.weights) - set(REGRESSION_HEADS):
            raise ValueError(f"regression heads are {REGRESSION_HEADS}")

    def forward(self, outputs, targets):
        det_mask = targets["detection_mask"]
        det_target = torch.where(det_mask, targets["detection"], torch.zeros_like(targets["detection"]))
        focal = sigmoid_focal_loss(outputs["detection_logit"], det_target, alpha=self.alpha, gamma=self.gamma,
                                   reduction="none")
        losses = {"detection": masked_mean(focal, det_mask),
                  "severity": squared_error(outputs["severity"], targets["severity"], targets["severity_mask"]),
                  "recovery": horizon_squared_error(outputs["recovery"], targets["recovery"], targets["recovery_mask"]),
                  "persistence": censored_squared_error(outputs["persistence"], targets["persistence"],
                                                        targets["persistence_mask"],
                                                        targets["persistence_censored"])}
        active = {name: w for name, w in self.weights.items() if w > 0}
        regression = (sum(w * losses[name] for name, w in active.items()) / sum(active.values())
                      if active else losses["detection"].new_zeros(()))
        losses["regression"] = regression
        losses["total"] = losses["detection"] + self.lambda_reg * regression
        return losses
