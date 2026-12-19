"""Checks of the encoders, heads and losses on synthetic input. Run: python -m pytest tests/ -q (from the root)."""
import hashlib
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
import losses  # noqa: E402
import models  # noqa: E402
from models import authors_ltae  # noqa: E402

LTAE_SHA256 = "f16b5fcd7651ebd63cbc94917b9bd1adede22c0d9b284a13deecbb60c7c4dd8c"
N_FEATURES, N_STEPS = 16, 120


def synthetic_batch(batch=6, n_steps=N_STEPS, seed=0):
    g = torch.Generator().manual_seed(seed)
    length = torch.randint(n_steps // 3, n_steps + 1, (batch,), generator=g)
    length[0] = n_steps
    inside = torch.arange(n_steps)[None, :] < length[:, None]
    observed = (torch.rand(batch, n_steps, generator=g) < 0.75) & inside
    observed[torch.arange(batch), length - 1] = True
    x = torch.randn(batch, n_steps, N_FEATURES, generator=g) * observed.unsqueeze(-1)
    return x, observed, length


def small_hp(name):
    hp = dict(C.MODEL_DEFAULTS[name])
    hp.update({"ltae": {"d_embed": 64, "n_head": 8, "d_out": 64},
               "bigru": {"hidden_dim": 32}, "tempcnn": {"hidden_dim": 32}}[name])
    return hp


def build(name, n_steps=N_STEPS):
    torch.manual_seed(0)
    return models.build_model(name, N_FEATURES, n_steps, C.STEP_DAYS, small_hp(name)).eval()


# ------------------------------------------------------------------ L-TAE source and masking
def test_ltae_file_is_the_authors_file():
    digest = hashlib.sha256((ROOT / "third_party" / "ltae" / "ltae.py").read_bytes()).hexdigest()
    assert digest == LTAE_SHA256


def _ltae_pair(n_steps=40):
    kw = dict(in_channels=64, n_head=8, d_k=8, n_neurons=[64, 64], dropout=0.2, d_model=None, T=1000,
              len_max_seq=n_steps, positions=list(range(0, 5 * n_steps, 5)))
    torch.manual_seed(0)
    reference = authors_ltae.LTAE(**kw).eval()
    masked = models.MaskedLTAE(64, 8, 8, [64, 64], 0.2, 1000, kw["positions"]).eval()
    masked.ltae.load_state_dict(reference.state_dict())
    return reference, masked


def test_masked_ltae_equals_authors_module_when_all_steps_valid():
    reference, masked = _ltae_pair()
    x = torch.randn(5, 40, 64)
    assert torch.allclose(reference(x), masked(x, torch.ones(5, 40, dtype=torch.bool)), atol=1e-6)
    assert sum(p.numel() for p in reference.parameters()) == sum(p.numel() for p in masked.parameters())


def test_masked_ltae_ignores_masked_steps():
    _, masked = _ltae_pair()
    x = torch.randn(5, 40, 64)
    valid = torch.rand(5, 40) < 0.6
    valid[:, 0] = True
    x_changed = torch.where(valid.unsqueeze(-1), x, torch.full_like(x, 50.0))
    assert torch.allclose(masked(x, valid), masked(x_changed, valid), atol=1e-5)


def test_split_forward_equals_authors_module():
    """attend + finish reproduce the authors' forward, in evaluation and in training mode (BatchNorm1d statistics
    over all rows), with attention computed on any split of the rows."""
    reference, masked = _ltae_pair()
    for m in (reference, masked.ltae):
        m.dropout.p = 0.0
        m.attention_heads.attention.dropout.p = 0.0
    x = torch.randn(9, 40, 64)
    ones = torch.ones(9, 40, dtype=torch.bool)
    for mode in ("eval", "train"):
        reference.train(mode == "train")
        masked.train(mode == "train")
        whole = reference(x)
        split = masked.finish(torch.cat([masked.attend(x[:4], ones[:4]), masked.attend(x[4:], ones[4:])]))
        assert torch.allclose(whole, split, atol=1e-5), mode


@pytest.mark.parametrize("mode", ["eval", "train"])
@pytest.mark.parametrize("d_embed,n_head,d_k,window_days", [(64, 8, 8, 60), (128, 16, 8, 60), (64, 4, 16, 30)])
def test_window_encoder_equals_authors_module(mode, d_embed, n_head, d_k, window_days):
    """The window outputs of the clear steps and their gradients equal those of the authors' module applied to the
    explicit windows (masked steps, windows at both edges of the series)."""
    torch.manual_seed(0)
    enc = models.LTAEEncoder(N_FEATURES, 40, C.STEP_DAYS, window_days, d_embed, n_head, d_k, d_embed, 0.0,
                             10000, 1000)
    enc.window.ltae.attention_heads.attention.dropout.p = 0.0
    enc.train(mode == "train")
    with torch.no_grad():                                  # non-zero bias of fc1_k, so that c_h is exercised
        enc.window.ltae.attention_heads.fc1_k.bias.normal_()
    e = torch.randn(5, 40, d_embed, requires_grad=True)
    observed = torch.rand(5, 40) < 0.6
    observed[:, 0] = observed[:, -1] = True                # clear steps at both edges
    observed[0, :] = True
    params = [e] + [p for p in enc.window.parameters() if p.requires_grad]
    fast = enc.window.finish(enc._window_heads(e, observed)[observed])
    g_fast = torch.autograd.grad(fast.square().sum(), params, allow_unused=True)
    ref = enc.window_reference(e, observed)
    g_ref = torch.autograd.grad(ref.square().sum(), params, allow_unused=True)
    assert torch.allclose(fast, ref, atol=1e-5), (fast - ref).abs().max()
    for a, b in zip(g_fast, g_ref):
        if a is None or b is None:
            assert a is None and b is None
            continue
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


def test_positional_period_covers_the_series():
    hp = C.MODEL_DEFAULTS["ltae"]
    d_head = hp["d_embed"] // hp["n_head"]
    assert models.longest_wavelength(hp["period_series"], d_head) >= C.N_GRID_STEPS * C.STEP_DAYS
    assert models.longest_wavelength(hp["period_window"], d_head) >= 2 * hp["window_days"]
    with pytest.raises(ValueError):
        models.build_model("ltae", N_FEATURES, C.N_GRID_STEPS, C.STEP_DAYS, {**hp, "period_series": 1000})


def test_longest_wavelength_matches_the_authors_table():
    d, period = 8, 1000
    table = authors_ltae.get_sinusoid_encoding_table(list(range(2)), d, T=period).cpu()
    slowest = table[1, d - 2]                                  # sin(1 / period ** ((d - 2) / d)) at position 1
    assert math.isclose(float(slowest), math.sin(2 * math.pi / models.longest_wavelength(period, d)), rel_tol=1e-5)


# ------------------------------------------------------------------ the three models
@pytest.mark.parametrize("name", C.MODELS_COMPARED)
def test_output_shapes_and_gradients(name):
    model = build(name).train()
    x, observed, length = synthetic_batch()
    out = model(x, observed, length)
    b, t = observed.shape
    assert out["detection_logit"].shape == (b, t) and out["severity"].shape == (b, t)
    assert out["recovery"].shape == (b, 2) and out["persistence"].shape == (b,)
    assert all(torch.isfinite(v).all() for v in out.values())
    sum(v.sum() for v in out.values()).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("name", C.MODELS_COMPARED)
def test_padding_after_the_input_does_not_change_outputs(name):
    """Outputs at the steps of the input and per-pixel outputs are the same when more padding follows the input."""
    model = build(name, n_steps=N_STEPS + 40)
    x, observed, length = synthetic_batch()
    pad = 40
    x_long = torch.nn.functional.pad(x, (0, 0, 0, pad))
    obs_long = torch.nn.functional.pad(observed, (0, pad), value=False)
    with torch.no_grad():
        short, long = model(x, observed, length), model(x_long, obs_long, length)
    for key in ("detection_logit", "severity"):
        assert torch.allclose(short[key][observed], long[key][:, :N_STEPS][observed], atol=1e-5), key
    for key in ("recovery", "persistence"):
        assert torch.allclose(short[key], long[key], atol=1e-5), key


@pytest.mark.parametrize("name", ["ltae", "bigru", "tempcnn"])
def test_padding_after_the_input_does_not_change_outputs_in_training(name):
    """The three encoders are also invariant in training mode, with dropout off: L-TAE (masked attention, per-step
    normalization), BiGRU (packing), TempCNN (batch statistics over the steps inside the inputs)."""
    hp = {**small_hp(name), "dropout": 0.0}
    torch.manual_seed(0)
    model = models.build_model(name, N_FEATURES, N_STEPS + 40, C.STEP_DAYS, hp).train()
    for module in model.modules():
        if isinstance(module, models.MaskedScaledDotProductAttention):
            module.dropout.p = 0.0
    x, observed, length = synthetic_batch(batch=16)
    x_long = torch.nn.functional.pad(x, (0, 0, 0, 40))
    obs_long = torch.nn.functional.pad(observed, (0, 40), value=False)
    with torch.no_grad():
        short, long = model(x, observed, length), model(x_long, obs_long, length)
    assert torch.allclose(short["detection_logit"][observed], long["detection_logit"][:, :N_STEPS][observed],
                          atol=1e-5)
    assert torch.allclose(short["recovery"], long["recovery"], atol=1e-5)


def test_trim_to_batch_keeps_every_step_of_the_inputs():
    x, observed, length = synthetic_batch()
    x_long = torch.nn.functional.pad(x, (0, 0, 0, 30))
    obs_long = torch.nn.functional.pad(observed, (0, 30), value=False)
    x_trim, obs_trim = models.trim_to_batch(length, x_long, obs_long)
    assert x_trim.shape[1] == int(length.max()) and torch.equal(obs_trim, observed[:, :int(length.max())])


def test_ltae_does_not_read_empty_steps():
    """The L-TAE ignores steps without a clear acquisition entirely (BiGRU and TempCNN read them as zero features
    with the observation channel at 0)."""
    model = build("ltae")
    x, observed, length = synthetic_batch()
    x_changed = torch.where(observed.unsqueeze(-1), x, torch.full_like(x, 9.0))
    with torch.no_grad():
        a, b = model(x, observed, length), model(x_changed, observed, length)
    assert torch.allclose(a["detection_logit"][observed], b["detection_logit"][observed], atol=1e-5)
    assert torch.allclose(a["recovery"], b["recovery"], atol=1e-5)


# ------------------------------------------------------------------ losses
def _targets(observed):
    b, t = observed.shape
    detection = torch.zeros(b, t)
    last = models.last_true_index(observed)
    detection[torch.arange(b), last] = 1.0
    severity = torch.full((b, t), float("nan"))
    severity[torch.arange(b), last] = torch.randn(b)
    return {"detection": detection, "detection_mask": observed,
            "severity": severity, "severity_mask": ~torch.isnan(severity),
            "recovery": torch.randn(b, 2),
            "recovery_mask": torch.tensor([[True, True], [True, False], [False, False], [True, True], [True, False],
                                           [False, False]]),
            "persistence": torch.randn(b), "persistence_mask": torch.ones(b, dtype=torch.bool),
            "persistence_censored": torch.tensor([False, True, False, True, False, False])}


def test_loss_is_finite_with_nan_in_masked_targets_and_trains():
    model = build("bigru").train()
    x, observed, length = synthetic_batch()
    criterion = losses.MultiTaskLoss(**C.LOSS_DEFAULTS)
    value = criterion(model(x, observed, length), _targets(observed))
    assert all(torch.isfinite(v) for v in value.values())
    value["total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_focal_loss_matches_lin_et_al():
    logits, target = torch.randn(200), (torch.rand(200) < 0.2).float()
    alpha, gamma = 0.75, 2.0
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    expected = (-alpha_t * (1 - p_t) ** gamma * torch.log(p_t)).mean()
    out = {"detection_logit": logits, "severity": torch.zeros(1), "recovery": torch.zeros(1, 2),
           "persistence": torch.zeros(1)}
    tgt = {"detection": target, "detection_mask": torch.ones(200, dtype=torch.bool),
           **{k: torch.zeros(1) for k in ("severity", "persistence")}, "recovery": torch.zeros(1, 2),
           **{f"{k}_mask": torch.zeros(1, dtype=torch.bool) for k in ("severity", "persistence")},
           "recovery_mask": torch.zeros(1, 2, dtype=torch.bool),
           "persistence_censored": torch.zeros(1, dtype=torch.bool)}
    got = losses.MultiTaskLoss(alpha, gamma, 0.0)(out, tgt)["detection"]
    assert torch.isclose(got, expected, rtol=1e-5)


def test_censored_term_penalises_only_short_predictions():
    target = torch.tensor([2.0, 2.0, 2.0])
    mask = torch.ones(3, dtype=torch.bool)
    censored = torch.ones(3, dtype=torch.bool)
    pred = torch.tensor([3.0, 2.0, 1.0])                         # longer, equal, shorter than the time observed
    assert torch.isclose(losses.censored_squared_error(pred, target, mask, censored), torch.tensor(1.0 / 3))
    assert torch.isclose(losses.censored_squared_error(pred, target, mask, ~censored), torch.tensor(2.0 / 3))


def test_head_with_zero_weight_is_not_trained():
    model = build("tempcnn").train()
    x, observed, length = synthetic_batch()
    criterion = losses.MultiTaskLoss(**C.LOSS_DEFAULTS,
                                     regression_weights={"severity": 1.0, "recovery": 1.0, "persistence": 0.0})
    criterion(model(x, observed, length), _targets(observed))["total"].backward()
    assert all(p.grad is None or torch.all(p.grad == 0) for p in model.persistence.parameters())


def test_recovery_loss_is_the_mean_of_the_horizons_with_targets():
    pred = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    target = torch.zeros(2, 2)
    both = torch.tensor([[True, True], [True, True]])
    first = torch.tensor([[True, False], [True, False]])
    assert torch.isclose(losses.horizon_squared_error(pred, target, both), torch.tensor((5.0 + 0.0) / 2))
    assert torch.isclose(losses.horizon_squared_error(pred, target, first), torch.tensor(5.0))


def test_recovery_head_has_one_output_per_horizon():
    model = build("tempcnn")
    x, observed, length = synthetic_batch()
    assert model(x, observed, length)["recovery"].shape == (x.shape[0], 2)


def test_masked_batch_norm_equals_batch_norm_without_padding_and_ignores_padding():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 20)
    ref, masked = torch.nn.BatchNorm1d(3), models.MaskedBatchNorm1d(3)
    masked.load_state_dict(ref.state_dict())
    for m in (ref, masked):
        m.train()
    full = torch.ones(4, 1, 20)
    assert torch.allclose(ref(x), masked(x, full), atol=1e-5)
    assert torch.allclose(ref.running_mean, masked.running_mean) and torch.allclose(ref.running_var, masked.running_var)
    length = torch.tensor([20, 12, 7, 15])
    inside = (torch.arange(20)[None, :] < length[:, None]).unsqueeze(1).float()
    padded = x * inside + 100.0 * (1 - inside)                     # large values on the padding
    fresh = models.MaskedBatchNorm1d(3).train()
    out_a = fresh(x * inside, inside)
    out_b = models.MaskedBatchNorm1d(3).train()(padded, inside)
    assert torch.allclose(out_a * inside, out_b * inside, atol=1e-5)
    for m in (ref, masked):
        m.eval()
    assert torch.allclose(ref(x), masked(x, full), atol=1e-6)
