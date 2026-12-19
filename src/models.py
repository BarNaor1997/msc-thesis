"""Temporal encoders and multi-task heads for fire detection, severity, recovery and persistence.

Three encoders read the same input and provide the same two representations to the same heads:

    h_t  one vector per step of the 5-day grid, with local temporal context (detection and severity heads)
    z    one vector for the whole input (sequence summary)

The per-pixel heads (recovery at each horizon, persistence) read [z, h_last]: h_last is h_t at the last clear step of
the input, which in a regression sample is the prediction point of the last fire (src/dataset.py). The length of the
follow-up after the prediction point is not an input.

Encoders:
    L-TAE   the authors' module (third_party/ltae/ltae.py, unchanged; Sainte Fare Garnot and Landrieu 2020) with a
            padding mask on the attention scores, applied as in the authors' later implementation (Sainte Fare
            Garnot and Landrieu 2021). A linear per-step embedding takes the place of the pixel-set encoder. One
            instance encodes the whole input (z); a second instance encodes a window of +-WINDOW_DAYS around each
            clear step (h_t).
    BiGRU   torch.nn.GRU, bidirectional, with packed sequences so that neither direction runs through the padding
            after the end of the input.
    TempCNN three blocks of Conv1d (same-length padding), BatchNorm1d, ReLU and Dropout (Pelletier et al. 2019; the
            block of the PyTorch implementation in BreizhCrops, Russwurm et al. 2020). Block outputs after the end of
            the input are set to zero, as the convolution's own zero padding does at the edge of a sequence.

Input of every model (built in notebook 05):
    x         (B, T, C) float  standardized input channels (config.MODEL_CHANNELS), 0 on steps without a clear acquisition
    observed  (B, T) bool      True where the step holds a clear acquisition
    length    (B,) long        number of grid steps in the input; steps from `length` on are padding
An observation channel (observed as 0/1) is appended to x inside the model, so every encoder can tell an empty
step from a feature value of 0.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

_LTAE_DIR = Path(__file__).resolve().parents[1] / "third_party" / "ltae"
if str(_LTAE_DIR) not in sys.path:
    sys.path.insert(0, str(_LTAE_DIR))
import ltae as authors_ltae  # noqa: E402


# ------------------------------------------------------------------ helpers
def masked_mean(h, mask):
    """Mean of h (B, T, D) over the steps where mask (B, T) is True; zero for a sequence without such steps."""
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def last_true_index(mask):
    """Index of the last True step of each row of mask (B, T); 0 for a row without True steps."""
    steps = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    return torch.where(mask, steps, torch.full_like(steps, -1)).max(dim=1).values.clamp(min=0)


def trim_to_batch(length, *tensors):
    """Cut the time axis (dim 1) of each tensor to the longest input of the batch.

    Inputs share the grid from its first step, so trimming the end keeps every position."""
    t = int(length.max())
    return tuple(v[:, :t] for v in tensors)


def longest_wavelength(period, d):
    """Longest wavelength, in position units, of the sinusoidal encoding of the authors' module for one head of
    dimension d: the angle of channel i is position / period ** (2 * (i // 2) / d)."""
    return 2.0 * math.pi * period ** (2 * ((d - 1) // 2) / d)


# ------------------------------------------------------------------ L-TAE
class MaskedScaledDotProductAttention(authors_ltae.ScaledDotProductAttention):
    """Scaled dot-product attention of the authors' module with a padding mask on the scores before the softmax,
    masked_fill(pad_mask, -1e3) as in the authors' 2021 implementation (utae-paps, src/backbones/ltae.py).
    pad_mask is (n_head * B, T), True on steps to ignore; it is set by MaskedLTAE before each call."""

    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__(temperature, attn_dropout)
        self.pad_mask = None

    def forward(self, q, k, v):
        attn = torch.matmul(q.unsqueeze(1), k.transpose(1, 2)) / self.temperature
        if self.pad_mask is not None:
            attn = attn.masked_fill(self.pad_mask.unsqueeze(1), -1e3)
        attn = self.dropout(self.softmax(attn))
        return torch.matmul(attn, v), attn


class MaskedLTAE(nn.Module):
    """The authors' LTAE module (d_model=None: per-step LayerNorm only) with masked attention.

    positions: day offsets of the input steps (a fixed table indexed by step, as in the authors' module).
    With every step valid, the output equals that of the unmodified module with the same weights."""

    def __init__(self, in_channels, n_head, d_k, n_neurons, dropout, period, positions):
        super().__init__()
        self.n_head = n_head
        self.ltae = authors_ltae.LTAE(in_channels=in_channels, n_head=n_head, d_k=d_k, n_neurons=list(n_neurons),
                                      dropout=dropout, d_model=None, T=period, len_max_seq=len(positions),
                                      positions=list(positions))
        original = self.ltae.attention_heads.attention
        self.ltae.attention_heads.attention = MaskedScaledDotProductAttention(original.temperature,
                                                                               original.dropout.p)

    def forward(self, x, valid):
        """x (N, T, in_channels); valid (N, T) bool. Returns (N, n_neurons[-1])."""
        attention = self.ltae.attention_heads.attention
        attention.pad_mask = (~valid).repeat(self.n_head, 1)
        try:
            return self.ltae(x)
        finally:
            attention.pad_mask = None

    def attend(self, x, valid):
        """First part of the authors' forward (d_model=None, positions given): input LayerNorm, position
        encoding and the attention heads, concatenated; each row of x is processed on its own, so the rows can be
        split into chunks. x (N, T, in_channels); valid (N, T) bool. Returns (N, in_channels)."""
        ltae = self.ltae
        n, seq_len, _ = x.shape
        x = ltae.inlayernorm(x)
        src_pos = torch.arange(0, seq_len, dtype=torch.long, device=x.device).expand(n, seq_len)
        enc = x + ltae.position_enc(src_pos)
        attention = ltae.attention_heads.attention
        attention.pad_mask = (~valid).repeat(self.n_head, 1)
        try:
            enc, _ = ltae.attention_heads(enc, enc, enc)
        finally:
            attention.pad_mask = None
        return enc.permute(1, 0, 2).contiguous().view(n, -1)

    def finish(self, enc):
        """Second part of the authors' forward: MLP (Linear, BatchNorm1d, ReLU), dropout and output LayerNorm, on
        all rows together, so that BatchNorm1d sees the same batch as in the unsplit forward."""
        ltae = self.ltae
        return ltae.outlayernorm(ltae.dropout(ltae.mlp(enc)))


class LTAEEncoder(nn.Module):
    """Linear per-step embedding, an L-TAE over the whole input (z) and an L-TAE over a window around each clear
    step (h_t). The two L-TAE instances have their own weights and position tables.

    The window L-TAE is computed without building the windows. In the authors' module (d_model=None) the input of a
    window is enc_o = LayerNorm(e_{t+o}) + P_o, the key is fc1_k(enc_o) and the value is enc_o, both affine in enc_o,
    and each head has one learned query Q_h. The score of head h at offset o is therefore
        Q_h . fc1_k(enc_o)_h / sqrt(d_k) = s_h(t+o) + p_h(o) + c_h,
    with s_h(step) = (W_h^T Q_h) . LayerNorm(e_step) / sqrt(d_k), p_h(o) = (W_h^T Q_h) . P_o / sqrt(d_k) and
    c_h = Q_h . b_h / sqrt(d_k), and the output of head h is sum_o a_h(o) (LayerNorm(e_{t+o})_h + P_{o,h}). The
    terms of each step and of each offset are computed once; the softmax, the padding mask (-1e3), the attention
    dropout, the MLP with BatchNorm1d (over all clear-step windows of the batch), the dropout and the output
    LayerNorm are those of the authors' module. window_reference computes the same output through the authors'
    module on explicit windows; the tests check that both agree."""

    def __init__(self, n_channels, n_steps, step_days, window_days, d_embed, n_head, d_k, d_out, dropout,
                 period_series, period_window):
        super().__init__()
        if d_embed % n_head:
            raise ValueError("d_embed must be a multiple of n_head")
        d_head = d_embed // n_head
        half = window_days // step_days
        for period, span in ((period_series, n_steps * step_days), (period_window, 2 * half * step_days)):
            if longest_wavelength(period, d_head) < span:
                raise ValueError(f"positional period {period} too short for a span of {span} days with "
                                 f"{d_head} channels per head")
        self.half = half
        self.n_head = n_head
        self.embed = nn.Linear(n_channels, d_embed)
        self.series = MaskedLTAE(d_embed, n_head, d_k, [d_embed, d_out], dropout, period_series,
                                 [i * step_days for i in range(n_steps)])
        self.window = MaskedLTAE(d_embed, n_head, d_k, [d_embed, d_out], dropout, period_window,
                                 [i * step_days for i in range(-half, half + 1)])
        self.d_step = self.d_seq = d_out

    def _window_heads(self, e, observed):
        """Concatenated heads of the window L-TAE for the window centred on every step: (B, T, d_embed)."""
        ltae = self.window.ltae
        heads = ltae.attention_heads
        attention = heads.attention
        n_batch, n_steps, d = e.shape
        w, n_head = 2 * self.half + 1, self.n_head
        d_k, d_c = heads.d_k, d // n_head
        x = ltae.inlayernorm(nn.functional.pad(e, (0, 0, self.half, self.half)))      # (B, T + 2 half, d)
        valid = nn.functional.pad(observed, (self.half, self.half), value=False)
        pos = ltae.position_enc(torch.arange(w, device=e.device))                   # (w, d)
        weight = heads.fc1_k.weight.view(n_head, d_k, d)
        u = torch.einsum("hk,hkd->hd", heads.Q, weight)                              # W_h^T Q_h, (n_head, d)
        s = x @ u.t() / attention.temperature                                       # (B, T + 2 half, n_head)
        p = pos @ u.t() / attention.temperature                                     # (w, n_head)
        c = (heads.Q * heads.fc1_k.bias.view(n_head, d_k)).sum(-1) / attention.temperature
        scores = s.unfold(1, w, 1) + (p.t() + c[:, None])                           # (B, T, n_head, w)
        scores = scores.masked_fill(~valid.unfold(1, w, 1)[:, :, None, :], -1e3)
        a = attention.dropout(attention.softmax(scores.reshape(-1, 1, w))).view(n_batch, n_steps, n_head, w)
        out = torch.einsum("btho,ohc->bthc", a, pos.view(w, n_head, d_c))
        for o in range(w):
            out = out + a[..., o, None] * x[:, o:o + n_steps].view(n_batch, n_steps, n_head, d_c)
        return out.reshape(n_batch, n_steps, d)

    def forward(self, inputs, observed, length):
        e = self.embed(inputs)                                            # (B, T, d_embed)
        z = self.series(e, observed)                                      # (B, d_out)
        h = e.new_zeros(e.shape[0], e.shape[1], self.d_step)
        if observed.any():
            h[observed] = self.window.finish(self._window_heads(e, observed)[observed])   # clear steps only
        return h, z

    def window_reference(self, e, observed):
        """The window outputs of the clear steps through the authors' module on explicit windows (for the tests)."""
        w = 2 * self.half + 1
        e_pad = nn.functional.pad(e, (0, 0, self.half, self.half))
        v_pad = nn.functional.pad(observed, (self.half, self.half), value=False)
        e_win = e_pad.unfold(1, w, 1).permute(0, 1, 3, 2)[observed]       # (n, w, d)
        v_win = v_pad.unfold(1, w, 1)[observed]                           # (n, w)
        return self.window(e_win, v_win)


# ------------------------------------------------------------------ BiGRU
class BiGRUEncoder(nn.Module):
    """torch.nn.GRU, bidirectional, on packed sequences (padding after `length` is not read)."""

    def __init__(self, n_channels, hidden_dim, n_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(input_size=n_channels, hidden_size=hidden_dim, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.d_step = self.d_seq = 2 * hidden_dim

    def forward(self, inputs, observed, length):
        packed = nn.utils.rnn.pack_padded_sequence(inputs, length.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=inputs.shape[1])
        h = self.dropout(h)                                               # (B, T, 2 hidden)
        return h, masked_mean(h, observed)


# ------------------------------------------------------------------ TempCNN
class MaskedBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d whose statistics in training are taken over the steps inside the inputs only.

    inside: (B, 1, T) with 1 on the steps up to the end of each input and 0 on the padding after it. Batches mix
    inputs of very different lengths (random ends of the detection samples), so batch statistics over all steps
    would mix in the padding, and the running statistics used in evaluation would differ from those of unpadded
    inputs. Steps inside an input without a clear acquisition are inputs of the model and enter the statistics.
    With no padding, and in evaluation, it equals nn.BatchNorm1d."""

    def forward(self, x, inside):
        if not self.training:
            return super().forward(x)
        x32, w = x.float(), inside.float()
        n = w.sum() * 1.0
        mean = (x32 * w).sum((0, 2)) / n
        var = (((x32 - mean[None, :, None]) ** 2) * w).sum((0, 2)) / n
        with torch.no_grad():
            self.num_batches_tracked += 1
            self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean)
            self.running_var.mul_(1 - self.momentum).add_(self.momentum * var * n / (n - 1))
        out = (x32 - mean[None, :, None]) / torch.sqrt(var[None, :, None] + self.eps)
        return out * self.weight[None, :, None] + self.bias[None, :, None]


class TempCNNBlock(nn.Module):
    """Conv1d with same-length padding, batch normalization, ReLU, Dropout (Pelletier et al. 2019); the batch
    normalization takes its statistics over the steps inside the inputs (MaskedBatchNorm1d)."""

    def __init__(self, in_channels, out_channels, kernel_size, dropout):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm = MaskedBatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, inside):
        return self.dropout(torch.relu(self.norm(self.conv(h), inside))) * inside


class TempCNNEncoder(nn.Module):
    """Three TempCNN blocks; outputs after the end of the input are set to zero after each block."""

    def __init__(self, n_channels, hidden_dim, kernel_size, dropout):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd for same-length padding")
        self.blocks = nn.ModuleList([TempCNNBlock(n_channels, hidden_dim, kernel_size, dropout),
                                     TempCNNBlock(hidden_dim, hidden_dim, kernel_size, dropout),
                                     TempCNNBlock(hidden_dim, hidden_dim, kernel_size, dropout)])
        self.d_step = self.d_seq = hidden_dim

    def forward(self, inputs, observed, length):
        steps = torch.arange(inputs.shape[1], device=inputs.device)
        inside = (steps[None, :] < length[:, None]).unsqueeze(1).to(inputs.dtype)   # (B, 1, T)
        h = inputs.transpose(1, 2)
        for block in self.blocks:
            h = block(h, inside)
        h = h.transpose(1, 2)                                             # (B, T, hidden)
        return h, masked_mean(h, observed)


# ------------------------------------------------------------------ heads and model
def _head(d_in, d_hidden, dropout, d_out=1):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_out))


class FireModel(nn.Module):
    """Encoder + four heads, identical for the three encoders.

    Outputs (no activation on the regression heads; targets are standardized per fold):
        detection_logit (B, T)  fire since the previous clear acquisition (logit; sigmoid inside the focal loss)
        severity        (B, T)  severity of the fire, read at the t_post step
        recovery        (B, H)  recovery at each horizon after the last fire (one head, H outputs)
        persistence     (B,)    log(days) from the last fire to the return to the level before the first fire
    """

    def __init__(self, encoder, head_hidden, head_dropout, n_horizons=2):
        super().__init__()
        self.encoder = encoder
        d_step, d_seq = encoder.d_step, encoder.d_seq
        self.detection = _head(d_step, head_hidden, head_dropout)
        self.severity = _head(d_step, head_hidden, head_dropout)
        self.recovery = _head(d_seq + d_step, head_hidden, head_dropout, n_horizons)
        self.persistence = _head(d_seq + d_step, head_hidden, head_dropout)

    def forward(self, x, observed, length):
        inputs = torch.cat([x, observed.unsqueeze(-1).to(x.dtype)], dim=-1)
        h, z = self.encoder(inputs, observed, length)
        h_last = h[torch.arange(h.shape[0], device=h.device), last_true_index(observed)]
        pixel = torch.cat([z, h_last], dim=-1)
        return {"detection_logit": self.detection(h).squeeze(-1),
                "severity": self.severity(h).squeeze(-1),
                "recovery": self.recovery(pixel),
                "persistence": self.persistence(pixel).squeeze(-1)}


def build_model(name, n_features, n_steps, step_days, hp, n_horizons=2):
    """name: 'ltae', 'bigru' or 'tempcnn'; n_features: channels of x (the observation channel is added here);
    hp: hyperparameters of the encoder and the heads (see config.MODEL_DEFAULTS)."""
    n_channels = n_features + 1
    if name == "ltae":
        encoder = LTAEEncoder(n_channels, n_steps, step_days, hp["window_days"], hp["d_embed"], hp["n_head"],
                              hp["d_k"], hp["d_out"], hp["dropout"], hp["period_series"], hp["period_window"])
    elif name == "bigru":
        encoder = BiGRUEncoder(n_channels, hp["hidden_dim"], hp["n_layers"], hp["dropout"])
    elif name == "tempcnn":
        encoder = TempCNNEncoder(n_channels, hp["hidden_dim"], hp["kernel_size"], hp["dropout"])
    else:
        raise ValueError(f"unknown model {name}")
    return FireModel(encoder, hp["head_hidden"], hp["dropout"], n_horizons)
