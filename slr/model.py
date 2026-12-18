"""Models written from scratch: LSTM, GRU, bidirectional wrapper, attention pooling, full classifier, 1D-CNN baseline.

Gate order matches PyTorch (LSTM: i, f, g, o; GRU: r, z, n) so our layers can be checked
against nn.LSTM / nn.GRU by copying weights.
"""

import torch
from torch import nn


class LSTMLayer(nn.Module):
    """One-direction LSTM over a whole sequence.

    i = σ(W_i x + U_i h + b_i)      input gate
    f = σ(W_f x + U_f h + b_f)      forget gate
    g = tanh(W_g x + U_g h + b_g)   candidate
    o = σ(W_o x + U_o h + b_o)      output gate
    c' = f * c + i * g
    h' = o * tanh(c')
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W = nn.Linear(input_size, 4 * hidden_size)  # all four gates in one matmul
        self.U = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        with (
            torch.no_grad()
        ):  # forget-gate bias 1: remember by default at the start of training
            self.W.bias[hidden_size : 2 * hidden_size].fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, I) -> (B, T, H)
        B, T, _ = x.shape
        xw = self.W(x)  # input part for every time step at once
        h = x.new_zeros(B, self.hidden_size)
        c = x.new_zeros(B, self.hidden_size)
        outputs = []
        for t in range(T):
            i, f, g, o = (xw[:, t] + self.U(h)).chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            outputs.append(h)
        return torch.stack(outputs, dim=1)


class GRULayer(nn.Module):
    """One-direction GRU (baseline).

    r = σ(W_r x + U_r h + b)          reset gate
    z = σ(W_z x + U_z h + b)          update gate
    n = tanh(W_n x + r * (U_n h + b_hn))
    h' = (1 - z) * n + z * h
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W = nn.Linear(input_size, 3 * hidden_size)
        self.U = nn.Linear(hidden_size, 3 * hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        xw = self.W(x)
        h = x.new_zeros(B, self.hidden_size)
        outputs = []
        for t in range(T):
            xr, xz, xn = xw[:, t].chunk(3, dim=1)
            hr, hz, hn = self.U(h).chunk(3, dim=1)
            r = torch.sigmoid(xr + hr)
            z = torch.sigmoid(xz + hz)
            n = torch.tanh(xn + r * hn)
            h = (1 - z) * n + z * h
            outputs.append(h)
        return torch.stack(outputs, dim=1)


CELLS = {"lstm": LSTMLayer, "gru": GRULayer}


class Recurrent(nn.Module):
    """Uni- or bidirectional recurrent layer. Bidirectional = one layer reads forwards, one backwards,
    outputs are concatenated, so every frame sees the past and the future."""

    def __init__(
        self, cell: str, input_size: int, hidden_size: int, bidirectional: bool = True
    ):
        super().__init__()
        self.fw = CELLS[cell](input_size, hidden_size)
        self.bw = CELLS[cell](input_size, hidden_size) if bidirectional else None
        self.out_size = hidden_size * (2 if bidirectional else 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fw(x)
        if self.bw is None:
            return out
        back = self.bw(x.flip(1)).flip(1)  # read reversed, then put back in time order
        return torch.cat([out, back], dim=2)


class AttentionPool(nn.Module):
    """Score each frame, softmax over time, weighted sum of frame vectors.

    e_t = v · tanh(W h_t + b);  α = softmax(e);  context = Σ α_t h_t
    """

    def __init__(self, dim: int, att_dim: int = 128):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, att_dim), nn.Tanh(), nn.Linear(att_dim, 1)
        )

    def forward(self, h: torch.Tensor):  # (B, T, D) -> (B, D), (B, T)
        alpha = torch.softmax(self.score(h).squeeze(-1), dim=1)
        return (alpha.unsqueeze(-1) * h).sum(dim=1), alpha


class SignModel(nn.Module):
    """Dense(128)+LayerNorm -> 2 recurrent layers (dropout between) -> attention or mean pool
    -> Dense(256, ReLU) -> logits. Returns (logits, attention weights or None)."""

    def __init__(
        self,
        in_dim: int = 126,
        n_classes: int = 6,
        cell: str = "lstm",
        hidden: int = 128,
        bidirectional: bool = True,
        attention: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, 128), nn.LayerNorm(128))
        self.rnn1 = Recurrent(cell, 128, hidden, bidirectional)
        self.rnn2 = Recurrent(cell, self.rnn1.out_size, hidden, bidirectional)
        self.drop = nn.Dropout(dropout)
        d = self.rnn2.out_size
        self.pool = AttentionPool(d) if attention else None
        self.head = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, n_classes)
        )

    def forward(self, x: torch.Tensor):
        h = self.rnn2(self.drop(self.rnn1(self.proj(x))))
        if self.pool is None:
            return self.head(h.mean(dim=1)), None
        context, alpha = self.pool(h)
        return self.head(context), alpha


class CNN1D(nn.Module):
    """Baseline without recurrence: convolutions over time, then global average pooling."""

    def __init__(
        self,
        in_dim: int = 126,
        n_classes: int = 6,
        channels: int = 224,
        kernel: int = 5,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, 128), nn.LayerNorm(128))
        layers, c_in = [], 128
        for _ in range(3):
            layers += [
                nn.Conv1d(c_in, channels, kernel, padding=kernel // 2),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            c_in = channels
        self.convs = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(channels, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor):
        h = self.convs(self.proj(x).transpose(1, 2))  # Conv1d wants (B, C, T)
        return self.head(h.mean(dim=2)), None


def build_model(cfg: dict) -> nn.Module:
    """cfg keys: arch ('rnn' | 'cnn'), in_dim, n_classes, and SignModel / CNN1D arguments."""
    kw = {k: v for k, v in cfg.items() if k in ("in_dim", "n_classes")}
    if cfg.get("arch", "rnn") == "cnn":
        return CNN1D(**kw, channels=cfg.get("channels", 224))
    return SignModel(
        **kw,
        cell=cfg.get("cell", "lstm"),
        hidden=cfg.get("hidden", 128),
        bidirectional=cfg.get("bidirectional", True),
        attention=cfg.get("attention", True),
        dropout=cfg.get("dropout", 0.3),
    )


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
