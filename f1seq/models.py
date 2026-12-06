"""Sequential models for race-outcome prediction.

One shared encoder reads the lap sequence; two heads consume the pooled
representation plus static features:

* a **rank head** that regresses the final classification position, and
* a **winner head** that produces one score per driver, converted to a
  race-level probability distribution with a softmax *within each race*.

The multi-task objective is ``SmoothL1(rank) + lambda * listwise CE(winner)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the valid timesteps of a (B, L, H) tensor."""
    w = mask.unsqueeze(-1)
    return (x * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)


def last_valid(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Last valid timestep of a (B, L, H) tensor."""
    lengths = mask.sum(dim=1).long().clamp(min=1) - 1
    idx = lengths.view(-1, 1, 1).expand(-1, 1, x.size(-1))
    return x.gather(1, idx).squeeze(1)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        half = dim // 2
        div = torch.exp(
            torch.arange(0, half, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / max(dim, 1))
        )
        pe[:, :half] = torch.sin(position * div)
        pe[:, half : 2 * half] = torch.cos(position * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)]


class RaceOutcomeModel(nn.Module):
    """Shared encoder + rank/winner heads.

    Parameters
    ----------
    n_lap_features : int
        Number of per-lap channels (the F in (B, L, F) tensors).
    n_static : int
        Number of static numeric features.
    n_drivers, n_teams : int
        Vocabulary sizes *including* the OOV index 0.
    arch : {"gru", "lstm", "transformer", "mlp"}
        ``mlp`` is the non-sequential control: it only sees the latest lap.
    """

    def __init__(
        self,
        n_lap_features: int,
        n_static: int,
        n_drivers: int,
        n_teams: int,
        *,
        arch: str = "gru",
        hidden: int = 48,
        layers: int = 1,
        dropout: float = 0.2,
        head_hidden: int = 32,
        driver_emb_dim: int = 8,
        team_emb_dim: int = 4,
        win_prior_init: float = 0.5,
        max_seq_len: int = 128,
    ):
        super().__init__()
        self.arch = arch
        self.input_proj = nn.Linear(n_lap_features, hidden)
        self.input_norm = nn.LayerNorm(hidden)

        if arch == "gru":
            self.rnn = nn.GRU(
                hidden, hidden, num_layers=layers, batch_first=True,
                dropout=dropout if layers > 1 else 0.0,
            )
        elif arch == "lstm":
            self.rnn = nn.LSTM(
                hidden, hidden, num_layers=layers, batch_first=True,
                dropout=dropout if layers > 1 else 0.0,
            )
        elif arch == "transformer":
            self.pos = PositionalEncoding(hidden, max_len=max_seq_len + 1)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden, nhead=4, dim_feedforward=2 * hidden,
                dropout=dropout, batch_first=True, norm_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=max(1, layers))
        elif arch == "mlp":
            pass
        else:
            raise ValueError(f"unknown arch {arch!r}")

        self.driver_emb = nn.Embedding(n_drivers, driver_emb_dim, padding_idx=0)
        self.team_emb = nn.Embedding(n_teams, team_emb_dim, padding_idx=0)
        static_dim = hidden + driver_emb_dim + team_emb_dim
        self.static_proj = nn.Sequential(
            nn.Linear(n_static, 16), nn.GELU(), nn.LayerNorm(16)
        )
        self.trunk = nn.Sequential(
            nn.Linear(static_dim + 16, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(head_hidden),
        )
        self.rank_head = nn.Linear(head_hidden, 1)
        self.win_head = nn.Linear(head_hidden, 1)
        # Residual formulation: start close to the current-order prior and let
        # the encoder learn how much to move away from it.  The initial scale
        # is deliberately small so the untrained model already behaves like
        # the "current order" baseline.
        self.rank_residual_scale = nn.Parameter(torch.tensor(0.1))
        self.win_prior_scale = nn.Parameter(torch.tensor(win_prior_init))
        self.win_residual_scale = nn.Parameter(torch.tensor(0.1))

    def encode(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.input_norm(self.input_proj(x))
        if self.arch in ("gru", "lstm"):
            lengths = mask.sum(dim=1).long().clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths, batch_first=True, enforce_sorted=False
            )
            _, state = self.rnn(packed)
            h = state[0][-1] if self.arch == "lstm" else state[-1]
        elif self.arch == "transformer":
            h = self.encoder(self.pos(h), src_key_padding_mask=(mask == 0))
            h = masked_mean(h, mask)
        else:  # mlp: latest observed lap only
            h = last_valid(h, mask)
        return h

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        static: torch.Tensor,
        driver_idx: torch.Tensor,
        team_idx: torch.Tensor,
        prior_rank_z: torch.Tensor,
        prior_win: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x, mask)
        z = torch.cat(
            [h, self.driver_emb(driver_idx), self.team_emb(team_idx), self.static_proj(static)],
            dim=-1,
        )
        z = self.trunk(z)
        rank_z = prior_rank_z + self.rank_residual_scale * self.rank_head(z).squeeze(-1)
        win_logits = (
            self.win_prior_scale * prior_win
            + self.win_residual_scale * self.win_head(z).squeeze(-1)
        )
        return rank_z, win_logits


def listwise_winner_loss(
    win_logits: torch.Tensor, race_idx: torch.Tensor, winner: torch.Tensor
) -> torch.Tensor:
    """Softmax cross-entropy over the drivers *within each race*.

    ``race_idx`` labels which race each driver belongs to, so races can have
    different numbers of starters.  ``winner`` is a 0/1 indicator.
    """
    n_races = int(race_idx.max().item()) + 1
    maxima = torch.full(
        (n_races,), float("-inf"), device=win_logits.device, dtype=win_logits.dtype
    ).scatter_reduce(0, race_idx, win_logits, reduce="amax", include_self=True)
    exp = torch.exp(win_logits - maxima[race_idx])
    denom = torch.zeros(n_races, device=win_logits.device, dtype=win_logits.dtype)
    denom = denom.index_add(0, race_idx, exp)
    log_probs = win_logits - maxima[race_idx] - torch.log(denom[race_idx].clamp(min=1e-12))
    return -(log_probs * winner).sum() / winner.sum().clamp(min=1.0)


def race_softmax(scores: torch.Tensor, race_idx: torch.Tensor) -> torch.Tensor:
    """Turn per-driver scores into probabilities within each race."""
    n_races = int(race_idx.max().item()) + 1
    maxima = torch.full(
        (n_races,), float("-inf"), device=scores.device, dtype=scores.dtype
    ).scatter_reduce(0, race_idx, scores, reduce="amax", include_self=True)
    exp = torch.exp(scores - maxima[race_idx])
    denom = torch.zeros(n_races, device=scores.device, dtype=scores.dtype)
    denom = denom.index_add(0, race_idx, exp)
    return exp / denom[race_idx]
