"""Project-wide configuration: paths, seasons, stages and feature definitions.

All paths are resolved relative to the repository root so that the project
runs from any working directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "openf1"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
METRICS = OUTPUTS / "metrics"
MODELS = OUTPUTS / "models"
LOGS = OUTPUTS / "logs"

for _p in (DATA_RAW, DATA_PROCESSED, OUTPUTS, FIGURES, METRICS, MODELS, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

OPENF1_BASE = "https://api.openf1.org/v1"
JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"

# Seasons available from OpenF1. 2023 is the training season; the 2024 season
# is split chronologically into validation (first half) and test (second half).
TRAIN_SEASON = 2023
EVAL_SEASON = 2024
SEASONS = (TRAIN_SEASON, EVAL_SEASON)

# Evaluation stages as a fraction of the scheduled race distance.
STAGES = (0.10, 0.25, 0.50, 0.75)

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

# Per-lap (sequence) features. Order matters: it is the channel order of the
# (batch, time, channels) tensors.
LAP_FEATURES = [
    "pos_frac",             # current position / field size
    "pos_delta_grid",       # grid position - current position
    "gap_to_leader",        # seconds behind leader, clipped
    "gap_to_ahead",         # seconds behind car directly ahead
    "lap_time",             # lap time in seconds
    "lap_delta_own",        # lap time - driver's median lap time so far
    "lap_delta_field",      # lap time - field median lap time this lap
    "tyre_age",             # laps on current set
    "compound_soft",
    "compound_medium",
    "compound_hard",
    "compound_other",
    "stint_number",
    "is_pit_in",            # pit entry at the end of this lap
    "is_pit_out",           # out-lap
    "laps_since_pit",
    "lap_frac",             # lap number / race length
    "laps_remaining_frac",
]

# Subset switched off in the "no tyre / pit features" ablation.
TYRE_PIT_FEATURES = [
    "tyre_age",
    "compound_soft",
    "compound_medium",
    "compound_hard",
    "compound_other",
    "stint_number",
    "is_pit_in",
    "is_pit_out",
    "laps_since_pit",
]

# Static (per driver-race) numeric features, in addition to the driver and
# team embedding indices.  The "last_*" block is the state observed at the
# cutoff; feeding it directly to the heads gives the model a skip connection
# to the current race order, while the sequence encoder models how that state
# is evolving.  Without it the recurrent summary has to carry the current
# position through dozens of timesteps and tends to underfit.
STATIC_FEATURES = [
    "grid_frac",            # (grid - 1) / (field size - 1)
    "grid_missing",
    "field_size_frac",      # number of starters / 20
    "cutoff_frac",          # stage fraction f
    "last_pos_frac",
    "last_gap_leader",      # clipped seconds / 60
    "last_gap_ahead",       # clipped seconds / 30
    "last_tyre_age",        # clipped laps / 50
    "last_delta_own",       # clipped seconds / 10
    "last_delta_field",     # clipped seconds / 10
    "last_laps_since_pit",  # clipped laps / 40
    "last_is_pit_in",
]

COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN")

# Team name normalisation so that constructor identity transfers across the
# 2023 -> 2024 season boundary (several teams were renamed).
TEAM_LINEAGE = {
    "Red Bull Racing": "Red Bull",
    "Ferrari": "Ferrari",
    "Mercedes": "Mercedes",
    "McLaren": "McLaren",
    "Aston Martin": "Aston Martin",
    "Alpine": "Alpine",
    "Williams": "Williams",
    "Haas F1 Team": "Haas",
    "AlphaTauri": "RB",
    "RB": "RB",
    "Alfa Romeo": "Sauber",
    "Kick Sauber": "Sauber",
    "Sauber": "Sauber",
    "Racing Bulls": "RB",
}

# Padding / OOV indices.
PAD = 0
OOV = 0


@dataclass
class TrainConfig:
    """Hyperparameters shared by every model configuration."""

    arch: str = "gru"            # gru | lstm | transformer | mlp
    hidden: int = 48
    layers: int = 1
    dropout: float = 0.2
    head_hidden: int = 32
    lr: float = 3e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 300
    patience: int = 40
    win_loss_weight: float = 0.5
    task: str = "both"          # both | rank | winner
    win_prior_init: float = 0.5  # strength of the current-order winner prior
    grad_clip: float = 1.0
    driver_emb_dim: int = 8
    team_emb_dim: int = 4
    max_seq_len: int = 80
    use_tyre_pit: bool = True
    seed: int = 0
    tag: str = "main"


@dataclass
class ExperimentSpec:
    """One row of the experiment matrix."""

    name: str
    arch: str = "gru"
    seq_len: int | None = None
    use_tyre_pit: bool = True
    seeds: tuple[int, ...] = (0, 1, 2)
    stages: tuple[float, ...] = field(default_factory=lambda: STAGES)
