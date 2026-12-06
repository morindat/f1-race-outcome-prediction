"""Sequence construction and leakage-safe feature scaling.

A *sample* is one driver in one race at one stage of the race.  Its inputs are
the ordered lap rows from the start of the race up to a common race-time
cutoff, plus static per-driver / per-race features.  The targets are the
driver's final classification and a winner indicator.

The stage cutoff is defined by the leader's lap-end timestamp at the cutoff
lap, so every driver's sequence stops at the same wall-clock moment.  No
observation after the cutoff can enter the inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LAP_FEATURES, OOV, TYRE_PIT_FEATURES, TrainConfig


class FeatureScaler:
    """Per-channel standardisation fitted on training laps only."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean
        self.std = std

    @classmethod
    def fit(cls, laps: pd.DataFrame, features: list[str]) -> "FeatureScaler":
        x = laps[features].to_numpy(dtype=np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-6] = 1.0
        return cls(mean, std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        z = (x - self.mean) / self.std
        return np.clip(z, -8.0, 8.0)


class Encoders:
    """Categorical maps and scalers.  Fitted on the training split."""

    def __init__(self, driver_map: dict[int, int], team_map: dict[str, int],
                 scaler: FeatureScaler, target_mean: float, target_std: float,
                 features: list[str]):
        self.driver_map = driver_map
        self.team_map = team_map
        self.scaler = scaler
        self.target_mean = target_mean
        self.target_std = target_std
        self.features = features

    @property
    def n_drivers(self) -> int:
        return len(self.driver_map) + 1

    @property
    def n_teams(self) -> int:
        return len(self.team_map) + 1

    def driver_index(self, number: int) -> int:
        return self.driver_map.get(int(number), OOV)

    def team_index(self, team: str) -> int:
        return self.team_map.get(str(team), OOV)

    @classmethod
    def fit(cls, train_laps: pd.DataFrame, use_tyre_pit: bool = True) -> "Encoders":
        features = feature_list(use_tyre_pit)
        drivers = sorted(train_laps["driver_number"].unique())
        teams = sorted(train_laps["team"].unique())
        driver_map = {int(d): i + 1 for i, d in enumerate(drivers)}
        team_map = {str(t): i + 1 for i, t in enumerate(teams)}
        scaler = FeatureScaler.fit(train_laps, features)
        per_driver = train_laps.drop_duplicates(["session_key", "driver_number"])
        target_mean = float(per_driver["final_pos"].mean())
        target_std = float(per_driver["final_pos"].std())
        return cls(driver_map, team_map, scaler, target_mean, target_std, features)


def feature_list(use_tyre_pit: bool = True) -> list[str]:
    if use_tyre_pit:
        return list(LAP_FEATURES)
    return [f for f in LAP_FEATURES if f not in TYRE_PIT_FEATURES]


def stage_cutoff(laps: pd.DataFrame, stage: float) -> tuple[int, pd.Timestamp]:
    """Cutoff lap and wall-clock time for one race at a given stage.

    The cutoff lap is a fixed fraction of the scheduled distance.  The cutoff
    time is the moment the race leader completed that lap; all drivers are
    truncated at that same moment, which keeps the comparison fair when cars
    are lapped or have retired.
    """
    race_length = int(laps["race_length"].iloc[0])
    cutoff_lap = max(1, int(np.ceil(stage * race_length)))
    at_lap = laps[laps["lap_number"] == cutoff_lap]
    if len(at_lap):
        cutoff_time = at_lap["lap_end"].min()
    else:
        cutoff_time = laps["lap_end"].max()
    return cutoff_lap, cutoff_time


def build_stage_dataset(
    laps: pd.DataFrame,
    stage: float,
    encoders: Encoders,
    cfg: TrainConfig,
    *,
    seq_len: int | None = None,
    split: str | None = None,
    max_seq_len: int | None = None,
) -> dict:
    """Build padded tensors for one stage.

    Returns a dict of numpy arrays plus a metadata frame with one row per
    sample (race, driver, final position, baseline predictions, ...).
    """
    if split is not None:
        laps = laps[laps["split"] == split]

    features = encoders.features
    max_seq_len = max_seq_len or cfg.max_seq_len

    xs, masks, statics, driver_idx, team_idx = [], [], [], [], []
    meta_rows = []
    race_ids: list[int] = []

    for race_pos, (race_key, race_laps) in enumerate(laps.groupby("session_key", sort=True)):
        cutoff_lap, cutoff_time = stage_cutoff(race_laps, stage)
        visible = race_laps[
            (race_laps["lap_number"] <= cutoff_lap) & (race_laps["lap_end"] <= cutoff_time)
        ]
        for driver, grp in visible.groupby("driver_number"):
            seq = grp.sort_values("lap_number").tail(seq_len) if seq_len else grp.sort_values("lap_number")
            seq = seq.tail(max_seq_len)
            if len(seq) == 0:
                continue
            raw = seq[features].to_numpy(dtype=np.float64)
            xs.append(encoders.scaler.transform(raw).astype(np.float32))
            masks.append(np.ones(len(seq), dtype=np.float32))
            last = seq.iloc[-1]
            field_size = max(int(round(seq["field_size_frac"].iloc[0] * 20)), 2)
            statics.append(
                [
                    seq["grid_frac"].iloc[0],
                    seq["grid_missing"].iloc[0],
                    seq["field_size_frac"].iloc[0],
                    stage,
                    (last["position"] - 1) / (field_size - 1),
                    min(last["gap_to_leader"], 120.0) / 60.0,
                    min(last["gap_to_ahead"], 60.0) / 30.0,
                    min(last["tyre_age"], 50.0) / 50.0,
                    np.clip(last["lap_delta_own"], -10.0, 10.0) / 10.0,
                    np.clip(last["lap_delta_field"], -10.0, 10.0) / 10.0,
                    min(last["laps_since_pit"], 40.0) / 40.0,
                    float(last["is_pit_in"]),
                ]
            )
            driver_idx.append(encoders.driver_index(driver))
            team_idx.append(encoders.team_index(seq["team"].iloc[0]))
            race_ids.append(race_pos)
            meta_rows.append(
                {
                    "session_key": int(race_key),
                    "race_pos": race_pos,
                    "season": int(seq["season"].iloc[0]),
                    "round": int(seq["round"].iloc[0]),
                    "country": seq["country"].iloc[0],
                    "driver_number": int(driver),
                    "driver": seq["name_acronym"].iloc[0],
                    "team": seq["team"].iloc[0],
                    "final_pos": int(seq["final_pos"].iloc[0]),
                    "is_winner": int(seq["is_winner"].iloc[0]),
                    "dnf": bool(seq["dnf"].iloc[0]),
                    "grid": float(seq["grid"].iloc[0]),
                    "cur_pos": float(seq["position"].iloc[-1]),
                    "laps_available": int(len(seq)),
                    "last_lap": int(seq["lap_number"].iloc[-1]),
                    "cutoff_lap": cutoff_lap,
                    "race_length": int(seq["race_length"].iloc[0]),
                    "stage": stage,
                }
            )

    if not xs:
        raise ValueError(f"no samples for stage={stage} split={split}")

    length = max(len(x) for x in xs)
    n, f = len(xs), len(features)
    X = np.zeros((n, length, f), dtype=np.float32)
    M = np.zeros((n, length), dtype=np.float32)
    for i, (x, m) in enumerate(zip(xs, masks)):
        X[i, : len(x)] = x
        M[i, : len(m)] = m

    meta = pd.DataFrame(meta_rows)
    y_rank = meta["final_pos"].to_numpy(dtype=np.float32)
    y_rank_z = (y_rank - encoders.target_mean) / encoders.target_std
    prior_rank = meta["cur_pos"].to_numpy(dtype=np.float32)
    prior_rank_z = (prior_rank - encoders.target_mean) / encoders.target_std

    return {
        "X": X,
        "mask": M,
        "static": np.asarray(statics, dtype=np.float32),
        "driver_idx": np.asarray(driver_idx, dtype=np.int64),
        "team_idx": np.asarray(team_idx, dtype=np.int64),
        "y_rank": y_rank,
        "y_rank_z": y_rank_z.astype(np.float32),
        "y_win": meta["is_winner"].to_numpy(dtype=np.float32),
        # Residual-learning priors: the current race order.  The rank head
        # predicts a correction to the current position; the winner head adds
        # a correction to a "current order is predictive" score.
        "prior_rank_z": prior_rank_z.astype(np.float32),
        "prior_win": (-(prior_rank - 1.0)).astype(np.float32),
        "race_idx": np.asarray(race_ids, dtype=np.int64),
        "meta": meta,
        "features": features,
        "stage": stage,
    }


def concat_datasets(parts: list[dict]) -> dict:
    """Stack stage datasets into one training set.

    The encoder sees sequences from several race-progress cutoffs, which both
    augments the small training set (22 races) and conditions the model on the
    ``cutoff_frac`` static feature.  Race indices are offset so the listwise
    softmax still treats every (race, stage) group separately.
    """
    max_len = max(p["X"].shape[1] for p in parts)
    xs, masks, statics, race_idx = [], [], [], []
    offset = 0
    for part in parts:
        x = part["X"]
        m = part["mask"]
        if x.shape[1] < max_len:
            pad = max_len - x.shape[1]
            x = np.pad(x, ((0, 0), (0, pad), (0, 0)))
            m = np.pad(m, ((0, 0), (0, pad)))
        xs.append(x)
        masks.append(m)
        statics.append(part["static"])
        race_idx.append(part["race_idx"] + offset)
        offset += int(part["race_idx"].max()) + 1

    return {
        "X": np.concatenate(xs),
        "mask": np.concatenate(masks),
        "static": np.concatenate(statics),
        "driver_idx": np.concatenate([p["driver_idx"] for p in parts]),
        "team_idx": np.concatenate([p["team_idx"] for p in parts]),
        "y_rank": np.concatenate([p["y_rank"] for p in parts]),
        "y_rank_z": np.concatenate([p["y_rank_z"] for p in parts]),
        "y_win": np.concatenate([p["y_win"] for p in parts]),
        "prior_rank_z": np.concatenate([p["prior_rank_z"] for p in parts]),
        "prior_win": np.concatenate([p["prior_win"] for p in parts]),
        "race_idx": np.concatenate(race_idx),
        "meta": pd.concat([p["meta"] for p in parts], ignore_index=True),
        "features": parts[0]["features"],
        "stage": None,
    }
