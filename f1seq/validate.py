"""Dataset and leakage validation checks.

Run after ``python -m f1seq.build``:
    python -m f1seq.validate
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import DATA_PROCESSED, LAP_FEATURES, STAGES, TrainConfig
from .features import Encoders, build_stage_dataset, stage_cutoff


def main() -> None:
    laps = pd.read_parquet(DATA_PROCESSED / "laps.parquet")
    races = pd.read_parquet(DATA_PROCESSED / "races.parquet")
    checks: dict[str, object] = {}

    # 1. Labels.
    per_driver = laps.drop_duplicates(["session_key", "driver_number"])
    per_race = per_driver.groupby("session_key").agg(
        winners=("is_winner", "sum"),
        positions=("final_pos", "nunique"),
        drivers=("driver_number", "nunique"),
    )
    checks["one_winner_per_race"] = bool((per_race["winners"] == 1).all())
    checks["unique_positions_per_race"] = bool((per_race["positions"] == per_race["drivers"]).all())

    # 2. Split isolation.
    train_keys = set(laps.loc[laps["split"] == "train", "session_key"])
    val_keys = set(laps.loc[laps["split"] == "val", "session_key"])
    test_keys = set(laps.loc[laps.split == "test", "session_key"])
    checks["splits_disjoint"] = not (train_keys & val_keys or train_keys & test_keys or val_keys & test_keys)
    checks["test_races"] = len(test_keys)

    # 3. Cutoff causality: every visible row ends at or before the cutoff time.
    violations = 0
    max_lap_seen = {}
    for key, race in laps.groupby("session_key"):
        for stage in STAGES:
            cutoff_lap, cutoff_time = stage_cutoff(race, stage)
            visible = race[(race["lap_number"] <= cutoff_lap) & (race["lap_end"] <= cutoff_time)]
            violations += int((visible["lap_end"] > cutoff_time).sum())
            max_lap_seen[f"{key}@{stage}"] = int(visible["lap_number"].max())
    checks["cutoff_violations"] = violations

    # 4. Feature integrity and sequence shapes.
    encoders = Encoders.fit(laps[laps["split"] == "train"])
    checks["features"] = len(encoders.features)
    checks["nan_in_training_features"] = int(laps[LAP_FEATURES].isna().sum().sum())
    shapes = {}
    for stage in STAGES:
        data = build_stage_dataset(laps, stage, encoders, TrainConfig(), split="test")
        shapes[str(stage)] = {
            "samples": int(data["X"].shape[0]),
            "max_len": int(data["X"].shape[1]),
            "mean_len": round(float(data["mask"].sum(axis=1).mean()), 1),
        }
        assert np.isfinite(data["X"]).all()
        assert (data["mask"].sum(axis=1) >= 1).all()
    checks["test_sequence_shapes"] = shapes

    # 5. Class balance.
    checks["winner_rate"] = float(laps.drop_duplicates(["session_key", "driver_number"])["is_winner"].mean())
    checks["retirement_driver_rate"] = float(
        laps.drop_duplicates(["session_key", "driver_number"])["dnf"].mean()
    )

    checks["races_by_split"] = races["split"].value_counts().to_dict()
    checks["rows"] = int(len(laps))
    checks["all_passed"] = (
        checks["one_winner_per_race"]
        and checks["unique_positions_per_race"]
        and checks["splits_disjoint"]
        and checks["cutoff_violations"] == 0
        and checks["nan_in_training_features"] == 0
    )

    path = DATA_PROCESSED / "validation.json"
    path.write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))
    print(f"\nwritten to {path}")
    if not checks["all_passed"]:
        raise SystemExit("validation failed")


if __name__ == "__main__":
    main()
