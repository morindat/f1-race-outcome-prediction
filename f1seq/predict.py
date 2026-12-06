"""Single-race inference demo from a saved checkpoint.

Example:
    python -m f1seq.predict --session-key 9662 --stage 0.75 --task winner
    python -m f1seq.predict --session-key 9662 --stage 0.50 --task rank --seed 0

The checkpoint is one of the files written by ``f1seq.experiments`` to
``outputs/models``.  Encoders/scalers are refitted deterministically on the
2023 training split, so the same preprocessing is applied as during training.
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch

from .config import DATA_PROCESSED, MODELS, TrainConfig
from .features import Encoders, build_stage_dataset
from .models import RaceOutcomeModel
from .train import predict


def load_bundle(path, laps: pd.DataFrame) -> tuple[RaceOutcomeModel, Encoders, TrainConfig, dict]:
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    train_laps = laps[laps["split"] == "train"]
    encoders = Encoders.fit(train_laps, use_tyre_pit=True)
    assert encoders.driver_map == bundle["driver_map"], "encoder mismatch"
    assert encoders.team_map == bundle["team_map"], "encoder mismatch"

    cfg = TrainConfig(
        arch=bundle["arch"],
        hidden=bundle["hidden"],
        layers=bundle["layers"],
        dropout=bundle["dropout"],
        head_hidden=bundle["head_hidden"],
        max_seq_len=bundle["max_seq_len"],
        win_prior_init=bundle.get("win_prior_init", 0.5),
        task=bundle.get("task", "both"),
    )
    model = RaceOutcomeModel(
        n_lap_features=len(bundle["features"]),
        n_static=12,
        n_drivers=len(bundle["driver_map"]) + 1,
        n_teams=len(bundle["team_map"]) + 1,
        arch=cfg.arch,
        hidden=cfg.hidden,
        layers=cfg.layers,
        dropout=cfg.dropout,
        head_hidden=cfg.head_hidden,
        win_prior_init=cfg.win_prior_init,
        max_seq_len=cfg.max_seq_len,
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model, encoders, cfg, bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-key", type=int, default=9662, help="OpenF1 session key (default: 2024 Abu Dhabi)")
    parser.add_argument("--stage", type=float, default=0.75)
    parser.add_argument("--task", choices=["rank", "winner"], default="winner")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=None, help="explicit checkpoint path")
    args = parser.parse_args()

    laps = pd.read_parquet(DATA_PROCESSED / "laps.parquet")
    race = laps[laps["session_key"] == args.session_key]
    if race.empty:
        raise SystemExit(f"unknown session_key {args.session_key}")
    path = args.model or MODELS / f"main_gru_{args.task}_seed{args.seed}.pt"

    model, encoders, cfg, _ = load_bundle(path, laps)
    data = build_stage_dataset(race, args.stage, encoders, cfg, split=None)
    out = predict(model, data, encoders, "cpu")

    frame = out["meta"][
        ["driver", "team", "cur_pos", "laps_available", "final_pos", "is_winner"]
    ].copy()
    frame["pred_rank"] = out["rank_pred"].round(2)
    frame["win_prob"] = out["win_prob"].round(3)
    frame = frame.sort_values("win_prob", ascending=False).reset_index(drop=True)
    frame.index += 1

    name = f"{int(data['meta']['season'].iloc[0])} {data['meta']['country'].iloc[0]}"
    print(f"\n{name} — predictions at {args.stage:.0%} of race distance ({len(frame)} drivers)\n")
    print(frame.to_string())
    print("\nrank MAE:", round(out["rank"]["mae"], 3),
          "| per-race Spearman:", round(out["rank"]["spearman_mean"], 3))
    if args.task == "winner":
        print("winner log loss:", round(out["winner"]["winner_logloss"], 3),
              "| top pick correct:", bool(frame.loc[1, "is_winner"]))


if __name__ == "__main__":
    main()
