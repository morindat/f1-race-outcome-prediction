"""Run the full experiment matrix and persist metrics, predictions and models.

Usage:
    python -m f1seq.experiments [--stages 0.10 0.25 0.50 0.75] [--quick]

The matrix covers:
* the main GRU model at every stage (5 seeds),
* LSTM / Transformer / non-sequential MLP controls (3 seeds),
* sequence-length ablation: last 5 / 15 / 40 laps (3 seeds),
* tyre+pit feature ablation (3 seeds),
* baselines: current order, starting grid, current leader, pole sitter, uniform.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
import torch

from .config import (
    DATA_PROCESSED,
    LOGS,
    METRICS,
    MODELS,
    STAGES,
    ExperimentSpec,
    TrainConfig,
)
from .features import Encoders, build_stage_dataset
from .metrics import current_leader_baseline, rank_metrics, winner_metrics
from .train import run_multistage

log = logging.getLogger("experiments")

PREDICTIONS = METRICS.parent / "predictions"
PREDICTIONS.mkdir(parents=True, exist_ok=True)


def experiment_specs() -> list[ExperimentSpec]:
    return [
        ExperimentSpec("main_gru", arch="gru", seeds=(0, 1, 2, 3, 4)),
        ExperimentSpec("arch_lstm", arch="lstm", seeds=(0, 1, 2)),
        ExperimentSpec("arch_transformer", arch="transformer", seeds=(0, 1, 2)),
        ExperimentSpec("arch_mlp_snapshot", arch="mlp", seeds=(0, 1, 2)),
        ExperimentSpec("seq_5", arch="gru", seq_len=5, seeds=(0, 1, 2)),
        ExperimentSpec("seq_15", arch="gru", seq_len=15, seeds=(0, 1, 2)),
        ExperimentSpec("seq_40", arch="gru", seq_len=40, seeds=(0, 1, 2)),
        ExperimentSpec("no_tyre_pit", arch="gru", use_tyre_pit=False, seeds=(0, 1, 2)),
    ]


def _record(spec: ExperimentSpec, task: str, stage: float, seed: int, out: dict) -> dict:
    row = {
        "spec": spec.name,
        "task": task,
        "arch": spec.arch,
        "seq_len": spec.seq_len or 0,
        "use_tyre_pit": spec.use_tyre_pit,
        "stage": stage,
        "seed": seed,
        "best_epoch": out["best_epoch"],
        "n_epochs": len(out["history"]),
    }
    for split in ("val", "test"):
        for key, value in out["results"][split][stage]["rank"].items():
            row[f"{split}_{key}"] = value
        for key, value in out["results"][split][stage]["winner"].items():
            row[f"{split}_{key}"] = value
    return row


def _save_bundle(path, model, encoders, cfg: TrainConfig) -> None:
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "arch": cfg.arch,
            "hidden": cfg.hidden,
            "layers": cfg.layers,
            "dropout": cfg.dropout,
            "head_hidden": cfg.head_hidden,
            "n_lap_features": len(encoders.features),
            "features": encoders.features,
            "driver_map": encoders.driver_map,
            "team_map": encoders.team_map,
            "target_mean": encoders.target_mean,
            "target_std": encoders.target_std,
            "seed": cfg.seed,
            "task": cfg.task,
            "win_prior_init": cfg.win_prior_init,
            "max_seq_len": cfg.max_seq_len,
        },
        path,
    )


def run_matrix(laps: pd.DataFrame, stages: tuple[float, ...], specs: list[ExperimentSpec]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        for task in ("rank", "winner"):
            for seed in spec.seeds:
                t0 = time.time()
                cfg = TrainConfig(
                    arch=spec.arch,
                    seed=seed,
                    use_tyre_pit=spec.use_tyre_pit,
                    task=("both" if task == "rank" else "winner"),
                    win_prior_init=(0.5 if task == "rank" else 1.0),
                    tag=spec.name,
                    lr=3e-3,
                    dropout=0.3,
                    weight_decay=1e-3,
                    win_loss_weight=0.3,
                )
                out = run_multistage(
                    laps, cfg, train_stages=stages, eval_stages=stages, seq_len=spec.seq_len
                )
                model_tag = f"{spec.name}_{task}_seed{seed}"
                _save_bundle(MODELS / f"{model_tag}.pt", out["model"], out["encoders"], cfg)
                pd.DataFrame(out["history"]).to_csv(
                    METRICS / f"history_{model_tag}.csv", index=False
                )

                for stage in stages:
                    row = _record(spec, task, stage, seed, out)
                    row["seconds"] = round(time.time() - t0, 1) / len(stages)
                    rows.append(row)

                    pred = out["results"]["test"][stage]
                    frame = pred["meta"].copy()
                    frame["pred_rank"] = pred["rank_pred"]
                    frame["pred_win_prob"] = pred["win_prob"]
                    frame["seed"] = seed
                    frame["task"] = task
                    frame.to_parquet(
                        PREDICTIONS / f"{model_tag}_s{stage:.2f}_test.parquet", index=False
                    )

                    log.info(
                        "%-18s %-6s stage=%.2f seed=%d | test MAE %.2f rho %.3f | logloss %.3f acc %.2f | %4.1fs",
                        spec.name, task, stage, seed,
                        row["test_mae"], row["test_spearman_mean"],
                        row["test_winner_logloss"], row["test_winner_accuracy"],
                        row["seconds"],
                    )
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    keys = ["spec", "task", "arch", "seq_len", "use_tyre_pit", "stage"]
    value_cols = [
        "test_mae", "test_rmse", "test_spearman_mean", "test_spearman_pooled",
        "test_winner_logloss", "test_winner_accuracy", "test_winner_top3_accuracy",
        "test_winner_brier",
        "val_mae", "val_spearman_mean", "val_winner_logloss", "val_winner_accuracy",
    ]
    agg = runs.groupby(keys)[value_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join([c for c in col if c]) for col in agg.columns.to_flat_index()]
    return agg


def _rank_block(pred, meta: pd.DataFrame) -> dict:
    race_idx = meta["race_pos"].to_numpy()
    return {
        f"rank_{k}": v
        for k, v in rank_metrics(
            np.asarray(pred, dtype=float), meta["final_pos"].to_numpy(), race_idx
        ).items()
    }


def baselines(laps: pd.DataFrame, stages: tuple[float, ...]) -> pd.DataFrame:
    encoders = Encoders.fit(laps[laps["split"] == "train"])
    cfg = TrainConfig()
    frames = []
    for stage in stages:
        for split in ("val", "test"):
            data = build_stage_dataset(laps, stage, encoders, cfg, split=split)
            meta = data["meta"]
            race_idx = meta["race_pos"].to_numpy()

            rows = [
                {"stage": stage, "split": split, "baseline": "current_order",
                 **_rank_block(meta["cur_pos"], meta)},
                {"stage": stage, "split": split, "baseline": "grid",
                 **_rank_block(meta["grid"], meta)},
            ]

            leader_prob, y = current_leader_baseline(meta)
            rows.append({
                "stage": stage, "split": split, "baseline": "current_leader",
                **winner_metrics(leader_prob, y, race_idx),
            })

            # Pole sitter baseline: same smoothing, but the pole man is picked.
            pole_prob = np.zeros(len(meta))
            for idx in _group_indices(race_idx):
                pole = idx[int(np.argmin(meta.iloc[idx]["grid"].to_numpy()))]
                pole_prob[idx] = 0.05 / max(len(idx) - 1, 1)
                pole_prob[pole] = 0.95
            rows.append({
                "stage": stage, "split": split, "baseline": "pole_sitter",
                **winner_metrics(pole_prob, y, race_idx),
            })

            uniform = np.zeros(len(meta))
            for idx in _group_indices(race_idx):
                uniform[idx] = 1.0 / len(idx)
            rows.append({
                "stage": stage, "split": split, "baseline": "uniform",
                **winner_metrics(uniform, y, race_idx),
            })
            frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True)


def _group_indices(race_idx: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(race_idx, kind="stable")
    sorted_idx = race_idx[order]
    boundaries = np.flatnonzero(np.diff(sorted_idx)) + 1
    return np.split(order, boundaries)


def merge_outputs() -> None:
    """Combine per-stage result files written by parallel workers."""
    run_files = sorted(METRICS.glob("runs_*.csv"))
    base_files = sorted(METRICS.glob("baselines_*.csv"))
    if not run_files:
        raise SystemExit("no per-stage runs_*.csv files found")

    runs = pd.concat([pd.read_csv(f) for f in run_files], ignore_index=True)
    runs = runs.drop_duplicates(["spec", "task", "stage", "seed"], keep="last")
    runs.to_csv(METRICS / "runs.csv", index=False)

    summary = summarise(runs)
    summary.to_csv(METRICS / "summary.csv", index=False)

    bases = pd.concat([pd.read_csv(f) for f in base_files], ignore_index=True)
    bases = bases.drop_duplicates(["stage", "split", "baseline"], keep="last")
    bases.to_csv(METRICS / "baselines.csv", index=False)

    meta = {
        "stages": sorted(runs["stage"].unique().tolist()),
        "specs": sorted(runs["spec"].unique().tolist()),
        "n_runs": int(len(runs)),
    }
    (METRICS / "experiment_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("merged %d runs and %d baseline rows", len(runs), len(bases))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", type=float, nargs="+", default=list(STAGES))
    parser.add_argument("--quick", action="store_true", help="one seed, fewer epochs")
    parser.add_argument("--specs", nargs="+", default=None, help="subset of experiment specs")
    parser.add_argument("--suffix", default="", help="suffix for per-worker output files")
    parser.add_argument("--merge", action="store_true", help="merge per-worker outputs and exit")
    args = parser.parse_args()

    LOGS.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOGS / "experiments.log")],
    )

    if args.merge:
        merge_outputs()
        return

    laps = pd.read_parquet(DATA_PROCESSED / "laps.parquet")
    stages = tuple(args.stages)

    specs = experiment_specs()
    if args.specs:
        specs = [s for s in specs if s.name in set(args.specs)]
    if args.quick:
        for spec in specs:
            spec.seeds = (0,)

    runs = run_matrix(laps, stages, specs)
    runs.to_csv(METRICS / f"runs{args.suffix}.csv", index=False)

    summary = summarise(runs)
    summary.to_csv(METRICS / f"summary{args.suffix}.csv", index=False)

    base = baselines(laps, stages)
    base.to_csv(METRICS / f"baselines{args.suffix}.csv", index=False)

    meta = {
        "stages": list(stages),
        "specs": [s.name for s in specs],
        "n_runs": int(len(runs)),
        "train_season": int(laps.loc[laps.split == "train", "season"].iloc[0]),
        "test_season": int(laps.loc[laps.split == "test", "season"].iloc[0]),
        "n_train_laps": int(len(laps[laps.split == "train"])),
        "n_test_races": int(laps.loc[laps.split == "test", "session_key"].nunique()),
    }
    (METRICS / f"experiment_meta{args.suffix}.json").write_text(json.dumps(meta, indent=2))
    log.info("done: %d runs written to %s", len(runs), METRICS)


if __name__ == "__main__":
    main()
