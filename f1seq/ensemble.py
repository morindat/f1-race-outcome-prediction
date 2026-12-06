"""Seed ensembling and validation-tuned shrinkage for the main GRU.

For each stage we

1. average the per-seed predictions of the main GRU (rank and winner),
2. tune a single shrinkage weight ``alpha`` on the **validation** split so that
   the rank prediction is ``alpha * current_position + (1 - alpha) * model``,
3. apply the chosen ``alpha`` unchanged to the test split.

Late in a race the optimal correction is small; early in a race the model adds
more.  The weight is fitted on validation only, so no test information is used.

Outputs
-------
outputs/metrics/ensemble.csv
outputs/predictions/main_gru_{task}_ensemble_s{stage}_test.parquet
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import DATA_PROCESSED, METRICS, MODELS, STAGES
from .features import build_stage_dataset
from .metrics import rank_metrics, winner_metrics
from .predict import load_bundle
from .train import predict

log = logging.getLogger("ensemble")

PREDICTIONS = METRICS.parent / "predictions"


def _collect(task: str, seeds: tuple[int, ...], laps: pd.DataFrame, splits: tuple[str, ...]):
    """Return {split: {stage: [predictions per seed]}} for the main GRU."""
    out = {split: {stage: [] for stage in STAGES} for split in splits}
    metas = {split: {} for split in splits}
    for seed in seeds:
        model, encoders, cfg, _ = load_bundle(
            MODELS / f"main_gru_{task}_seed{seed}.pt", laps
        )
        for split in splits:
            for stage in STAGES:
                data = build_stage_dataset(laps, stage, encoders, cfg, split=split)
                res = predict(model, data, encoders, "cpu")
                out[split][stage].append(res)
                metas[split][stage] = res["meta"]
    return out, metas


def _tune_alpha(val_preds: list[dict], alpha_grid: np.ndarray) -> tuple[float, pd.Series]:
    meta = val_preds[0]["meta"]
    model_rank = np.mean([p["rank_pred"] for p in val_preds], axis=0)
    prior = meta["cur_pos"].to_numpy(dtype=float)
    scores = []
    for alpha in alpha_grid:
        blended = alpha * prior + (1.0 - alpha) * model_rank
        m = rank_metrics(blended, meta["final_pos"].to_numpy(), meta["race_pos"].to_numpy())
        scores.append(m["mae"])
    best = int(np.argmin(scores))
    return float(alpha_grid[best]), pd.Series(scores, index=alpha_grid)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    laps = pd.read_parquet(DATA_PROCESSED / "laps.parquet")
    seeds = (0, 1, 2, 3, 4)
    alpha_grid = np.round(np.arange(0.0, 1.0001, 0.05), 2)

    rows = []
    rank_val, rank_meta = _collect("rank", seeds, laps, ("val", "test"))
    for stage in STAGES:
        alpha, curve = _tune_alpha(rank_val["val"][stage], alpha_grid)
        meta = rank_meta["test"][stage]
        model_rank = np.mean([p["rank_pred"] for p in rank_val["test"][stage]], axis=0)
        prior = meta["cur_pos"].to_numpy(dtype=float)
        raw = rank_metrics(model_rank, meta["final_pos"].to_numpy(), meta["race_pos"].to_numpy())
        blended = alpha * prior + (1.0 - alpha) * model_rank
        cal = rank_metrics(blended, meta["final_pos"].to_numpy(), meta["race_pos"].to_numpy())

        frame = meta.copy()
        frame["pred_rank"] = blended
        frame["pred_rank_raw"] = model_rank
        frame["alpha"] = alpha
        frame.to_parquet(PREDICTIONS / f"main_gru_rank_ensemble_s{stage:.2f}_test.parquet", index=False)

        rows.append(
            {
                "task": "rank",
                "stage": stage,
                "alpha": alpha,
                "raw_mae": raw["mae"],
                "raw_spearman": raw["spearman_mean"],
                "calibrated_mae": cal["mae"],
                "calibrated_spearman": cal["spearman_mean"],
                "val_mae_at_alpha": float(curve.loc[alpha]),
            }
        )
        log.info(
            "rank  stage=%.2f alpha=%.2f | raw MAE %.3f -> calibrated %.3f | rho %.3f",
            stage, alpha, raw["mae"], cal["mae"], cal["spearman_mean"],
        )

    win_val, win_meta = _collect("winner", seeds, laps, ("val", "test"))
    for stage in STAGES:
        meta = win_meta["test"][stage]
        prob = np.mean([p["win_prob"] for p in win_val["test"][stage]], axis=0)
        w = winner_metrics(prob, meta["is_winner"].to_numpy(), meta["race_pos"].to_numpy())
        frame = meta.copy()
        frame["pred_win_prob"] = prob
        frame.to_parquet(PREDICTIONS / f"main_gru_winner_ensemble_s{stage:.2f}_test.parquet", index=False)
        rows.append(
            {
                "task": "winner",
                "stage": stage,
                "alpha": np.nan,
                "raw_mae": np.nan,
                "raw_spearman": np.nan,
                "calibrated_mae": np.nan,
                "calibrated_spearman": np.nan,
                "winner_logloss": w["winner_logloss"],
                "winner_accuracy": w["winner_accuracy"],
                "winner_top3_accuracy": w["winner_top3_accuracy"],
            }
        )
        log.info(
            "winner stage=%.2f | logloss %.3f acc %.3f",
            stage, w["winner_logloss"], w["winner_accuracy"],
        )

    out = pd.DataFrame(rows)
    out.to_csv(METRICS / "ensemble.csv", index=False)
    log.info("written %s", METRICS / "ensemble.csv")


if __name__ == "__main__":
    main()
