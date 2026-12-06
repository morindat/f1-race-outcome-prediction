"""Evaluation metrics for rank and winner prediction."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def _groups(race_idx: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(race_idx, kind="stable")
    sorted_idx = race_idx[order]
    boundaries = np.flatnonzero(np.diff(sorted_idx)) + 1
    return np.split(order, boundaries)


def rank_metrics(pred: np.ndarray, true: np.ndarray, race_idx: np.ndarray) -> dict:
    """MAE plus per-race Spearman correlation.

    Spearman is computed inside each race (ranking drivers against each other),
    then averaged across races; this is the quantity the assignment asks for.
    """
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    mae = float(np.mean(np.abs(pred - true)))

    rhos = []
    for idx in _groups(np.asarray(race_idx)):
        if len(idx) < 3:
            continue
        rho = spearmanr(pred[idx], true[idx]).statistic
        if not np.isnan(rho):
            rhos.append(float(rho))

    # Overall pooled correlation, ignoring race boundaries (reference only).
    pooled = spearmanr(pred, true).statistic
    return {
        "mae": mae,
        "spearman_mean": float(np.mean(rhos)) if rhos else float("nan"),
        "spearman_std": float(np.std(rhos)) if rhos else float("nan"),
        "spearman_races": len(rhos),
        "spearman_pooled": float(pooled) if not np.isnan(pooled) else float("nan"),
        "rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
        "n": int(len(pred)),
    }


def winner_metrics(prob: np.ndarray, winner: np.ndarray, race_idx: np.ndarray) -> dict:
    """Race-level accuracy, top-3 accuracy, log loss and Brier score."""
    prob = np.asarray(prob, dtype=float)
    winner = np.asarray(winner, dtype=float)
    race_idx = np.asarray(race_idx)

    acc, top3, losses, briers = [], [], [], []
    for idx in _groups(race_idx):
        p = prob[idx]
        y = winner[idx]
        assert y.sum() == 1, "every race needs exactly one winner"
        win_p = float(p[y == 1][0])
        acc.append(float(np.argmax(p) == np.argmax(y)))
        top3.append(float(np.argmax(y) in np.argsort(-p)[:3]))
        losses.append(-np.log(max(win_p, 1e-12)))
        briers.append(float(np.sum((p - y) ** 2)))

    return {
        "winner_accuracy": float(np.mean(acc)),
        "winner_top3_accuracy": float(np.mean(top3)),
        "winner_logloss": float(np.mean(losses)),
        "winner_brier": float(np.mean(briers)),
        "n_races": int(len(acc)),
    }


def current_leader_baseline(
    meta, smoothing: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Winner probabilities for the "current order" baseline.

    The car leading at the cutoff receives ``1 - smoothing`` of the mass and the
    rest is spread uniformly.  Without smoothing the log loss would be infinite
    whenever the leader does not win.
    """
    prob = np.zeros(len(meta), dtype=float)
    for idx in _groups(meta["race_pos"].to_numpy()):
        sub = meta.iloc[idx]
        leader = idx[int(np.argmin(sub["cur_pos"].to_numpy()))]
        prob[idx] = smoothing / max(len(idx) - 1, 1)
        prob[leader] = 1.0 - smoothing
    return prob, meta["is_winner"].to_numpy(dtype=float)
