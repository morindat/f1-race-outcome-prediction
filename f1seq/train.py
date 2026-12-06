"""Training and inference for the shared-encoder rank/winner model."""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn.functional as F

from .config import TrainConfig
from .features import Encoders, build_stage_dataset
from .metrics import rank_metrics, winner_metrics
from .models import RaceOutcomeModel, listwise_winner_loss, race_softmax


def seed_everything(seed: int) -> None:
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def _tensors(data: dict, device: str) -> dict:
    keys = [
        "X", "mask", "static", "driver_idx", "team_idx",
        "y_rank_z", "y_win", "race_idx", "y_rank",
        "prior_rank_z", "prior_win",
    ]
    out = {k: torch.as_tensor(data[k], device=device) for k in keys}
    out["race_idx"] = out["race_idx"].long()
    out["driver_idx"] = out["driver_idx"].long()
    out["team_idx"] = out["team_idx"].long()
    return out


def _loss(model, batch, cfg: TrainConfig) -> torch.Tensor:
    rank_z, win_logits = model(
        batch["X"], batch["mask"], batch["static"], batch["driver_idx"], batch["team_idx"],
        batch["prior_rank_z"], batch["prior_win"],
    )
    rank_loss = F.smooth_l1_loss(rank_z, batch["y_rank_z"])
    win_loss = listwise_winner_loss(win_logits, batch["race_idx"], batch["y_win"])
    if cfg.task == "rank":
        return rank_loss
    if cfg.task == "winner":
        return win_loss
    return rank_loss + cfg.win_loss_weight * win_loss


@torch.no_grad()
def predict(model: RaceOutcomeModel, data: dict, encoders: Encoders, device: str) -> dict:
    model.eval()
    batch = _tensors(data, device)
    rank_z, win_logits = model(
        batch["X"], batch["mask"], batch["static"], batch["driver_idx"], batch["team_idx"],
        batch["prior_rank_z"], batch["prior_win"],
    )
    rank = (rank_z.cpu().numpy() * encoders.target_std) + encoders.target_mean
    prob = race_softmax(win_logits, batch["race_idx"]).cpu().numpy()
    return {
        "rank_pred": rank,
        "win_prob": prob,
        "meta": data["meta"],
        "rank": rank_metrics(rank, data["y_rank"], data["race_idx"]),
        "winner": winner_metrics(prob, data["y_win"], data["race_idx"]),
    }


def train_model(
    train_data: dict,
    val_data: dict,
    encoders: Encoders,
    cfg: TrainConfig,
    device: str = "cpu",
) -> tuple[RaceOutcomeModel, list[dict], int]:
    """Train one model and restore the best validation checkpoint.

    The validation objective is the same multi-task loss used for training, so
    both heads are selected jointly.
    """
    seed_everything(cfg.seed)
    train_b = _tensors(train_data, device)
    val_b = _tensors(val_data, device)

    model = RaceOutcomeModel(
        n_lap_features=train_data["X"].shape[-1],
        n_static=train_data["static"].shape[-1],
        n_drivers=encoders.n_drivers,
        n_teams=encoders.n_teams,
        arch=cfg.arch,
        hidden=cfg.hidden,
        layers=cfg.layers,
        dropout=cfg.dropout,
        head_hidden=cfg.head_hidden,
        driver_emb_dim=cfg.driver_emb_dim,
        team_emb_dim=cfg.team_emb_dim,
        win_prior_init=cfg.win_prior_init,
        max_seq_len=cfg.max_seq_len,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs)

    n = len(train_data["X"])
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history: list[dict] = []
    bad_epochs = 0

    def metric_for(model, batch) -> tuple[float, float, float, float]:
        """Return (selection metric, val loss, MAE, log loss)."""
        model.eval()
        with torch.no_grad():
            val_loss = float(_loss(model, batch, cfg))
            rank_z, win_logits = model(
                batch["X"], batch["mask"], batch["static"], batch["driver_idx"], batch["team_idx"],
                batch["prior_rank_z"], batch["prior_win"],
            )
            mae = float(
                torch.mean(
                    torch.abs(rank_z * encoders.target_std + encoders.target_mean - batch["y_rank"])
                )
            )
            logloss = float(listwise_winner_loss(win_logits, batch["race_idx"], batch["y_win"]))
        selected = {"rank": mae, "winner": logloss, "both": val_loss}[cfg.task]
        return selected, val_loss, mae, logloss

    # The untrained model already embodies the current-order prior; treat it as
    # a candidate checkpoint so training can never make the selected model worse
    # than that baseline on the validation split.
    best_loss, _, _, _ = metric_for(model, val_b)

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            batch = {k: v[idx] for k, v in train_b.items()}
            opt.zero_grad()
            loss = _loss(model, batch, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += float(loss.detach()) * len(idx)
        scheduler.step()

        metric, val_loss, val_mae, val_logloss = metric_for(model, val_b)

        history.append(
            {
                "epoch": epoch,
                "train_loss": total / n,
                "val_loss": val_loss,
                "val_mae": val_mae,
                "val_logloss": val_logloss,
            }
        )
        if metric < best_loss - 1e-5:
            best_loss, best_epoch, bad_epochs = metric, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_epoch


def run_once(
    laps,
    stage: float,
    cfg: TrainConfig,
    *,
    seq_len: int | None = None,
    split_train: str = "train",
    split_val: str = "val",
    splits_eval: tuple[str, ...] = ("val", "test"),
) -> dict:
    """Fit encoders on the training split and train/evaluate one model."""
    train_laps = laps[laps["split"] == split_train]
    encoders = Encoders.fit(train_laps, use_tyre_pit=cfg.use_tyre_pit)

    max_len = cfg.max_seq_len
    data = {
        split: build_stage_dataset(
            laps, stage, encoders, cfg, seq_len=seq_len, split=split, max_seq_len=max_len
        )
        for split in {split_train, split_val, *splits_eval}
    }

    model, history, best_epoch = train_model(
        data[split_train], data[split_val], encoders, cfg
    )

    results = {}
    for split in splits_eval:
        pred = predict(model, data[split], encoders, "cpu")
        results[split] = {
            "rank": pred["rank"],
            "winner": pred["winner"],
            "rank_pred": pred["rank_pred"],
            "win_prob": pred["win_prob"],
            "meta": pred["meta"],
        }
    return {
        "model": model,
        "encoders": encoders,
        "history": history,
        "best_epoch": best_epoch,
        "results": results,
        "data": data,
    }


def run_multistage(
    laps,
    cfg: TrainConfig,
    *,
    train_stages: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75),
    eval_stages: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75),
    seq_len: int | None = None,
    splits_eval: tuple[str, ...] = ("val", "test"),
) -> dict:
    """Train once on several race-progress cutoffs and evaluate at each stage.

    Conditioning on the stage fractions lets one model serve every prediction
    horizon, which is how a real in-race system would be deployed, and gives the
    encoder four times more training sequences than a stage-specific model.
    """
    from .features import concat_datasets

    train_laps = laps[laps["split"] == "train"]
    encoders = Encoders.fit(train_laps, use_tyre_pit=cfg.use_tyre_pit)

    def stack(split: str) -> dict:
        return concat_datasets(
            [
                build_stage_dataset(
                    laps, stage, encoders, cfg, seq_len=seq_len, split=split,
                    max_seq_len=cfg.max_seq_len,
                )
                for stage in train_stages
            ]
        )

    train_data = stack("train")
    val_data = stack("val")
    model, history, best_epoch = train_model(train_data, val_data, encoders, cfg)

    results: dict[str, dict[float, dict]] = {}
    for split in splits_eval:
        results[split] = {}
        for stage in eval_stages:
            data = build_stage_dataset(
                laps, stage, encoders, cfg, seq_len=seq_len, split=split,
                max_seq_len=cfg.max_seq_len,
            )
            pred = predict(model, data, encoders, "cpu")
            results[split][stage] = {
                "rank": pred["rank"],
                "winner": pred["winner"],
                "rank_pred": pred["rank_pred"],
                "win_prob": pred["win_prob"],
                "meta": pred["meta"],
            }
    return {
        "model": model,
        "encoders": encoders,
        "history": history,
        "best_epoch": best_epoch,
        "results": results,
        "data": {"train": train_data, "val": val_data},
    }
