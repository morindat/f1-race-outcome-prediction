"""Figures and result tables generated from the experiment outputs.

Usage:
    python -m f1seq.plots
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATA_PROCESSED, FIGURES, METRICS, STAGES

log = logging.getLogger("plots")

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.autolayout": True,
    }
)

COLORS = {
    "main_gru": "#c8102e",
    "arch_lstm": "#1f4e79",
    "arch_transformer": "#2e8b57",
    "arch_mlp_snapshot": "#7a5195",
    "seq_5": "#8c8c8c",
    "seq_15": "#d98c00",
    "seq_40": "#5b8ff9",
    "no_tyre_pit": "#b07aa1",
    "current_order": "#444444",
    "grid": "#888888",
    "current_leader": "#444444",
    "uniform": "#aaaaaa",
}

LABELS = {
    "main_gru": "GRU (main)",
    "arch_lstm": "LSTM",
    "arch_transformer": "Transformer",
    "arch_mlp_snapshot": "MLP snapshot (no sequence)",
    "seq_5": "last 5 laps",
    "seq_15": "last 15 laps",
    "seq_40": "last 40 laps",
    "no_tyre_pit": "no tyre/pit features",
    "current_order": "current order",
    "grid": "grid order",
    "current_leader": "current leader",
    "uniform": "uniform",
}


def _load():
    runs = pd.read_csv(METRICS / "runs.csv")
    summary = pd.read_csv(METRICS / "summary.csv")
    baselines = pd.read_csv(METRICS / "baselines.csv")
    return runs, summary, baselines


def _mean_std(summary: pd.DataFrame, spec: str, metric: str, task: str):
    sub = summary[(summary["spec"] == spec) & (summary["task"] == task)].sort_values("stage")
    return (
        sub["stage"].to_numpy(),
        sub[f"{metric}_mean"].to_numpy(),
        sub[f"{metric}_std"].fillna(0).to_numpy(),
    )


def stage_curves(summary: pd.DataFrame, baselines: pd.DataFrame) -> None:
    base = baselines[baselines["split"] == "test"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7))

    panels = [
        ("mae", "rank", "MAE (positions)", axes[0, 0]),
        ("spearman_mean", "rank", "Spearman rank correlation (per race)", axes[0, 1]),
        ("winner_logloss", "winner", "Winner log loss", axes[1, 0]),
        ("winner_accuracy", "winner", "Winner accuracy", axes[1, 1]),
    ]

    for metric, task, ylabel, ax in panels:
        col = "test_mae" if metric == "mae" else f"test_{metric}"
        x, mu, sd = _mean_std(summary, "main_gru", col, task)
        ax.errorbar(x * 100, mu, yerr=sd, marker="o", capsize=3, color=COLORS["main_gru"],
                    label=LABELS["main_gru"], lw=1.8)

        if task == "rank":
            for name in ("current_order", "grid"):
                sub = base[base["baseline"] == name].sort_values("stage")
                ax.plot(sub["stage"] * 100, sub[f"rank_{metric}"], ls="--", marker="s", ms=3,
                        color=COLORS[name], label=LABELS[name])
        else:
            for name in ("current_leader", "uniform"):
                sub = base[base["baseline"] == name].sort_values("stage")
                ax.plot(sub["stage"] * 100, sub[metric], ls="--", marker="s", ms=3,
                        color=COLORS[name], label=LABELS[name])

        ax.set_xlabel("Race progress at prediction time (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([s * 100 for s in STAGES])
        if metric == "winner_accuracy":
            ax.set_ylim(0, 1.02)

    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[1, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Performance versus race progress (2024 test races)", y=1.02)
    fig.savefig(FIGURES / "stage_curves.png", bbox_inches="tight")
    plt.close(fig)


def _compare(summary, specs, metric, task, ylabel, title, filename, baseline_key=None, baselines=None):
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for spec in specs:
        col = f"test_{metric}"
        x, mu, sd = _mean_std(summary, spec, col, task)
        ax.plot(x * 100, mu, marker="o", color=COLORS.get(spec), label=LABELS.get(spec, spec), lw=1.7)
        ax.fill_between(x * 100, mu - sd, mu + sd, color=COLORS.get(spec), alpha=0.12)
    if baseline_key is not None and baselines is not None:
        sub = baselines[
            (baselines["split"] == "test") & (baselines["baseline"] == "current_order")
        ].sort_values("stage")
        ax.plot(sub["stage"] * 100, sub[baseline_key], ls="--", color="#444444", label="current order")
    ax.set_xlabel("Race progress at prediction time (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([s * 100 for s in STAGES])
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.figure.savefig(FIGURES / filename, bbox_inches="tight")
    plt.close(fig)


def architecture_comparison(summary, baselines) -> None:
    specs = ["main_gru", "arch_lstm", "arch_transformer", "arch_mlp_snapshot"]
    _compare(summary, specs, "mae", "rank", "MAE (positions)",
             "Architecture comparison: final position error", "arch_mae.png", "rank_mae", baselines)
    _compare(summary, specs, "winner_logloss", "winner", "Winner log loss",
             "Architecture comparison: winner log loss", "arch_logloss.png")


def sequence_length_ablation(summary, baselines) -> None:
    specs = ["main_gru", "seq_40", "seq_15", "seq_5"]
    _compare(summary, specs, "mae", "rank", "MAE (positions)",
             "Sequence length ablation (main = all laps)", "seq_len_mae.png", "rank_mae", baselines)
    _compare(summary, specs, "winner_logloss", "winner", "Winner log loss",
             "Sequence length ablation: winner log loss", "seq_len_logloss.png")


def tyre_ablation(summary, baselines) -> None:
    specs = ["main_gru", "no_tyre_pit"]
    _compare(summary, specs, "mae", "rank", "MAE (positions)",
             "Tyre/pit feature ablation", "tyre_mae.png", "rank_mae", baselines)
    _compare(summary, specs, "winner_logloss", "winner", "Winner log loss",
             "Tyre/pit feature ablation: winner log loss", "tyre_logloss.png")


def learning_curve() -> None:
    path = METRICS / "history_main_gru_rank_seed0.csv"
    if not path.exists():
        return
    hist = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(hist["epoch"], hist["train_loss"], label="train loss", color="#c8102e")
    ax.plot(hist["epoch"], hist["val_loss"], label="validation loss", color="#1f4e79")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (rank + 0.3 × winner)")
    ax2 = ax.twinx()
    ax2.plot(hist["epoch"], hist["val_mae"], ls="--", color="#2e8b57", label="validation MAE")
    ax2.set_ylabel("Validation MAE (positions)")
    ax2.grid(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper right")
    ax.set_title("Learning curve, GRU trained on all stages (seed 0)")
    fig.savefig(FIGURES / "learning_curve.png", bbox_inches="tight")
    plt.close(fig)


def _main_predictions(stage: float, task: str = "rank", seed: int = 0) -> pd.DataFrame:
    return pd.read_parquet(
        METRICS.parent / "predictions" / f"main_gru_{task}_seed{seed}_s{stage:.2f}_test.parquet"
    )


def error_analysis(stage: float = 0.75) -> None:
    pred = _main_predictions(stage, "rank")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))

    ax = axes[0]
    jitter = np.random.default_rng(0).normal(0, 0.12, len(pred))
    fin = pred[pred["dnf"] == False]
    dnf = pred[pred["dnf"] == True]
    ax.scatter(fin["final_pos"] + jitter[: len(fin)], fin["pred_rank"] + jitter[: len(fin)],
               s=16, alpha=0.55, color="#c8102e", edgecolors="none", label="classified finisher")
    ax.scatter(dnf["final_pos"] + 0.05, dnf["pred_rank"] + 0.05, s=28, alpha=0.9,
               color="#1f4e79", marker="x", label="retired")
    ax.legend(fontsize=8, loc="upper left")
    lim = [0.5, pred["final_pos"].max() + 0.5]
    ax.plot(lim, lim, color="#444444", lw=1, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Actual final position")
    ax.set_ylabel("Predicted final position")
    ax.set_title(f"Predicted vs actual at {int(stage * 100)}% distance")

    ax = axes[1]
    pred = pred.copy()
    pred["abs_err"] = (pred["pred_rank"] - pred["final_pos"]).abs()
    bins = [0, 3, 6, 10, 15, 20]
    labels = ["1-3", "4-6", "7-10", "11-15", "16-20"]
    pred["pos_bin"] = pd.cut(pred["cur_pos"], bins=bins, labels=labels, include_lowest=True)
    grouped = pred.groupby("pos_bin", observed=True)["abs_err"].agg(["mean", "std", "size"])
    sem = grouped["std"] / np.sqrt(grouped["size"])
    ax.bar(range(len(grouped)), grouped["mean"], yerr=sem, capsize=3,
           color="#1f4e79", alpha=0.85)
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels(grouped.index)
    ax.set_xlabel("Position at prediction time")
    ax.set_ylabel("Mean absolute error")
    ax.set_title("Where the model struggles")
    fig.savefig(FIGURES / "error_analysis.png", bbox_inches="tight")
    plt.close(fig)


def calibration_plot() -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    bins = np.linspace(0, 1, 11)
    for stage, color in zip(STAGES, ["#c8102e", "#d98c00", "#2e8b57", "#1f4e79"]):
        pred = _main_predictions(stage, "winner")
        df = pred.copy()
        df["bin"] = pd.cut(df["pred_win_prob"], bins=bins, include_lowest=True)
        g = df.groupby("bin", observed=True).agg(
            p=("pred_win_prob", "mean"), y=("is_winner", "mean"), n=("is_winner", "size")
        )
        g = g[g["n"] >= 5]
        ax.plot(g["p"], g["y"], marker="o", ms=3, color=color, label=f"{int(stage * 100)}%")
    ax.plot([0, 1], [0, 1], ls="--", color="#444444", lw=1)
    ax.set_xlabel("Predicted winner probability (bin mean)")
    ax.set_ylabel("Observed win frequency")
    ax.set_title("Winner-probability calibration (test)")
    ax.legend(fontsize=8)
    fig.savefig(FIGURES / "calibration.png", bbox_inches="tight")
    plt.close(fig)


def winner_example(stage: float = 0.75) -> None:
    pred = _main_predictions(stage, "winner")
    races = pred.groupby("session_key").apply(
        lambda d: int(
            d.loc[d["pred_win_prob"].idxmax(), "driver_number"]
            == d.loc[d["is_winner"] == 1, "driver_number"].iloc[0]
        ),
        include_groups=False,
    )
    key = int(races[races == 1].index[0]) if (races == 1).any() else int(races.index[0])
    sub = pred[pred["session_key"] == key].sort_values("pred_win_prob", ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    colors = ["#c8102e" if w == 1 else "#9aa5b1" for w in sub["is_winner"]]
    ax.barh(sub["driver"][::-1], sub["pred_win_prob"][::-1], color=colors[::-1])
    ax.set_xlabel("Predicted winner probability")
    title_race = sub["country"].iloc[0]
    title_year = int(sub["season"].iloc[0])
    ax.set_title(
        f"{title_year} {title_race}: winner probabilities at {int(stage * 100)}% (red = actual winner)"
    )
    fig.savefig(FIGURES / "winner_example.png", bbox_inches="tight")
    plt.close(fig)


def ensemble_figure() -> None:
    path = METRICS / "ensemble.csv"
    if not path.exists():
        return
    ens = pd.read_csv(path)
    base = pd.read_csv(METRICS / "baselines.csv")
    base = base[base["split"] == "test"]
    rank = ens[ens["task"] == "rank"].sort_values("stage")
    win = ens[ens["task"] == "winner"].sort_values("stage")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    cur = base[base["baseline"] == "current_order"].sort_values("stage")
    ax.plot(cur["stage"] * 100, cur["rank_mae"], ls="--", color="#444444", label="current order")
    ax.plot(rank["stage"] * 100, rank["raw_mae"], marker="o", color="#c8102e", label="GRU ensemble")
    ax.plot(rank["stage"] * 100, rank["calibrated_mae"], marker="s", color="#1f4e79",
            label="ensemble + shrinkage")
    for _, row in rank.iterrows():
        ax.annotate(f"alpha={row['alpha']:.2f}",
                    (row["stage"] * 100, row["calibrated_mae"]),
                    textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7)
    ax.set_xlabel("Race progress at prediction time (%)")
    ax.set_ylabel("MAE (positions)")
    ax.set_xticks([s * 100 for s in STAGES])
    ax.set_title("Rank: seed ensemble and validation-tuned shrinkage")
    ax.legend(fontsize=8)

    ax = axes[1]
    lead = base[base["baseline"] == "current_leader"].sort_values("stage")
    ax.plot(lead["stage"] * 100, lead["winner_logloss"], ls="--", color="#444444",
            label="current leader (0.95 smoothed)")
    ax.plot(win["stage"] * 100, win["winner_logloss"], marker="o", color="#c8102e",
            label="GRU ensemble")
    ax.set_xlabel("Race progress at prediction time (%)")
    ax.set_ylabel("Winner log loss")
    ax.set_xticks([s * 100 for s in STAGES])
    ax.set_title("Winner: seed ensemble")
    ax.legend(fontsize=8)
    fig.savefig(FIGURES / "ensemble.png", bbox_inches="tight")
    plt.close(fig)


def tables(runs: pd.DataFrame, summary: pd.DataFrame, baselines: pd.DataFrame) -> None:
    lines = ["# Result tables (auto-generated)", ""]
    base = baselines[baselines["split"] == "test"]

    lines += [
        "## Main GRU vs baselines (2024 test)",
        "",
        "| Stage | Model MAE | Current-order MAE | Grid MAE | Model rho | Current-order rho | Model logloss | Leader logloss | Model acc | Leader acc |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for stage in STAGES:
        r = summary[(summary["spec"] == "main_gru") & (summary["task"] == "rank") & (summary["stage"] == stage)].iloc[0]
        w = summary[(summary["spec"] == "main_gru") & (summary["task"] == "winner") & (summary["stage"] == stage)].iloc[0]
        cur = base[(base["baseline"] == "current_order") & (base["stage"] == stage)].iloc[0]
        grid = base[(base["baseline"] == "grid") & (base["stage"] == stage)].iloc[0]
        lead = base[(base["baseline"] == "current_leader") & (base["stage"] == stage)].iloc[0]
        lines.append(
            "| {:.0%} | {:.2f} ± {:.2f} | {:.2f} | {:.2f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.2f} | {:.2f} |".format(
                stage, r["test_mae_mean"], r["test_mae_std"], cur["rank_mae"], grid["rank_mae"],
                r["test_spearman_mean_mean"], cur["rank_spearman_mean"],
                w["test_winner_logloss_mean"], lead["winner_logloss"],
                w["test_winner_accuracy_mean"], lead["winner_accuracy"],
            )
        )
    lines.append("")

    def cell(spec: str, stage: float) -> str:
        r = summary[(summary["spec"] == spec) & (summary["task"] == "rank") & (summary["stage"] == stage)].iloc[0]
        w = summary[(summary["spec"] == spec) & (summary["task"] == "winner") & (summary["stage"] == stage)].iloc[0]
        return f"{r['test_mae_mean']:.2f} / {w['test_winner_logloss_mean']:.3f}"

    lines += [
        "## Architecture comparison (test MAE / winner log loss)",
        "",
        "| Stage | GRU | LSTM | Transformer | MLP snapshot |",
        "|---|---|---|---|---|",
    ]
    for stage in STAGES:
        cells = [cell(s, stage) for s in ("main_gru", "arch_lstm", "arch_transformer", "arch_mlp_snapshot")]
        lines.append(f"| {stage:.0%} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += [
        "## Sequence length and tyre/pit ablation (test MAE / winner log loss)",
        "",
        "| Stage | all laps | last 40 | last 15 | last 5 | no tyre/pit |",
        "|---|---|---|---|---|---|",
    ]
    for stage in STAGES:
        cells = [cell(s, stage) for s in ("main_gru", "seq_40", "seq_15", "seq_5", "no_tyre_pit")]
        lines.append(f"| {stage:.0%} | " + " | ".join(cells) + " |")
    lines.append("")

    ens_path = METRICS / "ensemble.csv"
    if ens_path.exists():
        ens = pd.read_csv(ens_path)
        rank = ens[ens["task"] == "rank"].set_index("stage")
        win = ens[ens["task"] == "winner"].set_index("stage")
        lines += [
            "## Seed ensemble with validation-tuned shrinkage",
            "",
            "| Stage | alpha | Raw ensemble MAE | Calibrated MAE | Current-order MAE | Ensemble logloss | Leader logloss | Ensemble acc | Leader acc |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for stage in STAGES:
            cur = base[(base["baseline"] == "current_order") & (base["stage"] == stage)].iloc[0]
            lead = base[(base["baseline"] == "current_leader") & (base["stage"] == stage)].iloc[0]
            r = rank.loc[stage]
            w = win.loc[stage]
            lines.append(
                "| {:.0%} | {:.2f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
                    stage, r["alpha"], r["raw_mae"], r["calibrated_mae"], cur["rank_mae"],
                    w["winner_logloss"], lead["winner_logloss"],
                    w["winner_accuracy"], lead["winner_accuracy"],
                )
            )
        lines.append("")

    (METRICS / "tables.md").write_text("\n".join(lines))
    log.info("tables written to %s", METRICS / "tables.md")


def data_overview() -> None:
    laps = pd.read_parquet(DATA_PROCESSED / "laps.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    ax = axes[0]
    comps = ["SOFT", "MEDIUM", "HARD"]
    masks = {"SOFT": "compound_soft", "MEDIUM": "compound_medium", "HARD": "compound_hard"}
    clean = (laps["is_pit_in"] == 0) & (laps["is_pit_out"] == 0)
    sample_race = laps[(laps["session_key"] == 9472) & clean]  # 2024 Bahrain
    for comp, color in zip(comps, ["#c8102e", "#d98c00", "#1f4e79"]):
        sub = sample_race[sample_race[masks[comp]] == 1]
        ax.scatter(sub["tyre_age"], sub["lap_delta_field"].clip(-6, 6), s=8, alpha=0.45,
                   color=color, edgecolors="none", label=comp)
    ax.axhline(0, color="#444444", lw=0.8, ls="--")
    ax.set_xlabel("Tyre age (laps)")
    ax.set_ylabel("Lap time relative to field median (s)")
    ax.set_title("2024 Bahrain: clean-lap pace vs tyre age")
    ax.legend(fontsize=8, title="compound", title_fontsize=8)
    ax = axes[1]
    sample = laps.drop_duplicates(["session_key", "driver_number"])
    jitter = np.random.default_rng(0).normal(0, 0.15, len(sample))
    ax.scatter(sample["grid"] + jitter, sample["final_pos"] + jitter, s=10, alpha=0.35,
               color="#c8102e", edgecolors="none")
    lim = [0, 21]
    ax.plot(lim, lim, ls="--", color="#444444", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Starting grid position")
    ax.set_ylabel("Final position")
    ax.set_title("Grid vs finish (one point per driver-race)")
    fig.savefig(FIGURES /"data_overview.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    runs, summary, baselines = _load()
    data_overview()
    stage_curves(summary, baselines)
    ensemble_figure()
    architecture_comparison(summary, baselines)
    sequence_length_ablation(summary, baselines)
    tyre_ablation(summary, baselines)
    learning_curve()
    error_analysis()
    calibration_plot()
    winner_example()
    tables(runs, summary, baselines)
    log.info("figures written to %s", FIGURES)


if __name__ == "__main__":
    main()
