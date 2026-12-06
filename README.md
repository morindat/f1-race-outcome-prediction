# Formula 1 Race Outcome Prediction with Sequential Models

Final project (Option 1). A GRU/LSTM/Transformer encoder reads a driver's lap
sequence up to a race-progress cutoff and predicts

* the **final classification position** (rank regression: MAE, Spearman), and
* the **race winner** as a probability distribution over the drivers
  (race-level accuracy, log loss).

Predictions are evaluated at 10 %, 25 %, 50 % and 75 % of the scheduled race
distance, against a current-order / current-leader baseline.

---

## 1. Data: what was actually available

The assignment specifies FastF1 (2022–2024). While building this project, F1's
live-timing archive began rejecting unauthenticated requests:

```
$ curl -sI https://livetiming.formula1.com/static/2024/Index.json
HTTP/2 401
```

This is an upstream policy change ([FastF1 issue #978](https://github.com/theOehrly/Fast-F1/issues/978),
October 2026): FastF1 can now only download laps with an F1 TV account
(`F1_USERNAME` / `F1_PASSWORD`). The community mirror has no 2022–2024
archives, so `session.laps` is empty for every race without credentials.

**Chosen fallback.** [OpenF1](https://openf1.org) exposes the same timing feed
as a free REST API and provides every feature the assignment lists: lap and
sector times, per-lap position, tyre compound and stint, tyre age, pit stops
and session results. OpenF1 coverage starts in 2023.

| Item | Value |
|---|---|
| Source | OpenF1 `/laps`, `/position`, `/stints`, `/pit`, `/session_result`, `/drivers` |
| Seasons | 2023 and 2024 (all 46 races, sprints excluded) |
| Grid positions | Jolpica (Ergast successor) race results, matched by date |
| Raw driver-laps | 51,108 |
| Clean driver-laps | 50,773 (335 dropped: null timing / out-of-range lap times / duplicate rows) |
| Position samples | 22,892 |
| Pit stops | 1,518 |
| Stints | 2,659 |
| Retirements (driver-laps) | 2,911 |
| Missing stints / compounds | 0 |
| Missing grid positions | 0 |

Because 2022 is not available from OpenF1, the prescribed split is adapted:

| Split | Races | Purpose |
|---|---|---|
| Train | 2023, 22 races | fit scalers, embeddings, model |
| Validation | 2024 rounds 1–12 | early stopping / checkpoint selection |
| Test | 2024 rounds 13–24 | all reported metrics |

This deviation is stated again in the report. Everything else follows the
assignment: features are computed causally, preprocessing is fitted on training
data only, and official results are used only as labels.

---

## 2. Repository layout

```
f1seq/
  config.py        paths, feature definitions, stages, hyperparameters
  openf1.py        cached OpenF1 + Jolpica client (retry, rate limit)
  download.py      download/validate all race sessions       -> data/processed/manifest
  build.py         causal feature engineering + labels       -> data/processed/laps.parquet
  features.py      stage cutoffs, sequence tensors, scaling, multi-stage stacking
  models.py        GRU / LSTM / Transformer / MLP + rank & winner heads
  train.py         multi-task/residual training, checkpoint selection, inference
  metrics.py       MAE, per-race Spearman, race accuracy, log loss, Brier
  experiments.py   experiment matrix, baselines, aggregation
  plots.py         figures and auto-generated result tables
  predict.py       single-race inference demo from a saved checkpoint
data/
  raw/openf1/      cached API responses (Parquet)
  processed/       laps.parquet, races.parquet, data_quality.json, manifests
outputs/
  metrics/         runs.csv, summary.csv, baselines.csv, tables.md, histories
  figures/         stage curves, ablations, calibration, error analysis
  models/          saved checkpoints (main GRU, rank/winner, every stage seed)
slides/            deck generator, PPTX/PDF, explanatory diagrams
report.md          concise report with results and discussion
```

## 3. Setup and reproduction

Requires Python ≥ 3.10. The environment used here is Python 3.12 with PyTorch
2.15 (CPU).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
# CPU-only PyTorch (if not already installed):
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch

# 1) download OpenF1 data (~6 min, cached, ~240 Parquet files)
python -m f1seq.download --seasons 2023 2024

# 2) build the driver-lap table
python -m f1seq.build

# 3) run all experiments (4 parallel workers -> ~10 min on 4 cores)
# 2b) optional leakage / integrity checks
python -m f1seq.validate

# 3) run all experiments (4 parallel workers -> ~20 min on 4 cores)
python -m f1seq.experiments --specs main_gru --suffix _g1 &
python -m f1seq.experiments --specs arch_lstm seq_40 --suffix _g2 &
python -m f1seq.experiments --specs arch_transformer seq_15 --suffix _g3 &
python -m f1seq.experiments --specs arch_mlp_snapshot seq_5 no_tyre_pit --suffix _g4 &
wait
python -m f1seq.experiments --merge

# 4) seed ensemble + validation-tuned shrinkage, then figures and tables
python -m f1seq.ensemble
python -m f1seq.plots

# 5) single-race inference demo (2024 Abu Dhabi, 75 % distance)
python -m f1seq.predict --session-key 9662 --stage 0.75 --task winner
```

`make all` runs steps 1–4. The download step needs network access; after the
first run everything is offline-capable from `data/raw/openf1`.

---

## 4. Features and sequence construction

### Per-lap channels (18)

Position (normalised), position change vs grid, gap to leader and to the car
ahead (from lap-end timestamps), lap time, lap time vs the driver's expanding
median, lap time vs the field median on the same lap, tyre age, four compound
indicators, stint number, pit-in / pit-out flags, laps since the last pit, lap
fraction and laps-remaining fraction.

Every value is computed from information available **at the end of that lap**.
Gaps use lap-end timestamps, positions use the last OpenF1 position sample
before the lap ends, and pace deltas use expanding/contemporaneous statistics
only. There are no future laps in an input sequence.

### Static inputs (12 + embeddings)

Grid position and grid-missing flag, field size, stage fraction, the state
observed at the cutoff (position, gaps, tyre age, pace deltas, laps since pit,
pit flag), plus learned driver and team embeddings. Team names are normalised
to constructor lineage (AlphaTauri/RB → RB, Alfa Romeo/Kick Sauber → Sauber) so
identity transfers from 2023 to 2024; unseen drivers/teams map to a shared OOV
embedding.

### Cutoffs and sequences

For stage *f*, the cutoff lap is `ceil(f × race length)`. The cutoff **time** is
the moment the leader completed that lap; every driver's sequence is truncated
at that same wall-clock moment. This is the "common race-time cutoff" required
by the assignment and keeps lapped cars and retirements comparable.

A sample is one driver in one race at one stage: a padded `(L, 18)` lap tensor,
a boolean mask, the 12 static values and two embedding indices. At 75 % the
longest sequence is 54 laps; the mean is 42 because retirements end sequences
early.

### Scaling and leakage control

Standardisation statistics are fitted on **training laps only**; the driver/team
vocabularies are built from the 2023 season only. Targets and grids never enter
the inputs except the grid, which is a pre-race fact and an explicitly allowed
feature. The scaler and embeddings are reused unchanged for validation and test.

---

## 5. Models

One shared encoder reads the lap sequence; two heads consume the pooled
representation plus the static block:

* `GRU` (main): 48 hidden units, packed sequences, last hidden state;
* `LSTM`: same shape;
* `Transformer`: 4-head, 2× feed-forward, masked mean pooling;
* `MLP snapshot`: no sequence, only the latest lap (non-sequential control).

**Rank head.** Predicts `z = (final position − train mean) / train std` as a
*residual* on top of the current position: `z = z_prior + s·MLP(h)`, with the
learnable scale `s` initialised at 0.1. Without this skip connection the
recurrent summary has to carry the current position through dozens of steps and
the model underfits badly.

**Winner head.** Produces one score per driver; a softmax is taken **within each
race** (variable field sizes handled with a segment log-softmax). The score is
also residual: `score = α·(−(position−1)) + β·MLP(h)`, so the model starts from
"the current order is predictive" and learns corrections.

**Losses.** Rank: SmoothL1 on standardised positions. Winner: listwise
cross-entropy over the drivers of each race. Training is multi-task
(`rank + λ·winner`, λ = 0.3) for the rank model, which acts as a regulariser on
this small dataset; the winner model is trained on the listwise loss alone.
Each task selects its checkpoint on its own validation metric (rank MAE or
winner log loss), and the untrained "current-order prior" is included as a
candidate, so the selected model is never worse than that prior on validation.

**Why one model for all stages.** The four stage datasets are stacked and the
stage fraction is an input, so a single model sees 4× more sequences (≈1,760
training samples instead of 440) and serves every prediction horizon, matching
how an in-race system would be deployed. Controlled stage-specific models were
also tested; they overfit faster on 22 races.

**Training.** AdamW, lr 3e-3 with cosine decay, weight decay 1e-3, dropout 0.3,
batch 64, gradient clipping 1.0, up to 300 epochs, early stopping patience 40.
Reported numbers are mean ± std over 5 seeds (main model) or 3 seeds (ablations).

---

## 6. Results

See `report.md` for the full discussion and `outputs/metrics/tables.md` for the
auto-generated tables. Headline test results (2024 rounds 13–24, 5-seed
ensemble, 12 races):

| Stage | Rank MAE (calibrated) | Current-order MAE | Winner log loss | Leader log loss | Winner acc |
|---|---|---|---|---|---|
| 10 % | **2.71** | 2.77 | **1.43** | 2.49 | 0.58 |
| 25 % | **2.45** | 2.68 | **1.11** | 2.99 | **0.67** |
| 50 % | 2.12 | 2.12 | **0.82** | 1.51 | 0.75 |
| 75 % | 1.39 | 1.39 | **0.56** | 1.03 | 0.83 |

The rank model improves on the current-order baseline early and mid-race and
matches it late; the winner model has substantially lower log loss at every
stage. A non-sequential snapshot model is within noise of the recurrent models,
so most of the signal is in the current race state rather than long history.

## 6b. Presentation

A 15-slide deck with speaker notes is generated from the same results:

```bash
python slides/build_deck.py
soffice --headless --convert-to pdf --outdir slides slides/F1_IML_Final.pptx
```

Files: `slides/F1_IML_Final.pptx` (Google-Slides-compatible), a PDF preview,
and `slides/README.md` with the slide map and import instructions. The deck
covers problem → data → sequences → method → results → ablations → error
analysis → findings → limitations → reproducibility.

---

## 7. Limitations

* **Seasons.** Only 2023–2024 are available from OpenF1, so the prescribed
  2022/2023/2024 split is replaced by 2023 train / 2024 halves.
* **Small training set.** 22 race weekends, ≈440 driver-race samples per stage.
  This is the main reason the current-order baseline is hard to beat late in
  races; variance across seeds is reported alongside every mean.
* **Label construction.** Drivers left without an official position are ranked
  behind classified cars by laps completed. The 2024 São Paulo DSQ entry (no lap
  count) is placed last. This matches the official classification in spirit but
  is not byte-identical.
* **Race length.** Taken as the winner's completed laps, so shortened races use
  their actual distance.
* **Features.** No weather, safety-car state, fuel load, or telemetry; OpenF1
  does not expose all of them consistently for 2023–2024. Compound is the
  relative Pirelli label, not the C-number.
* **Winner probabilities** are only as good as 12 test races allow; accuracy is
  a high-variance statistic at that sample size.

## 8. Notes for the demonstration / viva

* **Tensor dimensions.** `X: (B, L, 18)`, `mask: (B, L)`, `static: (B, 12)`,
  `driver_idx/team_idx: (B,)`, rank output `(B,)`, winner output `(B,)` with a
  per-race softmax over the batch's race groups.
* **Temporal processing.** GRU/LSTM use packed sequences and the last valid
  hidden state, so padding never enters the recurrence; the Transformer uses a
  key-padding mask and masked mean pooling.
* **Leakage.** Cutoff derived from the leader's lap-end time; all features are
  causal; scalers and vocabularies fitted on 2023 only; labels only as targets.
* **Inference.** `python -m f1seq.predict` rebuilds a sequence from the cached
  lap table for a chosen race/stage and prints predicted positions and win
  probabilities from a saved checkpoint.
* **Reproducibility.** Seeds are fixed, the API cache is on disk, and every
  metric in the report is in `outputs/metrics/runs.csv`.

## 9. Attribution

* OpenF1 — https://openf1.org (timing data), non-commercial/educational use.
* Jolpica-F1 (Ergast successor) — https://github.com/jolpica/jolpica-f1
  (starting grids and results).
* FastF1 issue #978 — upstream archive authentication change.
