# Predicting Formula 1 Race Outcomes from Partial Lap Sequences

**Introduction to Machine Learning — Final Project, Option 1**

## Abstract

We model a Formula 1 race as a set of evolving driver-lap sequences and ask how
well the final classification and the race winner can be predicted from the
first 10 %, 25 %, 50 % and 75 % of the race. A GRU encoder reads each driver's
lap sequence up to a common race-time cutoff and feeds two task-specific heads:
a rank head that regresses the final position, and a winner head that produces a
probability distribution over the drivers of the race. On 12 held-out 2024
races, a five-seed ensemble reduces rank MAE by 2 % at 10 % distance and 9 % at
25 % relative to the current-order baseline, is 4 % better at 50 % before
shrinkage, and matches the baseline exactly at 75 %. The winner model cuts log
loss by 42–63 % at every stage and matches or beats the current-leader
baseline's accuracy, with a top-3 hit rate of 92–100 %. A non-sequential
snapshot model is within noise of the recurrent models, and short windows are
as good as full history: most of the predictive signal is in the current race
state, while sequential modelling mainly improves the early-race estimate and
the shape of the winner distribution.

## 1. Data and task

### 1.1 Source change

The assignment specifies FastF1 for 2022–2024. During the project F1's timing
archive began returning HTTP 401 to unauthenticated requests (FastF1 issue
#978, October 2026), and the public mirror no longer holds 2022–2024 files.
FastF1 3.10 can still load laps with an F1 TV login, which was not available
here. We therefore used **OpenF1**, which serves the same timing feed and
contains every input the assignment lists: lap and sector times, per-lap
position, tyre compound, stint and tyre age, pit stops and session results.
OpenF1 starts in 2023, so the dataset is 2023–2024 rather than 2022–2024.

Starting grids are not exposed by OpenF1; they were taken from **Jolpica**
(the community Ergast successor) and matched to OpenF1 sessions by race date
and driver number.

### 1.2 Extracted data

| Item | Count |
|---|---|
| Race sessions (sprints excluded) | 46 (22 in 2023, 24 in 2024) |
| Raw driver-lap rows | 51,108 |
| Clean driver-lap rows | 50,773 |
| Dropped rows | 335 (missing timing, lap time outside 40–600 s, duplicates) |
| Position samples merged | 22,892 |
| Pit stops | 1,518 |
| Stints | 2,659 |
| Driver-laps of retired drivers | 2,911 |
| Laps without stint / compound | 0 |
| Missing grid positions | 0 |
| Races used for training / validation / test | 22 / 12 / 12 |

The single unusable session (2023 Emilia Romagna, cancelled) was detected
automatically by a lap-count check and excluded. Every remaining race has a
complete position feed, so no timing-derived fallback was needed.

![Data overview](outputs/figures/data_overview.png)

The left panel confirms that the surviving laps behave like real race data:
soft tyres are used in short early stints and degrade visibly, while hard tyres
run much longer. The right panel previews the central modelling difficulty:
grid position and final position are tightly coupled, so any model must learn
a relatively small correction to a very strong prior.

### 1.3 Labels and splits

The target is the official final classification. Drivers with an official
position keep it; drivers left without one are placed behind classified cars,
ordered by laps completed. The 2024 São Paulo disqualification (no lap count)
is placed last. Each race contributes one winner.

Splits: **train = 2023**, **validation = 2024 rounds 1–12**, **test = 2024
rounds 13–24**. All scalers, vocabularies and model choices use training and
validation data only; the test half is touched once, at the end.

## 2. Method

### 2.1 Causal driver-lap features

Each row describes one driver-lap and uses only information available when that
lap ends:

* race order: position, normalised position, change relative to the grid;
* gaps: to the leader and to the car ahead, from lap-end timestamps, clipped at
  180 s / 60 s;
* pace: lap time, lap time minus the driver's expanding median, lap time minus
  the field median on the same lap;
* tyres: compound (one-hot), tyre age, stint number, pit-in and pit-out flags,
  laps since the last stop;
* race context: lap fraction and laps remaining fraction.

Two static vectors accompany each sequence: (i) pre-race information (grid,
field size) and (ii) the state observed at the cutoff (position, gaps, tyre
age, pace deltas, pit state), plus learned driver and team embeddings. Team
names are normalised to constructor lineage so identity transfers across the
2023→2024 boundary; unseen drivers/teams share an OOV embedding.

Ablation: the nine tyre/pit channels are switched off in one controlled
configuration.

### 2.2 Sequences and cutoffs

For stage *f*, the cutoff lap is `ceil(f × race length)`. The cutoff time is
when the **leader** completed that lap, and every driver's sequence is truncated
at that same moment. This implements the assignment's "common race-time
cutoff". Sequences are padded to the batch maximum and masked.

At 75 % the longest sequence is 54 laps (mean 42); lapped cars and retirements
naturally have shorter sequences. No observation after the cutoff enters the
inputs, and no future lap contributes to any feature.

### 2.3 Models

One encoder is shared by two heads:

| Config | Sequence encoder | Pooling |
|---|---|---|
| GRU (main) | 1-layer GRU, 48 hidden | last valid hidden state |
| LSTM | 1-layer LSTM, 48 hidden | last valid hidden state |
| Transformer | 4 heads, FF 96, pre-norm | masked mean |
| MLP snapshot | none (latest lap only) | — |

Rank head: `z = z_prior + s · MLP(h)`, where `z_prior` is the standardised
current position and `s` is a learnable scale initialised at 0.1. Winner head:
`score = α·(−(position−1)) + β·MLP(h)`, with a softmax **within each race**
(variable field sizes handled by a segment log-softmax).

Losses: SmoothL1 on standardised position for rank; listwise cross-entropy
over drivers for winner. The rank model is trained multi-task
(`rank + 0.3·winner`) as a regulariser on a small dataset; the winner model is
trained on the listwise loss alone. Each task selects its checkpoint on its own
validation metric, and the untrained current-order prior is a candidate, so the
selected model cannot be worse than that prior on validation.

**One model for all stages.** The four stage datasets are stacked and the stage
fraction is an input. This quadruples the training sequences (≈1,760 vs ≈440)
and serves every horizon from one model. Stage-specific models were tried and
overfit faster.

Hyperparameters: AdamW, lr 3e-3 with cosine decay, weight decay 1e-3, dropout
0.3, batch 64, gradient clip 1.0, ≤300 epochs, early stopping patience 40.
Means and standard deviations are over 5 seeds (main) and 3 seeds (ablations).

With 22 training races the rank model overfits quickly: the learning curve in
`outputs/figures/learning_curve.png` shows the training loss falling throughout
while validation loss bottoms out after a few epochs. The selected checkpoint
is therefore very early (epoch ≈3). This is the main reason for the residual
formulation, the strong weight decay/dropout, and the per-task validation
checkpoint selection.

### 2.4 Baselines and metrics

* **Current order** (rank): predict the final position as the position at the
  cutoff.
* **Grid** (rank): predict the final position as the starting position.
* **Current leader** (winner): the leader at the cutoff receives 0.95 and the
  rest share 0.05 uniformly.
* **Pole sitter** (winner): same smoothing, pole man favoured.
* **Uniform** (winner): 1/N per driver.

Metrics: MAE and RMSE on positions; Spearman correlation computed within each
race and averaged over races; race-level winner accuracy, top-3 accuracy, log
loss and Brier score.

## 3. Results

All numbers are on the 12 held-out 2024 races (rounds 13–24). Rank metrics are
means over 5 seeds for the main GRU; the ensemble row averages the five saved
models. Winner metrics use the winner-trained GRU.

### 3.1 Rank prediction

| Stage | GRU MAE | GRU Spearman | Current-order MAE | Current-order Spearman | Grid MAE |
|---|---|---|---|---|---|
| 10 % | 2.95 ± 0.17 | 0.719 | 2.77 | 0.751 | 3.10 |
| 25 % | 2.61 ± 0.19 | 0.784 | 2.68 | 0.771 | 3.10 |
| 50 % | 2.11 ± 0.11 | 0.836 | 2.12 | 0.837 | 3.10 |
| 75 % | 1.59 ± 0.10 | 0.882 | 1.39 | 0.892 | 3.10 |

Averaging the five seeds and shrinking the prediction towards the current
order with a single weight α fitted on **validation** gives:

| Stage | α | Raw ensemble MAE | Calibrated MAE | Current-order MAE | Δ vs baseline | Calibrated Spearman |
|---|---|---|---|---|---|---|
| 10 % | 0.55 | 2.877 | **2.711** | 2.773 | **−2.2 %** | 0.751 |
| 25 % | 0.15 | 2.508 | **2.450** | 2.678 | **−8.5 %** | 0.807 |
| 50 % | 1.00 | **2.036** | 2.124 | 2.124 | 0.0 % | 0.837 |
| 75 % | 1.00 | 1.503 | 1.395 | 1.395 | 0.0 % | 0.892 |

The validation-fitted shrinkage falls from 0.55 at 10 % to 0.15 at 25 % and to
1.00 (pure current order) at 50–75 %. In other words, the model earns trust
early, when the running order is still fluid, and adds nothing once the race
has settled. The raw ensemble was actually better than the baseline at 50 %
(2.036 vs 2.124), but validation preferred the pure prior there; this is one
concrete symptom of the 12-race validation/test noise discussed below.

### 3.2 Winner prediction

| Stage | Ensemble log loss | Current-leader log loss | Ensemble accuracy | Leader accuracy | Ensemble top-3 |
|---|---|---|---|---|---|
| 10 % | **1.433** | 2.486 | 0.583 | 0.583 | 0.917 |
| 25 % | **1.110** | 2.986 | **0.667** | 0.500 | 0.917 |
| 50 % | **0.824** | 1.514 | 0.750 | 0.750 | 1.000 |
| 75 % | **0.562** | 1.033 | 0.833 | 0.833 | 1.000 |

The winner model is the clearest success. It cuts log loss by 42–63 % relative
to the smoothed current-leader baseline at every stage, and matches or beats
that baseline's accuracy (the baseline is a hard 0.95 bet on the leader, so it
is either exactly right or badly wrong). Even at 10 %, where the leader wins
58 % of the test races, the model's probability distribution is much more
useful, and its top-3 hit rate is 92 % rising to 100 % after half distance.
The reliability plot (`outputs/figures/calibration.png`) shows only moderate
absolute calibration, however: with 12 test races each probability bin contains
a handful of races, so the observed frequencies are noisy and the 25 % curve in
particular sits above the diagonal.

### 3.3 Architectures and ablations

![Performance versus race progress](outputs/figures/stage_curves.png)

![Seed ensemble and validation-tuned shrinkage](outputs/figures/ensemble.png)

Test MAE / winner log loss (mean over 3 seeds):

| Stage | GRU | LSTM | Transformer | MLP snapshot |
|---|---|---|---|---|
| 10 % | 2.95 / 1.448 | 2.86 / 1.428 | **2.79 / 1.424** | 2.83 / 1.428 |
| 25 % | 2.61 / 1.120 | 2.58 / 1.136 | **2.55 / 1.106** | 2.57 / 1.131 |
| 50 % | 2.11 / 0.835 | 2.15 / 0.846 | 2.22 / 0.827 | **2.07 / 0.849** |
| 75 % | 1.59 / 0.569 | 1.78 / 0.588 | 1.73 / **0.562** | **1.57** / 0.585 |

* The **MLP snapshot** — which sees only the latest lap, no sequence at all —
  is within noise of every recurrent model, and has the best late-race MAE
  (1.57). Long-range temporal memory is not where the signal is.
* The Transformer is best early (10–25 %) but degrades late (MAE 1.73 at 75 %,
  standard deviation 0.01, so this is a consistent effect), while the GRU and
  MLP hold up.
* Sequence-length ablation: keeping only the last 5 or 15 laps is as good as,
  or slightly better than, the full history at 10–50 % (e.g. 2.46 at 25 % for
  last-5 vs 2.61 for all laps); at 75 % all lengths are within 0.03. Together
  with the snapshot result this says F1 outcome prediction is dominated by the
  *current* state, with only a short recent window adding anything.
* Tyre/pit ablation: removing the nine tyre and pit channels changes MAE by at
  most 0.07 in either direction and improves winner log loss at 50 %
  (0.821 vs 0.835). The effect is stage-dependent and within one seed standard
  deviation; tyre state is not a decisive feature on this dataset.

### 3.4 Error analysis

![Predicted vs actual and error by running position](outputs/figures/error_analysis.png)

Classified finishers lie close to the diagonal at 75 %: the model's errors are
concentrated on **retirements** (blue crosses), which are unknowable at the
cutoff — a car running in the points that stops ten laps later is predicted to
finish there, producing errors of 10–15 positions. The right panel shows the
mean absolute error by position at prediction time; it is fairly flat between
1 and 2 positions, with the smallest error for cars running 7th–10th (where
the field is dense and the model has the most pace information).

Other figures: `outputs/figures/stage_curves.png` (main curves and baselines),
`ensemble.png` (raw vs shrunk ensemble), `arch_mae.png` / `arch_logloss.png`,
`seq_len_*.png`, `tyre_*.png`, `learning_curve.png`, `calibration.png`,
`winner_example.png` (Abu Dhabi 2024 at 75 %: Norris 0.64, Sainz 0.23).

## 4. Discussion

**RQ1 — can a sequential model beat the current order?** For the **winner
task, yes**: the probability model is substantially better than the
current-leader baseline at every stage in log loss and matches or beats its
accuracy. For **rank prediction the answer is “early and mid-race only”**: after
validation-tuned shrinkage the model is 2 % better at 10 % distance and 9 %
better at 25 %, and exactly equal at 50–75 %. The raw ensemble is 4 % better at
50 %. Late in a race the running order is already an extremely strong
predictor, and no amount of sequence modelling in this data regime improves on
it.

**RQ2 — how does performance change with race progress?** Both tasks improve
monotonically as more laps are observed: rank MAE falls from 2.95 to 1.59
(46 %) and winner log loss from 1.45 to 0.57 (61 %). The *margin over the
baseline* shrinks in the opposite direction, from 9 % at 25 % distance to zero
at 75 %. The early race is where a model can add value, because the order is
still being established; by 75 % the race has largely self-sorted.

**RQ3 — sequence length and tyre/pit features.** Neither longer sequences nor
tyre/pit features produce a robust gain. The snapshot model and short windows
are competitive, and the tyre ablation moves metrics by less than seed noise.
This is consistent with the structure of F1 races: track position is sticky
(overtaking is costly), so the current order plus the last few laps' pace
contains most of the available signal, while the long history mostly repeats
that state. The Transformer's early advantage and late degradation suggest it
uses the extra history to sharpen early uncertainty but overfits the late-race
mapping with only 22 training races.

**Why the current order is so strong.** The baseline predicts “where you are
now is where you finish”. In the test races the mean absolute change in
position between 75 % distance and the flag is below 1.4 positions. Any model
must therefore learn a *small correction* to a very good prior, and with 22
race weekends the signal-to-noise ratio of that correction is low. The residual
formulation makes this explicit and prevents the model from being much worse
than the prior; the learned correction scale stays small (≈0.15).

**Validation noise.** The calibration weight is fitted on the first 12 races of
2024 and applied unchanged to the last 12. It chose full shrinkage at 50 %
although the raw ensemble was better on test (2.036 vs 2.124). With 12 races,
a handful of safety-car or wet races can flip such a decision. This is reported
rather than hidden by tuning on test.

**Practical takeaway.** For in-race winner probabilities the sequential model
is clearly preferable to the leader heuristic, especially in the first half of
the race. For finishing-position forecasts, a system should blend the model
with the current order, trusting the model more early and switching to pure
persistence after mid-distance — exactly what the fitted α does.


## 5. Limitations

* Only two seasons (2023–2024) are available from OpenF1; the prescribed
  2022/2023/2024 split is replaced by 2023 train / 2024 halves.
* The training set is small: 22 races, ≈440 driver-race samples per stage. This
  is why the current order is hard to beat late in races and why seed variance
  is reported.
* The target construction for unclassified retirements is an approximation of
  the official classification.
* No weather, safety-car state, fuel load or telemetry features; compound is
  the relative Pirelli label rather than the C-number.
* Test metrics come from 12 races, so winner accuracy is a high-variance
  statistic.

## 6. Reproducibility

`README.md` gives the commands. The raw API responses are cached as Parquet;
`outputs/metrics/runs.csv` contains every run, `outputs/metrics/tables.md` the
aggregated tables, and `outputs/figures/` every plot. Seeds are fixed and the
environment is pinned in `pyproject.toml`.
