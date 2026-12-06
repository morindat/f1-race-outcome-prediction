# Presentation

`F1_IML_Final.pptx` is a 15-slide, 16:9 deck with speaker notes on every slide.
It covers, in order: the problem, the data source and coverage, how the data is
turned into sequences, the model, the experimental protocol, rank and winner
results, ablations, error analysis, findings, limitations and reproducibility.

## Import into Google Slides

Google Drive cannot be written to directly from this environment (no Google
account/session or Drive API credentials), but the PPTX is fully
Google-Slides-compatible:

1. Open <https://drive.google.com> and upload `slides/F1_IML_Final.pptx`.
2. Right-click the uploaded file → **Open with → Google Slides**.
   (Or create a blank presentation and use **File → Import slides**.)
3. Speaker notes are preserved: **View → Show speaker notes**.

`F1_IML_Final.pdf` is a rendered preview and can be presented as-is.

## Regenerating

```bash
python slides/build_deck.py
soffice --headless --convert-to pdf --outdir slides slides/F1_IML_Final.pptx
```

The script reads the measured metrics from `outputs/metrics/ensemble.csv` and
the figures from `outputs/figures/`, and redraws the two explanatory diagrams
(`assets/cutoff.png`, `assets/architecture.png`). Re-run it after changing the
experiments so the deck, report and figures stay consistent.

## Slide map

| # | Slide | Purpose |
|---|---|---|
| 1 | Title | Topic, scope, dataset headline |
| 2 | The problem | Task definition, why it is hard |
| 3 | Data | FastF1 access change, OpenF1 + Jolpica, coverage, split |
| 4 | Data → sequences | Driver-lap table, common race-time cutoff |
| 5 | Features | 18 lap channels, 12 static inputs, leakage control |
| 6 | Method | Encoder + rank/winner heads, residual priors, losses |
| 7 | Protocol | Stages, baselines, metrics, ablations, seeds |
| 8 | Results · rank | MAE/Spearman, shrinkage, comparison |
| 9 | Results · winner | Log loss, accuracy, top-3, calibration |
| 10 | Stage curves | How performance evolves with race progress |
| 11 | Ablations | Architecture, sequence length, tyre/pit |
| 12 | Error analysis | Retirement-driven errors |
| 13 | Findings | Answers to RQ1–RQ3, practical takeaway |
| 14 | Limitations | What cannot be claimed, next steps |
| 15 | Reproducibility | End-to-end command chain |

Suggested talk length: 10–12 minutes, leaving ~3 minutes for questions.
