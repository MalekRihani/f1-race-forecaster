# F1 Race Forecaster: Pre-Race Win & Podium Probabilities

Before the lights go out, who is going to win? This project predicts **every driver's chance to win, finish on the podium, score points or retire**, using only information available after qualifying. It is tested **blind on the 2025 season and on the whole 2026 season**, the first year of Formula 1's new technical regulations.

![race forecast](outputs/race_forecast.png)

## Results on 47 unseen races

The benchmark is the strongest simple rule in F1: **"the race finishes in grid order"**. It is turned into probabilities with the same race simulator, so the comparison is fair.

| | 2025 model | 2025 grid | 2026 model | 2026 grid |
|---|---|---|---|---|
| **Win log-loss** ↓ | **0.090** | 0.117 | **0.091** | 0.118 |
| **Podium Brier score** ↓ | **0.055** | 0.068 | **0.065** | 0.070 |
| Winner picked correctly | 62.5% | 66.7% | **69.6%** | 65.2% |
| Rank correlation with result (Spearman) | 0.66 | 0.66 | **0.69** | 0.66 |
| Top-10 overlap | 76% | 78% | **78%** | 76% |

![metrics](outputs/metrics.png)

- **The probabilities are about 23% better than the grid in both seasons.** A paired bootstrap over races gives a log-loss gain of 0.027, 95% CI [0.019, 0.036]. It is positive in 100% of 5,000 resamples.
- **The actual winners were given an average 34% chance by the model**, against 22% by the grid baseline.
- **It still works under the brand-new 2026 regulations**, with new cars, new power units, and the new Audi and Cadillac teams.
- **Honest note:** as a single top pick, "back the pole-sitter" is hard to beat. The model does not beat it in 2025 (62.5% vs 66.7%) but does in 2026. Where the model clearly adds value is **calibrated probabilities**: knowing *how likely* a result is, not just the favourite.

![calibration](outputs/calibration.png)

## Data

**[F1DB](https://github.com/f1db/f1db)**, an open, complete Formula 1 database, pinned to release **v2026.23.0** (after the 2026 Abu Dhabi GP). It is used for the hybrid era, **2014–2026: 275 races and 5,614 driver-race rows**, with two earlier seasons used only to warm up the rolling form statistics.

## Method

### 1. Pre-race features (`features.py`)
Every feature is known before the race starts. Every rolling statistic is **shifted by one race**, so no race ever sees its own result.

| Group | Features |
|---|---|
| Qualifying | grid slot, qualifying position, **gap to pole (%)**, gap to teammate (%), grid penalty |
| Driver form | exponentially weighted finishing position and points, qualifying pace trend, experience |
| Team form | weighted constructor points, team qualifying pace, team reliability |
| Reliability | rolling retirement (DNF) rate of the driver and of the team |
| Circuit | **overtaking difficulty**: average \|grid − finish\| at that circuit in *earlier* editions (Monaco is the lowest, Las Vegas the highest) |
| Context | round number, first season of a new regulation era |

### 2. Learning to rank (`model.py`)
An **XGBoost LambdaMART ranker** (`rank:ndcg`) learns to order the drivers within each race. It has **monotonic constraints**: a better grid slot or a faster qualifying lap can never make the prediction worse. This is physically sensible and limits overfitting.

### 3. Retirement model
A logistic regression on reliability, grid position and circuit gives each car's probability of not finishing.

### 4. Race simulator (Plackett–Luce Monte Carlo)
Ranker scores become probabilities with a **Plackett–Luce model**: finishers are drawn one at a time, with probability proportional to exp(score / T). The temperature T is fitted by **maximum likelihood on the 2024 validation season**. Each GP is simulated **10,000 times** (with the Gumbel-max trick, and random retirements), which gives P(win), P(podium), P(points) and the expected position.

### 5. Strict chronological validation
```
2014 ──────────── 2023 | 2024        | 2025      | 2026
        train          | validation  | blind test| blind test (new regulations)
```
Hyper-parameters and the temperature were chosen on 2024 only. The 2025 and 2026 seasons were scored **once**, with models trained on 2014–2024.

## What drives the forecast

![importance](outputs/importance.png)

Starting position dominates, as every F1 fan expects. But **recent driver points** and **team form** carry real signal on top of it, and that is where the model gains over the grid.

## Limitations
- The model sees nothing that happens during the race: weather changes, safety cars, strategy calls, first-lap incidents. Those are the irreducible randomness the simulator represents.
- It uses no tyre, telemetry or practice long-run pace. These would be the next features to add, for example from FastF1.
- Retirement prediction is hard (AUC 0.64). Mechanical failures are rare and mostly random.
- Spearman correlation is computed on the full classified order, where retirements are ranked last.

## Run it

```bash
pip install -r requirements.txt
mkdir -p data && curl -L -o data/f1db-csv.zip \
  https://github.com/f1db/f1db/releases/download/v2026.23.0/f1db-csv.zip
unzip -o data/f1db-csv.zip -d data
python features.py     # -> data/features.csv
python model.py        # train, simulate, evaluate -> outputs/metrics.json, predictions.csv
python visualize.py    # figures
```
A GitHub Actions workflow reruns the full pipeline and commits the outputs.

## Stack
Python · XGBoost (LambdaMART, monotonic constraints) · scikit-learn · SciPy (MLE) · NumPy (Monte Carlo, Gumbel-max) · pandas · Matplotlib · GitHub Actions

---
**Author:** Malek Rihani · [Portfolio](https://malekrihani.vercel.app) · [GitHub](https://github.com/MalekRihani)
