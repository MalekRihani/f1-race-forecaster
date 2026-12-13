"""Train, simulate and evaluate pre-race F1 predictions.

Pipeline
1. Ranking model - XGBoost LambdaMART (rank:ndcg) learns to order the drivers
   of each race from pre-race features.
2. Retirement model - logistic regression on reliability / grid features gives
   each driver's DNF probability.
3. Race simulator - Plackett-Luce: finishers are drawn one by one with
   probability proportional to exp(score / T). The temperature T is fitted by
   maximum likelihood on a validation season. 10,000 Monte Carlo races per GP
   give win / podium / points probabilities.

Chronological split (no shuffling, no look-ahead):
    train 2014-2023 · validation 2024 (temperature) · test 2025 and 2026
The 2026 test is a stress test: brand-new technical regulations, new teams.

Usage:
    python model.py   # -> outputs/metrics.json, outputs/predictions.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRanker

from features import FEATURES

OUT = Path("outputs")
N_SIM = 10_000
DNF_FEATURES = ["drv_dnf_rate", "team_dnf_rate", "grid", "circuit_overtaking",
                "reg_reset_season", "drv_starts"]
rng = np.random.default_rng(42)


def relevance(df):
    """Graded relevance for LambdaMART: winner gets the highest label."""
    return (df.n_cars - df.finish).clip(lower=0).astype(int)


def fit_ranker(train):
    train = train.sort_values(["raceId"])
    # hyper-parameters chosen on the 2024 validation season only (see README)
    # monotone constraints: a better grid slot or faster qualifying never hurts
    mono = "(" + ",".join("-1" if f in ("grid", "quali_pos", "quali_gap_pct") else "0"
                          for f in FEATURES) + ")"
    model = XGBRanker(objective="rank:ndcg", n_estimators=200, learning_rate=0.03,
                      max_depth=3, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=5, reg_lambda=2.0, random_state=0,
                      lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=10,
                      monotone_constraints=mono)
    model.fit(train[FEATURES], relevance(train), qid=train.raceId)
    return model


def fit_dnf(train):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
    m.fit(train[DNF_FEATURES], train.dnf)
    return m


def pl_loglik(df, score_col, T):
    """Plackett-Luce log-likelihood of the observed order of classified finishers."""
    ll = 0.0
    for _, r in df[df.dnf == 0].groupby("raceId"):
        s = (r.sort_values("finish")[score_col].values / T)
        # log P = sum_i [ s_i - logsumexp(s_i..s_n) ]
        rev = np.logaddexp.accumulate(s[::-1])[::-1]
        ll += np.sum(s - rev)
    return ll


def fit_temperature(df, score_col):
    res = minimize_scalar(lambda T: -pl_loglik(df, score_col, T), bounds=(0.05, 20),
                          method="bounded")
    return res.x


def simulate_race(scores, p_dnf, T, n=N_SIM):
    """Monte Carlo Plackett-Luce with retirements -> P(win), P(podium), P(top 10)."""
    k = len(scores)
    s = scores / T
    # Gumbel-max trick: sorting s + Gumbel noise samples a Plackett-Luce order
    g = rng.gumbel(size=(n, k)) + s
    g[rng.random((n, k)) < p_dnf] = -np.inf                       # retired cars
    order = np.argsort(-g, axis=1)
    pos = np.empty_like(order)
    pos[np.arange(n)[:, None], order] = np.arange(k)
    finished = np.isfinite(np.take_along_axis(g, order, 1))      # ordered
    fin_mask = np.zeros((n, k), bool)
    fin_mask[np.arange(n)[:, None], order] = finished
    win = ((pos == 0) & fin_mask).mean(0)
    podium = ((pos < 3) & fin_mask).mean(0)
    points = ((pos < 10) & fin_mask).mean(0)
    exp_pos = pos.mean(0) + 1
    return win, podium, points, exp_pos


def predict(df, ranker, dnf_model, T, score_col="score"):
    df = df.copy()
    if ranker is not None:
        df["score"] = ranker.predict(df[FEATURES])
    df["p_dnf"] = dnf_model.predict_proba(df[DNF_FEATURES])[:, 1]
    parts = []
    for _, r in df.groupby("raceId", sort=False):
        w, p, t, e = simulate_race(r[score_col].values, r.p_dnf.values, T)
        parts.append(r.assign(p_win=w, p_podium=p, p_points=t, exp_pos=e))
    return pd.concat(parts)


def evaluate(pred, score_col):
    rows = []
    for _, r in pred.groupby("raceId"):
        pr = r[score_col].rank(ascending=False)          # predicted order
        rho = spearmanr(pr, r.finish).statistic
        pick_win = r.loc[r[score_col].idxmax()]
        top3_pred = set(r.nlargest(3, score_col).driverId)
        top3_true = set(r[r.finish <= 3].driverId)
        top10_pred = set(r.nlargest(10, score_col).driverId)
        top10_true = set(r[(r.finish <= 10) & (r.dnf == 0)].driverId)
        rows.append({"spearman": rho, "winner_hit": int(pick_win.finish == 1),
                     "podium_overlap": len(top3_pred & top3_true) / 3,
                     "top10_overlap": len(top10_pred & top10_true) / 10})
    m = pd.DataFrame(rows).mean().round(3).to_dict()
    if "p_win" in pred:
        y = (pred.finish == 1).astype(int)
        p = pred.p_win.clip(1e-4, 1 - 1e-4)
        m["win_logloss"] = round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4)
        yp = (pred.finish <= 3).astype(int)
        m["podium_brier"] = round(float(np.mean((pred.p_podium - yp) ** 2)), 4)
    m["races"] = int(pred.raceId.nunique())
    return m


def bootstrap_gain(pred, n=5000):
    """Paired bootstrap over races: is the log-loss gain vs the grid real?"""
    y = (pred.finish == 1).astype(int)

    def ll(p):
        p = p.clip(1e-4, 1 - 1e-4)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    per_race = (pred.assign(d=ll(pred.p_win_grid) - ll(pred.p_win))
                    .groupby("raceId").d.mean().values)
    boots = rng.choice(per_race, size=(n, len(per_race))).mean(1)
    return {"mean_gain": round(float(per_race.mean()), 4),
            "ci95": [round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])],
            "share_bootstrap_positive": round(float((boots > 0).mean()), 4)}


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv("data/features.csv", parse_dates=["date"])
    df["grid_score"] = -df.grid                           # baseline: grid order
    train, val = df[df.year <= 2023], df[df.year == 2024]

    # --- temperature on 2024 with a model that never saw 2024 ---
    ranker = fit_ranker(train)
    dnf_model = fit_dnf(train)
    val = val.assign(score=ranker.predict(val[FEATURES]))
    T_model = fit_temperature(val, "score")
    T_grid = fit_temperature(val, "grid_score")

    # --- final models trained on 2014-2024, tested blind on 2025 and 2026 ---
    full = df[df.year <= 2024]
    ranker = fit_ranker(full)
    dnf_model = fit_dnf(full)

    metrics, preds = {"temperature": {"model": T_model, "grid": T_grid}}, []
    for year in (2025, 2026):
        test = df[df.year == year]
        p_model = predict(test, ranker, dnf_model, T_model)
        p_grid = predict(test.assign(score=test.grid_score), None, dnf_model, T_grid)
        metrics[str(year)] = {"model": evaluate(p_model, "score"),
                              "grid_baseline": evaluate(p_grid, "score")}
        preds.append(p_model.assign(p_win_grid=p_grid.p_win.values,
                                    p_podium_grid=p_grid.p_podium.values))
    pred = pd.concat(preds)

    # DNF model quality
    from sklearn.metrics import roc_auc_score
    metrics["dnf_auc_2025_26"] = round(roc_auc_score(pred.dnf, pred.p_dnf), 3)
    imp = pd.Series(ranker.feature_importances_, index=FEATURES).sort_values(ascending=False)
    metrics["feature_importance"] = imp.round(4).to_dict()

    metrics["bootstrap_win_logloss_gain"] = bootstrap_gain(pred)

    cols = ["year", "round", "officialName", "driverId", "constructorId", "grid", "finish",
            "dnf", "score", "p_win", "p_podium", "p_points", "p_dnf", "exp_pos",
            "p_win_grid", "p_podium_grid"]
    pred[cols].to_csv(OUT / "predictions.csv", index=False)
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2, default=float)
    print(json.dumps({k: v for k, v in metrics.items() if k != "feature_importance"}, indent=2))
    print(imp.head(8).round(3).to_string())


if __name__ == "__main__":
    main()
