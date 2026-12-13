"""Build one row per (race, driver) with features known BEFORE the race starts.

Data: F1DB open database (github.com/f1db/f1db), hybrid era 2014 -> 2026.

Features
- Qualifying: grid slot, qualifying position, gap to pole (%), gap to teammate (%)
- Driver form: exponentially weighted finishing position and points (last races)
- Team form: rolling constructor points, team-level reliability (DNF rate)
- Driver reliability: rolling DNF rate
- Circuit: overtaking difficulty = historical |grid - finish| at that circuit,
  computed only from earlier races (no look-ahead)
- Season context: round number, first race of a new regulation era (2014, 2022, 2026)

Every rolling statistic is shifted by one race, so a race never sees its own result.

Usage:
    python features.py   # -> data/features.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data")
FIRST_YEAR = 2014
REG_RESETS = {2014, 2022, 2026}


def load():
    races = pd.read_csv(D / "f1db-races.csv", usecols=["id", "year", "round", "date", "circuitId",
                                                         "grandPrixId", "officialName"])
    races = races.rename(columns={"id": "raceId"})
    res = pd.read_csv(D / "f1db-races-race-results.csv", low_memory=False)
    qual = pd.read_csv(D / "f1db-races-qualifying-results.csv", low_memory=False)
    res = res[res.year >= FIRST_YEAR - 2]          # 2 warm-up seasons for rolling form
    qual = qual[qual.year >= FIRST_YEAR - 2]
    return races, res, qual


def qualifying_features(qual):
    q = qual.copy()
    q["best_ms"] = q[["q1Millis", "q2Millis", "q3Millis"]].min(axis=1)
    pole = q.groupby("raceId").best_ms.transform("min")
    q["quali_gap_pct"] = 100 * (q.best_ms / pole - 1)
    # gap to teammate (same race, same constructor)
    mate = q.groupby(["raceId", "constructorId"]).best_ms.transform(
        lambda s: s.iloc[::-1].values if len(s) == 2 else np.nan)
    q["teammate_gap_pct"] = 100 * (q.best_ms / mate - 1)
    q["quali_pos"] = q.positionNumber
    return q[["raceId", "driverId", "quali_pos", "quali_gap_pct", "teammate_gap_pct"]]


def build():
    races, res, qual = load()
    df = res.merge(races[["raceId", "date", "circuitId", "grandPrixId", "officialName"]],
                   on="raceId", how="left")
    df = df.merge(qualifying_features(qual), on=["raceId", "driverId"], how="left")
    df["date"] = pd.to_datetime(df.date)
    df = df.sort_values(["date", "positionDisplayOrder"]).reset_index(drop=True)

    n_cars = df.groupby("raceId").driverId.transform("size")
    df["n_cars"] = n_cars
    # pit-lane / missing grid -> back of the grid
    df["grid"] = df.gridPositionNumber.fillna(n_cars).clip(upper=n_cars)
    df["points"] = df.points.fillna(0)
    df["finished"] = df.positionNumber.notna() & df.reasonRetired.isna()
    df["dnf"] = (~df.finished).astype(int)
    # classified finishing position; non-finishers ranked behind finishers
    df["finish"] = df.positionNumber.fillna(n_cars)
    df["finish_pct"] = (df.finish - 1) / (n_cars - 1)          # 0 = winner, 1 = last
    df["quali_gap_pct"] = df.quali_gap_pct.clip(upper=7).fillna(7)
    df["teammate_gap_pct"] = df.teammate_gap_pct.clip(-3, 3).fillna(0)
    df["quali_pos"] = df.quali_pos.fillna(df.grid)
    df["grid_penalty"] = df.grid - df.quali_pos

    # ---- driver form (shifted EWM -> only past races) ----
    g = df.groupby("driverId")
    df["drv_form_pos"] = g.finish_pct.transform(lambda s: s.shift().ewm(halflife=4).mean())
    df["drv_form_pts"] = g.points.transform(lambda s: s.shift().ewm(halflife=4).mean())
    df["drv_dnf_rate"] = g.dnf.transform(lambda s: s.shift().rolling(10, min_periods=1).mean())
    df["drv_quali_form"] = g.quali_gap_pct.transform(lambda s: s.shift().ewm(halflife=3).mean())
    df["drv_starts"] = g.cumcount()

    # ---- team form: aggregate per (race, team) then shift within team ----
    team = (df.groupby(["date", "raceId", "constructorId"])
              .agg(team_pts=("points", "sum"), team_dnf=("dnf", "mean"),
                   team_gap=("quali_gap_pct", "min"))
              .reset_index().sort_values("date"))
    tg = team.groupby("constructorId")
    team["team_form_pts"] = tg.team_pts.transform(lambda s: s.shift().ewm(halflife=4).mean())
    team["team_dnf_rate"] = tg.team_dnf.transform(lambda s: s.shift().rolling(10, min_periods=1).mean())
    team["team_quali_form"] = tg.team_gap.transform(lambda s: s.shift().ewm(halflife=3).mean())
    df = df.merge(team[["raceId", "constructorId", "team_form_pts", "team_dnf_rate",
                        "team_quali_form"]], on=["raceId", "constructorId"], how="left")

    # ---- circuit overtaking difficulty (past editions only) ----
    fin = df[df.finished]
    circ = (fin.assign(moved=(fin.grid - fin.finish).abs())
               .groupby(["date", "raceId", "circuitId"]).moved.mean()
               .reset_index().sort_values("date"))
    circ["circuit_overtaking"] = circ.groupby("circuitId").moved.transform(
        lambda s: s.shift().expanding().mean())
    df = df.merge(circ[["raceId", "circuit_overtaking"]], on="raceId", how="left")
    df["circuit_overtaking"] = df.circuit_overtaking.fillna(df.circuit_overtaking.median())

    # ---- season context ----
    df["reg_reset_season"] = df.year.isin(REG_RESETS).astype(int)
    df["round"] = df["round"].astype(int)

    # new drivers / teams: fill with neutral midfield values
    for c, v in [("drv_form_pos", 0.6), ("drv_form_pts", 1.0), ("drv_dnf_rate", 0.15),
                 ("drv_quali_form", 2.0), ("team_form_pts", 2.0), ("team_dnf_rate", 0.15),
                 ("team_quali_form", 2.0)]:
        df[c] = df[c].fillna(v)

    df = df[df.year >= FIRST_YEAR].reset_index(drop=True)
    keep = ["raceId", "year", "round", "date", "officialName", "circuitId", "driverId",
            "constructorId", "n_cars", "grid", "finish", "finish_pct", "dnf", "points"] + FEATURES
    return df[list(dict.fromkeys(keep))]


FEATURES = ["grid", "quali_pos", "quali_gap_pct", "teammate_gap_pct", "grid_penalty",
            "drv_form_pos", "drv_form_pts", "drv_dnf_rate", "drv_quali_form", "drv_starts",
            "team_form_pts", "team_dnf_rate", "team_quali_form", "circuit_overtaking",
            "reg_reset_season", "round", "n_cars"]


if __name__ == "__main__":
    df = build()
    df.to_csv(D / "features.csv", index=False)
    print(df.shape, "races:", df.raceId.nunique(), "seasons:", df.year.min(), "-", df.year.max())
    print(df[FEATURES].describe().T[["mean", "min", "max"]].round(2))
