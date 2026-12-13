"""Figures for the README.

Usage:
    python visualize.py   # reads outputs/predictions.csv + metrics.json
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("outputs")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL, BASE = "#e10600", "#9aa0a6"          # F1 red vs neutral grey
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "figure.dpi": 130})


def pretty(driver_id):
    return " ".join(w.capitalize() for w in driver_id.split("-"))


def fig_metrics(m, out):
    labels = ["Win log-loss", "Podium Brier"]
    keys = ["win_logloss", "podium_brier"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, lab, k in zip(axes, labels, keys):
        x = np.arange(2)
        mv = [m[y]["model"][k] for y in ("2025", "2026")]
        gv = [m[y]["grid_baseline"][k] for y in ("2025", "2026")]
        ax.bar(x - 0.18, gv, 0.34, color=BASE, label="Grid-order baseline")
        ax.bar(x + 0.18, mv, 0.34, color=MODEL, label="Model")
        for xi, a, b in zip(x, gv, mv):
            ax.text(xi + 0.18, b, f"{100 * (b / a - 1):+.0f}%", ha="center", va="bottom",
                    fontsize=9, color=INK)
        ax.set_xticks(x, ["2025 (blind)", "2026 (blind, new regs)"])
        ax.set_title(f"{lab} (lower is better)")
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(out); plt.close(fig)


def fig_calibration(p, out):
    y = (p.finish <= 3).astype(int)
    bins = np.array([0, .02, .05, .1, .2, .35, .5, .65, .8, 1.0001])
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, zorder=0)
    for col, c, name in [("p_podium_grid", BASE, "Grid-order baseline"),
                         ("p_podium", MODEL, "Model")]:
        b = pd.cut(p[col], bins)
        g = pd.DataFrame({"p": p[col], "y": y, "b": b}).groupby("b", observed=True)
        cal = g.agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        cal = cal[cal.n >= 15]
        ax.plot(cal.p, cal.y, "-o", color=c, lw=2, ms=6, label=name)
    ax.set_xlabel("predicted podium probability")
    ax.set_ylabel("observed podium frequency")
    ax.set_title("Calibration on 47 unseen races")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_race(p, out):
    last = p[(p.year == p.year.max())]
    last = last[last["round"] == last["round"].max()]
    name = last.officialName.iloc[0].replace("Formula 1 ", "")
    top = last.nlargest(10, "p_win").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = np.arange(len(top))
    ax.barh(y, top.p_podium, 0.62, color="#f6b8b5", label="P(podium)")
    ax.barh(y, top.p_win, 0.62, color=MODEL, label="P(win)")
    for yi, (_, r) in zip(y, top.iterrows()):
        res = "retired (DNF)" if r.dnf else f"finished P{int(r.finish)}"
        ax.text(r.p_podium + 0.01, yi, f"grid P{int(r.grid)} → {res}",
                va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [pretty(d) for d in top.driverId])
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("pre-race probability (10,000 simulated races)")
    ax.set_title(f"Pre-race forecast: {name}")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_importance(m, out):
    imp = pd.Series(m["feature_importance"]).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(imp.index, imp.values, color=MODEL, height=0.6)
    ax.set_xlabel("XGBoost gain share")
    ax.set_title("What drives the forecast")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    m = json.load(open(OUT / "metrics.json"))
    p = pd.read_csv(OUT / "predictions.csv")
    fig_metrics(m, OUT / "metrics.png")
    fig_calibration(p, OUT / "calibration.png")
    fig_race(p, OUT / "race_forecast.png")
    fig_importance(m, OUT / "importance.png")
    print("figures written to", OUT)
