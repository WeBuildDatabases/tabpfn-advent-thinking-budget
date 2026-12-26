"""Draw docs/pay_vs_gain.png: every Thinking run as one dot. Free: reads results/ only.

Across: what the Thinking run cost, as a multiple of the plain run on the same table (fit plus forecasts).
Up: how much better (+) or worse (-) its score was than plain, in percent of the table's own score.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
PINE, BARK, CRAN, INK, MUTE, CREAM = "#143e33", "#7a4f2a", "#a32b29", "#18382f", "#536762", "#fffefa"


def runs() -> list[dict]:
    out = []
    s = json.load(open(os.path.join(RES, "fit_test_result.json")))
    out.append(dict(table="Chip yield", label="5 min", cost=(s["micro"]["fit_credits"] + s["micro"]["pred_credits"]) / s["off"]["pred_credits"],
                    gain=100 * (s["micro"]["auc"] - s["off"]["auc"]) / s["off"]["auc"]))
    snow = pd.read_json(os.path.join(RES, "snow_stale.jsonl"), lines=True, convert_dates=False)
    plain = snow[(snow.model == "tabpfn4_r21") & (snow.lag == 0)].set_index("date")
    names = {"think_micro_r21": "5 min", "think_medium_r21": "1 hour, stopped at 19 min"}
    for _, r in snow[snow.model.str.startswith("think")].iterrows():
        p = plain.loc[r.date]
        out.append(dict(table="Snow", label=f"{names[r.model]} ({pd.Timestamp(r.date):%-d %b})", cost=(r.fit_credits + r.pred_credits) / p.credits,
                        gain=100 * (p.brier - r.brier) / p.brier))
    dia = pd.read_json(os.path.join(RES, "diamonds.jsonl"), lines=True)
    names = {"micro": "5 min", "mini": "15 min, stopped at 10"}
    for _, r in dia[dia.effort.isin(names)].iterrows():
        p = dia[(dia.effort == "off") & (dia.seed == r.seed)].iloc[0]
        out.append(dict(table="Diamond prices", label=f"{names[r.effort]} (split {'AB'[r.seed]})", cost=(r.fit_credits + r.pred_credits) / p.pred_credits,
                        gain=100 * (p.mae - r.mae) / p.mae))
    return out


def main() -> None:
    data = runs()
    json.dump(data, open(os.path.join(RES, "pay_vs_gain.json"), "w"), indent=1)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13})
    fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=CREAM)
    ax.set_facecolor(CREAM)
    ax.axhspan(-1, 1, color="#efe8d6", zorder=0)
    ax.axhline(0, color=INK, lw=1.2)
    ax.text(1.06, 0.1, "same as Thinking off", color=INK, fontsize=11.5, va="bottom")
    ax.text(1.06, -0.93, "shaded: within 1% either way, too close to call", color=MUTE, fontsize=11, va="bottom")
    style = {"Chip yield": (BARK, "s"), "Snow": (PINE, "o"), "Diamond prices": (CRAN, "D")}
    offsets = {"Chip yield": (10, -4), "Snow": (10, -4), "Diamond prices": (10, 7)}
    seen = set()
    for i, d in enumerate(data):
        c, m = style[d["table"]]
        ax.scatter(d["cost"], d["gain"], s=120, color=c, marker=m, zorder=3, edgecolor="white", linewidth=1.2,
                   label=d["table"] if d["table"] not in seen else None)
        seen.add(d["table"])
        dx, dy = offsets[d["table"]]
        if d["table"] == "Diamond prices":
            dx = -78 if d["label"].startswith("5 min") else -20
            dy = {"5 min (split A)": 14, "5 min (split B)": -26, "15 min, stopped at 10 (split A)": 14}[d["label"]]
        ax.annotate(d["label"], (d["cost"], d["gain"]), xytext=(dx, dy), textcoords="offset points", fontsize=11, color=c)
    ax.set_xscale("log"); ax.set_xlim(1, 100); ax.set_ylim(-3, 3)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["1×", "2×", "5×", "10×", "20×", "50×", "100×"])
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3]); ax.set_yticklabels(["3% worse", "2% worse", "1% worse", "0", "1% better", "2% better", "3% better"])
    ax.set_xlabel("What the Thinking run cost, compared with Thinking off on the same table")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "pay_vs_gain.png"), dpi=160, facecolor=CREAM)


if __name__ == "__main__":
    main()
