"""Rebuild every reported number from the saved results and forecasts. Free: no API calls.

    python scripts/analyze.py

Reads results/fit_test_result.json, results/snow_stale.jsonl and results/preds/*.parquet,
prints the tables and writes results/summary.json.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PREDS = os.path.join(ROOT, "preds")
THINK_DATES = ["2024-12-18", "2025-01-15"]
N_BOOT = 2000


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(PREDS, name)).sort_values(["ID", "t"]).reset_index(drop=True)


def station_ci(diff: np.ndarray, ids: np.ndarray, rng: np.random.Generator) -> list[float]:
    """95% interval for a mean difference, resampling whole stations."""
    _, inv = np.unique(ids, return_inverse=True)
    sums, counts = np.bincount(inv, weights=diff), np.bincount(inv)
    draws = rng.integers(0, len(sums), size=(N_BOOT, len(sums)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def main() -> None:
    out: dict = {}
    runs = pd.read_json(os.path.join(ROOT, "snow_stale.jsonl"), lines=True, convert_dates=False)

    secom = json.load(open(os.path.join(ROOT, "fit_test_result.json")))
    out["secom"] = secom
    print("SECOM (one split)")
    print(pd.DataFrame(secom).T.to_string(), "\n")

    stale = runs[runs.model.isin(["tabpfn4_r21", "lightgbm"])].pivot_table(index="model", columns="lag", values="brier")
    out["staleness_mean_brier"] = {m: {int(k): round(float(v), 4) for k, v in r.dropna().items()} for m, r in stale.iterrows()}
    print("Snow staleness, mean Brier over six dates, by days of data lag")
    print(stale.round(4).to_string(), "\n")

    rng = np.random.default_rng(0)
    out["thinking_vs_plain"] = {}
    for d in THINK_DATES:
        plain, micro, week_old = load(f"stale_{d}_tabpfn4_r21_0.parquet"), load(f"think_micro_{d}.parquet"), load(f"stale_{d}_tabpfn4_r21_7.parquet")
        assert (plain.ID == micro.ID).all() and (plain.t == micro.t).all()
        y, ids = plain.y.to_numpy(), plain.ID.to_numpy()
        err_plain, err_micro, err_old = (plain.p - y) ** 2, (micro.p - y) ** 2, (week_old.p - y) ** 2
        toss = ((plain.p > 0.3) & (plain.p < 0.7)).to_numpy()
        call_plain, call_micro = (plain.p > 0.5).to_numpy(), (micro.p > 0.5).to_numpy()
        flips = call_plain != call_micro
        row = {
            "n_forecasts": int(len(y)), "n_stations": int(len(np.unique(ids))),
            "brier_plain": float(err_plain.mean()), "brier_micro": float(err_micro.mean()),
            "micro_minus_plain": float((err_micro - err_plain).mean()),
            "micro_minus_plain_ci95": station_ci((err_micro - err_plain).to_numpy(), ids, rng),
            "week_old_minus_fresh": float((err_old - err_plain).mean()),
            "week_old_minus_fresh_ci95": station_ci((err_old - err_plain).to_numpy(), ids, rng),
            "called_right_plain": float((call_plain == y).mean()), "called_right_micro": float((call_micro == y).mean()),
            "tossup_n": int(toss.sum()),
            "tossup_called_right_plain": float((call_plain == y)[toss].mean()),
            "tossup_called_right_micro": float((call_micro == y)[toss].mean()),
            "calls_changed": int(flips.sum()), "calls_changed_to_right": int((flips & (call_micro == y)).sum()),
        }
        out["thinking_vs_plain"][d] = row
        print(f"Snow {d}: micro Thinking against plain")
        for k, v in row.items():
            print(f"  {k}: {v if not isinstance(v, float) else round(v, 5)}")
        print()

    micro, medium = load("think_micro_2025-01-15.parquet"), load("think_medium_2025-01-15.parquet")
    out["medium_vs_micro_max_abs_diff"] = float(np.abs(micro.p - medium.p).max())
    print("Largest difference between any micro and medium forecast, 2025-01-15:", out["medium_vs_micro_max_abs_diff"], "\n")

    think = runs[runs.model.str.startswith("think")][["date", "model", "fit_s", "pred_s", "fit_credits", "pred_credits", "brier"]]
    plain = runs[(runs.model == "tabpfn4_r21") & (runs.lag == 0) & runs.date.isin(THINK_DATES)][["date", "model", "secs", "credits", "brier"]]
    out["snow_cost_table"] = {"thinking": think.to_dict("records"), "plain": plain.to_dict("records")}
    print("Snow cost and score\n", plain.to_string(index=False), "\n", think.to_string(index=False))

    json.dump(out, open(os.path.join(ROOT, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
