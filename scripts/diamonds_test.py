"""Diamond prices: plain TabPFN-4 against a Thinking effort level, on one random split.

    python scripts/diamonds_test.py --quote
    python scripts/diamonds_test.py --effort off   --seed 0
    python scripts/diamonds_test.py --effort micro --seed 0
    python scripts/diamonds_test.py --effort lightgbm --seed 0     # free baseline

Data: save https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv as data/diamonds.csv.
Each split holds out TEST_ROWS diamonds for testing and trains on the rest. Appends one line to
results/diamonds.jsonl and saves the forecasts to results/preds/. --stop-above refuses to start a run
if the account's credit counter plus the run's quoted maximum would pass that figure.
"""
import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS = os.environ.get("THINKING_RESULTS", os.path.join(ROOT, "results"))
TEST_ROWS = 5000
CATS = {"cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
        "color": list("JIHGFED"),
        "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]}


def load(seed: int):
    df = pd.read_csv(os.path.join(ROOT, "data", "diamonds.csv"))
    for col, order in CATS.items():  # ordered grades become numbers, worst to best
        df[col] = df[col].map({v: i for i, v in enumerate(order)}).astype(float)
    test = df.sample(n=TEST_ROWS, random_state=seed)
    train = df.drop(test.index)
    feats = [c for c in df.columns if c != "price"]
    return train[feats], train["price"].to_numpy(float), test[feats], test["price"].to_numpy(float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--effort", default="off", help="off, lightgbm, or a Thinking level: micro, mini, low, medium, high")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quote", action="store_true")
    ap.add_argument("--stop-above", type=float, default=None)
    a = ap.parse_args()
    Xtr, ytr, Xte, yte = load(a.seed)
    info: dict = {}

    if a.effort == "lightgbm":
        import lightgbm as lgb
        t0 = time.time()
        est = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=63, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.8, random_state=a.seed, verbose=-1).fit(Xtr, np.log(ytr))
        pred = np.exp(est.predict(Xte)); info["fit_s"] = round(time.time() - t0, 1)
    else:
        import tabpfn_client as tc
        tc.set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
        used = lambda: int(re.search(r"used (\d+)", tc.get_api_usage()).group(1))
        q_plain = tc.estimate_cost(Xtr, Xte, model_version="v4", operation="predict").estimated_cost
        q_pred = tc.estimate_cost(Xtr, Xte, model_version="v4", operation="thinking_predict").estimated_cost
        q_fit = {e: tc.estimate_cost(Xtr, model_version="v4", operation="thinking_fit", thinking_effort=e).estimated_cost
                 for e in ["micro", "mini", "low", "medium", "high"]}
        if a.quote:
            print(f"train {Xtr.shape}, test {Xte.shape}; used so far {used():,}")
            print(f"plain call: {q_plain:,}; Thinking forecast: {q_pred:,}; Thinking fit maximum: {q_fit}")
            return
        quote = q_plain if a.effort == "off" else q_fit[a.effort] + q_pred
        u0 = used()
        if a.stop_above is not None and u0 + quote > a.stop_above:
            raise SystemExit(f"not started: {u0:,} used + {quote:,} quoted would pass {a.stop_above:,.0f}")
        kw = {} if a.effort == "off" else dict(thinking_effort=a.effort, thinking_metric="rmse")
        est = tc.TabPFNRegressor(model_path="v4_default", random_state=0, **kw)
        t0 = time.time(); est.fit(Xtr, ytr); info["fit_s"] = round(time.time() - t0, 1); time.sleep(5); u1 = used()
        t0 = time.time(); pred = np.asarray(est.predict(Xte)); info["pred_s"] = round(time.time() - t0, 1); time.sleep(5); u2 = used()
        info.update(quote=int(quote), fit_credits=u1 - u0, pred_credits=u2 - u1)

    err = pred - yte
    row = dict(table="diamonds", effort=a.effort, seed=a.seed, n_train=len(ytr), n_test=len(yte),
               mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
               median_abs_err=float(np.median(np.abs(err))), **info)
    os.makedirs(os.path.join(RESULTS, "preds"), exist_ok=True)
    pd.DataFrame({"row": Xte.index, "y": yte, "pred": pred}).to_parquet(
        os.path.join(RESULTS, "preds", f"diamonds_{a.effort}_s{a.seed}.parquet"))
    open(os.path.join(RESULTS, "diamonds.jsonl"), "a").write(json.dumps(row) + "\n")
    print(row)


if __name__ == "__main__":
    main()
