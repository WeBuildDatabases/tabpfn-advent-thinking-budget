"""Staleness check: same model, context cut at D (fresh) or D-7/D-14 (stale), same eval rows T in (D, D+7].
Run from the root of the contest 1 repo (will_it_snow_for_the_holidays_2026-). --model lightgbm|tabpfn4|quote"""
import sys, os, json, time, re, argparse
sys.path.insert(0, "src")
import duckdb, numpy as np, pandas as pd
from run_experiments import FEATURE_SETS, cls_metrics
FEATS = FEATURE_SETS["no_climn"]
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
ap.add_argument("--dates", nargs="+", default=["2024-12-01","2024-12-18","2025-01-01","2025-01-15","2025-02-01","2025-02-15"])
ap.add_argument("--recent", type=int, default=0); ap.add_argument("--tag", default=""); ap.add_argument("--lags", nargs="+", type=int, default=[0, 7, 14]); ap.add_argument("--nhist", type=int, default=100_000)
a = ap.parse_args()
RESULTS = os.environ.get("THINKING_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
OUT = os.path.join(RESULTS, "snow_stale.jsonl")
con = duckdb.connect(); num = ", ".join(f"CAST({c} AS FLOAT) AS {c}" for c in FEATS)
hist = con.sql(f"SELECT y_snow::TINYINT y_snow, {num} FROM 'data/features.parquet' WHERE split='train' ORDER BY ID, t").df()
h = hist.iloc[np.random.default_rng(0).permutation(len(hist))[:a.nhist]]
cur = con.sql(f"SELECT ID, t, y_snow::TINYINT y_snow, snwd_lag7, {num} FROM 'data/features.parquet' WHERE split='test'").df()
cur["t"] = pd.to_datetime(cur["t"])
if a.model != "lightgbm":
    import tabpfn_client as tc
    tc.set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
    used = lambda: int(re.search(r"used (\d+)", tc.get_api_usage()).group(1))
done = set()
if os.path.exists(OUT): done = {(r["date"], r["model"], r["lag"]) for r in map(json.loads, open(OUT))}
tot = 0
for d in a.dates:
    D = pd.Timestamp(d); ev = cur[(cur.t > D) & (cur.t <= D + pd.Timedelta(days=7))].reset_index(drop=True)
    for lag in a.lags:
        c = cur[cur.t <= D - pd.Timedelta(days=lag)]; c = c[c.t > D - pd.Timedelta(days=lag + a.recent)] if a.recent else c; ctx = pd.concat([c[["y_snow", *FEATS]], h])
        if a.model == "quote":
            q = tc.estimate_cost(ctx[FEATS], ev[FEATS], model_version="v4").estimated_cost; tot += q
            print(d, lag, len(ctx), len(ev), f"{q:,}"); continue
        if (d, a.model + a.tag, lag) in done: continue
        info = {}
        t0 = time.time()
        if a.model == "lightgbm":
            import lightgbm as lgb
            est = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=127, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
            est.fit(ctx[FEATS], ctx.y_snow); p = est.predict_proba(ev[FEATS])[:, 1]
        else:
            u0 = used(); est = tc.TabPFNClassifier(model_path="v4_default", random_state=0); est.fit(ctx[FEATS], ctx.y_snow.to_numpy()); p = est.predict_proba(ev[FEATS])[:, 1]; time.sleep(3); info["credits"] = used() - u0
        m = cls_metrics(ev.y_snow.to_numpy(), p, ev.snwd_lag7.to_numpy(dtype=float), 25)
        row = dict(date=d, model=a.model + a.tag, lag=lag, n_ctx=len(ctx), n_cur=len(c), n_eval=len(ev), secs=round(time.time() - t0, 1), brier=m["brier"], logloss=m["logloss"], auc=m["auc"], brier_marginal=m["brier_marginal"], **info)
        open(OUT, "a").write(json.dumps(row) + "\n"); print(row, flush=True)
        os.makedirs(os.path.join(RESULTS, "preds"), exist_ok=True)
        pd.DataFrame({"ID": ev.ID, "t": ev.t, "y": ev.y_snow, "p": p}).to_parquet(os.path.join(RESULTS, "preds", f"stale_{d}_{a.model}{a.tag}_{lag}.parquet"))
if a.model == "quote": print("total", f"{tot:,}")
