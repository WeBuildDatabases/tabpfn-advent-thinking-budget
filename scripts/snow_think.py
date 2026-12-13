import sys, os, json, time, re
sys.path.insert(0, "src")
import duckdb, numpy as np, pandas as pd, tabpfn_client as tc
from run_experiments import FEATURE_SETS, cls_metrics
FEATS = FEATURE_SETS["no_climn"]; effort = sys.argv[1]; dates = sys.argv[2:]
tc.set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
used = lambda: int(re.search(r"used (\d+)", tc.get_api_usage()).group(1))
RESULTS = os.environ.get("THINKING_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
OUT = os.path.join(RESULTS, "snow_stale.jsonl")
con = duckdb.connect(); num = ", ".join(f"CAST({c} AS FLOAT) AS {c}" for c in FEATS)
hist = con.sql(f"SELECT y_snow::TINYINT y_snow, {num} FROM 'data/features.parquet' WHERE split='train' ORDER BY ID, t").df()
h = hist.iloc[np.random.default_rng(0).permutation(len(hist))[:100_000]]
cur = con.sql(f"SELECT ID, t, y_snow::TINYINT y_snow, snwd_lag7, {num} FROM 'data/features.parquet' WHERE split='test'").df(); cur["t"] = pd.to_datetime(cur["t"])
for d in dates:
    D = pd.Timestamp(d); ev = cur[(cur.t > D) & (cur.t <= D + pd.Timedelta(days=7))].reset_index(drop=True)
    c = cur[(cur.t <= D) & (cur.t > D - pd.Timedelta(days=21))]; ctx = pd.concat([c[["y_snow", *FEATS]], h])
    u0 = used(); t0 = time.time()
    est = tc.TabPFNClassifier(model_path="v4_default", thinking_effort=effort, thinking_metric="log_loss", random_state=0)
    est.fit(ctx[FEATS], ctx.y_snow.to_numpy()); fit_s = time.time() - t0; time.sleep(5); u1 = used()
    t0 = time.time(); p = est.predict_proba(ev[FEATS])[:, 1]; pred_s = time.time() - t0; time.sleep(5); u2 = used()
    m = cls_metrics(ev.y_snow.to_numpy(), p, ev.snwd_lag7.to_numpy(dtype=float), 25)
    row = dict(date=d, model=f"think_{effort}_r21", lag=0, n_ctx=len(ctx), n_eval=len(ev), fit_s=round(fit_s, 1), pred_s=round(pred_s, 1), fit_credits=u1 - u0, pred_credits=u2 - u1, brier=m["brier"], logloss=m["logloss"], auc=m["auc"], brier_marginal=m["brier_marginal"])
    open(OUT, "a").write(json.dumps(row) + "\n"); print(row, flush=True)
    os.makedirs(os.path.join(RESULTS, "preds"), exist_ok=True)
    pd.DataFrame({"ID": ev.ID, "t": ev.t, "y": ev.y_snow, "p": p}).to_parquet(os.path.join(RESULTS, "preds", f"think_{effort}_{d}.parquet"))
