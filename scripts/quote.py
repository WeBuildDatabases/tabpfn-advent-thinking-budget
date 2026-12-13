import os, numpy as np, tabpfn_client as tc
tc.set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
print(tc.get_api_usage())
shapes={"secom 1.2k x590":(1253,590,314),"10k x30":(10000,30,5000),"100k x30":(100000,30,20000),"snow 100k x40":(100000,40,20000),"1M x30":(1000000,30,20000)}
for name,(n,f,nt) in shapes.items():
    Xtr=np.empty((n,f),dtype=np.float32); Xte=np.empty((nt,f),dtype=np.float32)
    row=[name]
    try:
        r=tc.estimate_cost(Xtr,Xte,model_version="v4",operation="predict"); row.append(f"plain predict={r.estimated_cost:,}")
    except Exception as e: row.append(f"plain ERR {str(e)[:80]}")
    for eff in ["micro","mini","low","medium","high"]:
        try:
            r=tc.estimate_cost(Xtr,model_version="v4",operation="thinking_fit",thinking_effort=eff); row.append(f"{eff}={r.estimated_cost:,}")
        except Exception as e: row.append(f"{eff} ERR {str(e)[:80]}")
    try:
        r=tc.estimate_cost(Xtr,Xte,model_version="v4",operation="thinking_predict"); row.append(f"think predict={r.estimated_cost:,}"); last=r
    except Exception as e: row.append(f"tp ERR {str(e)[:120]}")
    print(" | ".join(row))
print(last)
