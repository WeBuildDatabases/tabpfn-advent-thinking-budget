import os, re, time, json, pandas as pd, tabpfn_client as tc
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss
from tabpfn_client import TabPFNClassifier
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "fit_test_result.json")
tc.set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
def used(): return int(re.search(r"used (\d+)", tc.get_api_usage()).group(1))
X=pd.read_csv("data/secom.data",sep=r"\s+",header=None)
y=(pd.read_csv("data/secom_labels.data",sep=r"\s+",header=None)[0]==1).astype(int).values
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=0)
print(X.shape,y.mean()); out={}
def run(name,**kw):
    u0=used(); t=time.time(); m=TabPFNClassifier(model_path="v4_default",**kw); m.fit(Xtr,ytr); tf=time.time()-t
    u1=used(); t=time.time(); p=m.predict_proba(Xte)[:,1]; tp=time.time()-t; time.sleep(5); u2=used()
    out[name]=dict(fit_s=round(tf,1),pred_s=round(tp,1),fit_credits=u1-u0,pred_credits=u2-u1,auc=round(roc_auc_score(yte,p),4),logloss=round(log_loss(yte,p),4))
    print(name,out[name],flush=True); json.dump(out,open(OUT,"w"),indent=1)
run("off")
run("micro",thinking_effort="micro",thinking_metric="roc_auc")
