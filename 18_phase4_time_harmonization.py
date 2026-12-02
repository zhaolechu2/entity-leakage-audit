from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
PER=ROOT/"data_raw"/"rat_liver_unified_zenodo"/"extracted"/"per_source"
OUT3=ROOT/"phase3_baseline_generalization"; OUT=ROOT/"phase4_robustness"; OUT.mkdir(exist_ok=True)
def norm(x): return re.sub(r"[^a-z0-9%+]","",str(x).casefold())

labels=pd.read_csv(ROOT/"phase0_feasibility_audit"/"compound_endpoint_matrix.csv"); labels["key"]=labels.COMPOUND_NAME.map(norm)
struct=pd.read_csv(ROOT/"phase1_structure_space_audit"/"tggates_eligible_structure_clusters.csv"); struct["key"]=struct.compound_name.map(norm)

def tg_signatures(time):
    z=np.load(PER/"tggates_repeat_expr.npz",allow_pickle=False); X=z["expr"].T; genes=z["gene_ids"].astype(str)
    m=pd.read_csv(PER/"tggates_repeat_metadata.tsv",sep="\t"); m["row"]=np.arange(len(m)); m["key"]=m.drug.map(norm)
    rows=[]; sig=[]
    for key,g in m.loc[m.time.eq(time)].groupby("key"):
        c=g.loc[g.dose_level.eq("Control")]; h=g.loc[g.dose_level.eq("High")]
        if len(c)==1 and len(h)==1:
            rows.append({"key":key,"compound":h.drug.iloc[0],"sig_row":len(sig)}); sig.append(X[h.row.iloc[0]]-X[c.row.iloc[0]])
    meta=pd.DataFrame(rows).merge(labels,on="key",validate="one_to_one")
    return meta,np.asarray(sig,np.float32)[meta.sig_row.to_numpy()],genes

dmz=np.load(OUT3/"drugmatrix_strict_control_log2fc.npz",allow_pickle=True); DX=dmz["X"]; dg=dmz["genes"].astype(str)
dm=pd.read_csv(OUT3/"drugmatrix_strict_control_signature_metadata.csv"); dm["row"]=np.arange(len(dm))

def model(): return Pipeline([("impute",SimpleImputer(strategy="median")),
    ("select",SelectKBest(f_classif,k=200)),("scale",StandardScaler()),
    ("clf",LogisticRegression(solver="liblinear",C=.1,class_weight="balanced",max_iter=2000,random_state=20261029))])

rows=[]
for tg_time in ["4 day","15 day","29 day"]:
    tm,TX,tg=tg_signatures(tg_time); order=pd.Index(dg).get_indexer(tg); D=DX[:,order]
    for dm_window,mask in [("5 d",dm.duration.eq("5 d")),("all",np.ones(len(dm),dtype=bool))]:
        z=dm.loc[mask].copy(); Z=D[mask]
        for endpoint in ["hypertrophy","necrosis"]:
            mdl=model(); mdl.fit(TX,tm[endpoint].astype(int)); p=mdl.predict_proba(Z)[:,1]
            q=pd.DataFrame({"key":z.key,"y":z[endpoint].astype(int),"p":p}).groupby("key",as_index=False).agg(y=("y","first"),p=("p","mean"))
            if q.y.nunique()<2: continue
            rows.append({"tg_time":tg_time,"dm_window":dm_window,"endpoint":endpoint,
                         "tg_compounds":len(tm),"dm_compounds":len(q),"positive":int(q.y.sum()),
                         "negative":int((1-q.y).sum()),"auroc":roc_auc_score(q.y,q.p),
                         "average_precision":average_precision_score(q.y,q.p),"brier":brier_score_loss(q.y,q.p)})
res=pd.DataFrame(rows); res.to_csv(OUT/"time_harmonization_metrics.csv",index=False)
audit={"primary_time_match":"TG-GATEs 4 day to DrugMatrix 5 d","comparators":["15 day","29 day"]}
(OUT/"time_harmonization_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2)); print(res.to_string(index=False))
