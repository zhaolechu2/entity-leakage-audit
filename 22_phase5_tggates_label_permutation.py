from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]; O3=ROOT/"phase3_baseline_generalization"; OUT=ROOT/"phase5_final_robustness"; OUT.mkdir(exist_ok=True); RNG=np.random.default_rng(20261029)
z=np.load(O3/"tggates_highdose_log2fc.npz",allow_pickle=False); X=z["X"]; meta=pd.read_csv(O3/"tggates_highdose_signature_metadata.csv")
def score(y,seed):
    cv=StratifiedKFold(5,shuffle=True,random_state=seed); p=np.empty(len(y))
    for tr,te in cv.split(X,y):
        m=Pipeline([("impute",SimpleImputer(strategy="median")),("select",SelectKBest(f_classif,k=200)),("scale",StandardScaler()),("clf",LogisticRegression(solver="liblinear",C=.1,class_weight="balanced",max_iter=2000,random_state=seed))])
        m.fit(X[tr],y[tr]); p[te]=m.predict_proba(X[te])[:,1]
    return roc_auc_score(y,p)
rows=[]
for endpoint in ["hypertrophy","necrosis","cytoplasmic_vacuolization","any_nonspontaneous_29d_liver_finding"]:
    y=meta[endpoint].astype(int).to_numpy()
    for rep in range(10): rows.append({"endpoint":endpoint,"analysis":"observed","iteration":rep,"auroc":score(y,20261029+rep)})
    for perm in range(100): rows.append({"endpoint":endpoint,"analysis":"label_permutation","iteration":perm,"auroc":score(RNG.permutation(y),40261029+perm)})
res=pd.DataFrame(rows); res.to_csv(OUT/"tggates_label_permutation_metrics.csv",index=False)
summary=res.groupby(["endpoint","analysis"]).agg(n=("auroc","size"),mean=("auroc","mean"),sd=("auroc","std"),q025=("auroc",lambda x:x.quantile(.025)),q975=("auroc",lambda x:x.quantile(.975))).reset_index()
obs=summary.loc[summary.analysis.eq("observed"),["endpoint","mean"]].rename(columns={"mean":"observed_mean"}); null=summary.loc[summary.analysis.eq("label_permutation"),["endpoint","mean","q975"]].rename(columns={"mean":"null_mean","q975":"null_q975"}); comp=obs.merge(null,on="endpoint"); comp["exceeds_null_q975"]=comp.observed_mean>comp.null_q975; comp.to_csv(OUT/"tggates_label_permutation_decision.csv",index=False)
summary.to_csv(OUT/"tggates_label_permutation_summary.csv",index=False)
audit={"permutations":100,"permutation_unit":"compound","feature_selection":"inside each fold"}; (OUT/"tggates_label_permutation_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2)); print(summary.to_string(index=False)); print(comp.to_string(index=False))
