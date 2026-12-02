from pathlib import Path
import json, warnings
import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore",category=FutureWarning)
ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/"data_raw"/"dilimap_public"; O3=ROOT/"phase3_baseline_generalization"; OUT=ROOT/"phase5_final_robustness"; OUT.mkdir(exist_ok=True)
gen=AllChem.GetMorganGenerator(radius=2,fpSize=2048)

def models(kind,nfeat):
    sel=min(300,nfeat)
    prefix=[("impute",SimpleImputer(strategy="median")),("select",SelectKBest(f_classif,k=sel))] if kind=="expression" else []
    return {
      "logistic":Pipeline(prefix+[("scale",StandardScaler()),("clf",LogisticRegression(solver="liblinear",C=.1,class_weight="balanced",max_iter=3000,random_state=20261029))]),
      "random_forest":Pipeline(prefix+[("clf",RandomForestClassifier(n_estimators=500,min_samples_leaf=2,max_features="sqrt",class_weight="balanced",n_jobs=-1,random_state=20261029))]),
      "extra_trees":Pipeline(prefix+[("clf",ExtraTreesClassifier(n_estimators=500,min_samples_leaf=2,max_features="sqrt",class_weight="balanced",n_jobs=-1,random_state=20261029))])}

def evaluate(X,y,Xv,yv,kind,benchmark,endpoint):
    rows=[]
    for name,m in models(kind,X.shape[1]).items():
        for rep in range(5):
            cv=StratifiedKFold(5,shuffle=True,random_state=20261029+rep); p=np.empty(len(y))
            for tr,te in cv.split(X,y): m.fit(X[tr],y[tr]); p[te]=m.predict_proba(X[te])[:,1]
            rows.append({"benchmark":benchmark,"endpoint":endpoint,"representation":kind,"model":name,"evaluation":"compound_cv","repeat":rep,"n":len(y),"auroc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),"brier":brier_score_loss(y,p)})
        m.fit(X,y); p=m.predict_proba(Xv)[:,1]
        rows.append({"benchmark":benchmark,"endpoint":endpoint,"representation":kind,"model":name,"evaluation":"strict_external","repeat":0,"n":len(yv),"auroc":roc_auc_score(yv,p),"average_precision":average_precision_score(yv,p),"brier":brier_score_loss(yv,p)})
    return rows

def dmap(a):
    o=a.obs.copy().reset_index(drop=True); o["row"]=np.arange(len(o)); o["y"]=o.DILI_label_binary.map({"DILI":1,"No DILI":0}); o=o.loc[o.y.notna()&o.smiles.notna()]
    rows=[]; P=[]; F=[]
    for c,g in o.groupby("compound_name",observed=True): rows.append({"compound":str(c),"y":int(g.y.iloc[0])}); P.append(np.asarray(a.X)[g.row].mean(0)); F.append(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(g.smiles.iloc[0])))
    return pd.DataFrame(rows),np.asarray(P,np.float32),np.asarray(F,np.float32)
tr=ad.read_h5ad(RAW/"training_data_pathways.h5ad"); va=ad.read_h5ad(RAW/"validation_data_pathways.h5ad"); shared=va.var_names.astype(str).tolist(); tr=tr[:,shared]; va=va[:,shared]
tm,P,F=dmap(tr); vm,Pv,Fv=dmap(va); keep=~vm.compound.isin(set(tm.compound)); vm,Pv,Fv=vm.loc[keep],Pv[keep],Fv[keep]
rows=evaluate(P,tm.y.to_numpy(),Pv,vm.y.to_numpy(),"expression","DILImap","DILI")+evaluate(F,tm.y.to_numpy(),Fv,vm.y.to_numpy(),"structure","DILImap","DILI")

# Rat expression: TG high-dose signatures versus unseen DrugMatrix compound means.
tz=np.load(O3/"tggates_highdose_log2fc.npz",allow_pickle=False); TX=tz["X"]; genes=tz["genes"].astype(str); tmeta=pd.read_csv(O3/"tggates_highdose_signature_metadata.csv")
dz=np.load(O3/"drugmatrix_strict_control_log2fc.npz",allow_pickle=True); D=dz["X"][:,pd.Index(dz["genes"].astype(str)).get_indexer(genes)]; dm=pd.read_csv(O3/"drugmatrix_strict_control_signature_metadata.csv"); dm["row"]=np.arange(len(dm))
drows=[]; DX=[]
for k,g in dm.groupby("key"):
    if k in set(tmeta.key): continue
    drows.append({"key":k,"hypertrophy":int(g.hypertrophy.iloc[0]),"necrosis":int(g.necrosis.iloc[0])}); DX.append(D[g.row].mean(0))
dmcomp=pd.DataFrame(drows); DX=np.asarray(DX,np.float32)
for e in ["hypertrophy","necrosis"]: rows+=evaluate(TX,tmeta[e].to_numpy(),DX,dmcomp[e].to_numpy(),"expression","TG-GATEs_to_DrugMatrix",e)

res=pd.DataFrame(rows); res.to_csv(OUT/"model_family_metrics.csv",index=False)
summary=res.groupby(["benchmark","endpoint","representation","model","evaluation"]).agg(n_runs=("repeat","size"),auroc_mean=("auroc","mean"),auroc_sd=("auroc","std"),ap_mean=("average_precision","mean"),brier_mean=("brier","mean")).reset_index(); summary.to_csv(OUT/"model_family_summary.csv",index=False)
audit={"models":["logistic","random_forest","extra_trees"],"cv":"5 repeats x 5 folds at compound level"}; (OUT/"model_family_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2)); print(summary.to_string(index=False))
