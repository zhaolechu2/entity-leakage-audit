from pathlib import Path
import json, warnings
import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore",category=FutureWarning)
warnings.filterwarnings("ignore",category=UserWarning)
warnings.filterwarnings("ignore",category=RuntimeWarning)
ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/"data_raw"/"dilimap_public"; OUT=ROOT/"phase5_final_robustness"; OUT.mkdir(exist_ok=True)
LEVELS=["Low","Middle","Mid-High","High"]
tr=ad.read_h5ad(RAW/"training_data_pathways.h5ad"); va=ad.read_h5ad(RAW/"validation_data_pathways.h5ad"); shared=va.var_names.astype(str).tolist(); tr=tr[:,shared]; va=va[:,shared]
def build(a):
    o=a.obs.copy().reset_index(drop=True); o["row"]=np.arange(len(o)); o["y"]=o.DILI_label_binary.map({"DILI":1,"No DILI":0}); o=o.loc[o.y.notna()]
    X=np.asarray(a.X); rows=[]; reps={l:[] for l in LEVELS}; traj=[]
    for c,g in o.groupby("compound_name",observed=True):
        by={};
        for l in LEVELS:
            q=g.loc[g.dose_level.astype(str).eq(l)]
            if q.empty: break
            by[l]=X[q.row].mean(0)
        if len(by)!=4: continue
        rows.append({"compound":str(c),"y":int(g.y.iloc[0])})
        for l in LEVELS: reps[l].append(by[l])
        traj.append(np.concatenate([by[l] for l in LEVELS]))
    return pd.DataFrame(rows),{l:np.asarray(v,np.float32) for l,v in reps.items()},np.asarray(traj,np.float32)
tm,T,TT=build(tr); vm,V,VV=build(va); keep=~vm.compound.isin(set(tm.compound)); vm=vm.loc[keep].reset_index(drop=True); V={k:x[keep] for k,x in V.items()}; VV=VV[keep]
primary_pred=ROOT/"phase4_robustness"/"dilimap_nested_external_predictions.csv"
if primary_pred.exists():
    primary_compounds=set(pd.read_csv(primary_pred).compound.astype(str))
    keep=vm.compound.astype(str).isin(primary_compounds).to_numpy()
    vm=vm.loc[keep].reset_index(drop=True); V={k:x[keep] for k,x in V.items()}; VV=VV[keep]
T["Mean"]=np.mean(np.stack([T[l] for l in LEVELS]),axis=0); V["Mean"]=np.mean(np.stack([V[l] for l in LEVELS]),axis=0); T["Trajectory"]=TT; V["Trajectory"]=VV
def add_dose_shape(reps):
    cube=np.stack([reps[l] for l in LEVELS],axis=1)
    x=np.arange(len(LEVELS),dtype=np.float32); xc=x-x.mean()
    auc=np.trapezoid(cube,x=x,axis=1)/(x[-1]-x[0])
    slope=np.sum(cube*xc[None,:,None],axis=1)/np.sum(xc**2)
    idx=np.abs(cube).argmax(axis=1)
    signed_max=np.take_along_axis(cube,idx[:,None,:],axis=1)[:,0,:]
    reps["DoseAUC"]=auc.astype(np.float32)
    reps["DoseSlope"]=slope.astype(np.float32)
    reps["DoseMaxAbs"]=signed_max.astype(np.float32)
    reps["DoseShape"]=np.concatenate([auc,slope,signed_max],axis=1).astype(np.float32)
add_dose_shape(T); add_dose_shape(V)
def model(k): return Pipeline([("impute",SimpleImputer(strategy="median")),("select",SelectKBest(f_classif,k=min(k,200))),("scale",StandardScaler()),("clf",LogisticRegression(solver="liblinear",C=.1,class_weight="balanced",max_iter=3000,random_state=20261029))])
rows=[]; y=tm.y.to_numpy(); yv=vm.y.to_numpy()
for representation,X in T.items():
    Xv=V[representation]
    for rep in range(5):
        cv=StratifiedKFold(5,shuffle=True,random_state=20261029+rep); p=np.empty(len(y))
        for a,b in cv.split(X,y): m=model(X.shape[1]); m.fit(X[a],y[a]); p[b]=m.predict_proba(X[b])[:,1]
        hard=(p>=.5).astype(int)
        rows.append({"representation":representation,"evaluation":"compound_cv","repeat":rep,"n":len(y),"auroc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),"brier":brier_score_loss(y,p),"balanced_accuracy":balanced_accuracy_score(y,hard),"mcc":matthews_corrcoef(y,hard)})
    m=model(X.shape[1]); m.fit(X,y); p=m.predict_proba(Xv)[:,1]
    hard=(p>=.5).astype(int)
    rows.append({"representation":representation,"evaluation":"strict_external","repeat":0,"n":len(yv),"auroc":roc_auc_score(yv,p),"average_precision":average_precision_score(yv,p),"brier":brier_score_loss(yv,p),"balanced_accuracy":balanced_accuracy_score(yv,hard),"mcc":matthews_corrcoef(yv,hard)})
res=pd.DataFrame(rows); res.to_csv(OUT/"dilimap_dose_trajectory_metrics.csv",index=False)
summary=res.groupby(["representation","evaluation"]).agg(n_runs=("repeat","size"),auroc_mean=("auroc","mean"),auroc_sd=("auroc","std"),ap_mean=("average_precision","mean"),brier_mean=("brier","mean"),balanced_accuracy_mean=("balanced_accuracy","mean"),mcc_mean=("mcc","mean")).reset_index(); summary.to_csv(OUT/"dilimap_dose_trajectory_summary.csv",index=False)
mag=[]
for cohort,mats,meta in [("training",T,tm),("external",V,vm)]:
    for l in LEVELS:
        v=np.linalg.norm(mats[l],axis=1); a=v[meta.y.to_numpy()==1]; b=v[meta.y.to_numpy()==0]; u,p=mannwhitneyu(a,b,alternative="two-sided"); rb=2*u/(len(a)*len(b))-1
        mag.append({"cohort":cohort,"dose_level":l,"n_dili":len(a),"n_no_dili":len(b),"median_dili":np.median(a),"median_no_dili":np.median(b),"rank_biserial":rb,"p_value":p})
magdf=pd.DataFrame(mag); magdf["fdr_q"]=multipletests(magdf.p_value,method="fdr_bh")[1]
magdf.to_csv(OUT/"dilimap_response_magnitude_by_dose.csv",index=False)
audit={"complete_four_dose_training_compounds":len(tm),"complete_four_dose_external_unseen":len(vm),"trajectory_features":TT.shape[1]}; (OUT/"dilimap_dose_trajectory_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2)); print(summary.to_string(index=False)); print(magdf.to_string(index=False))
