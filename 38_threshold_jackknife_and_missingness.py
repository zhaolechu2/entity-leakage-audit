from pathlib import Path
import json
import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             matthews_corrcoef, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'phase9_reviewer_diagnostics'; OUT.mkdir(exist_ok=True)
RAW=ROOT/'data_raw'/'dilimap_public'; SEED=20261030; CS=[.001,.01,.1,1,10]

def load(path):
    d=ad.read_h5ad(path); o=d.obs.copy().reset_index(drop=True)
    o['y']=o.DILI_label_binary.map({'DILI':1,'No DILI':0}); o=o[o.y.notna()&o.smiles.notna()]
    gen=AllChem.GetMorganGenerator(radius=2,fpSize=2048); rows=[]; x=[]
    for c,g in o.groupby('compound_name',observed=True):
        m=Chem.MolFromSmiles(str(g.smiles.iloc[0]));
        if m is None: continue
        rows.append({'compound':str(c),'y':int(g.y.iloc[0])}); x.append(gen.GetFingerprintAsNumPy(m))
    return pd.DataFrame(rows),np.asarray(x,np.float32)

tm,X=load(RAW/'training_data_pathways.h5ad'); vm,Xv0=load(RAW/'validation_data_pathways.h5ad')
ext=pd.read_csv(ROOT/'phase4_robustness'/'dilimap_nested_external_predictions.csv')
held=ext[ext.representation.eq('structure')][['compound','y','p']].copy()
idx=vm.reset_index().set_index('compound'); Xv=np.stack([Xv0[int(idx.loc[c,'index'])] for c in held.compound])
y=tm.y.to_numpy(); yv=held.y.to_numpy()

def pipe(): return Pipeline([('scale',StandardScaler()),('clf',LogisticRegression(solver='liblinear',class_weight='balanced',max_iter=3000,random_state=SEED))])
outer=StratifiedKFold(5,shuffle=True,random_state=SEED); oof=np.zeros(len(y))
for fold,(tr,te) in enumerate(outer.split(X,y)):
    gs=GridSearchCV(pipe(),{'clf__C':CS},scoring='roc_auc',cv=StratifiedKFold(4,shuffle=True,random_state=SEED+fold+100),n_jobs=-1)
    gs.fit(X[tr],y[tr]); oof[te]=gs.predict_proba(X[te])[:,1]
fpr,tpr,thr=roc_curve(y,oof); j=tpr-fpr; threshold=float(thr[np.nanargmax(j)])
hard=(held.p.to_numpy()>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(yv,hard).ravel()
threshold_result={'cv_selected_youden_threshold':threshold,'training_oof_auroc':roc_auc_score(y,oof),
 'heldout_balanced_accuracy':balanced_accuracy_score(yv,hard),'heldout_mcc':matthews_corrcoef(yv,hard),
 'heldout_sensitivity':tp/(tp+fn),'heldout_specificity':tn/(tn+fp),'heldout_tp':int(tp),'heldout_fp':int(fp),'heldout_tn':int(tn),'heldout_fn':int(fn)}
(OUT/'cv_selected_threshold.json').write_text(json.dumps(threshold_result,indent=2),encoding='utf-8')

# Delete-one held-out compound analysis for fixed primary predictions.
jk=[]
for i,row in held.reset_index(drop=True).iterrows():
    z=held.drop(held.index[i]); jk.append({'deleted_compound':row.compound,'deleted_label':row.y,'auroc':roc_auc_score(z.y,z.p)})
pd.DataFrame(jk).to_csv(OUT/'heldout_delete_one_compound_jackknife.csv',index=False)

# Identify the two held-out compounds absent from the complete four-dose analysis.
complete=pd.read_csv(ROOT/'phase5_final_robustness'/'dilimap_dose_trajectory_metrics.csv')
# Reconstruct completeness directly from validation observations.
d=ad.read_h5ad(RAW/'validation_data_pathways.h5ad'); o=d.obs.copy(); dose='dose_level' if 'dose_level' in o.columns else ('dose' if 'dose' in o.columns else None)
if dose:
    nlev=o.groupby('compound_name',observed=True)[dose].nunique(); complete_names=set(nlev[nlev>=4].index.astype(str))
    miss=held[~held.compound.isin(complete_names)][['compound','y']]
else:
    miss=pd.DataFrame(columns=['compound','y'])
miss.to_csv(OUT/'heldout_missing_complete_four_dose.csv',index=False)
print(json.dumps(threshold_result,indent=2)); print(pd.DataFrame(jk).auroc.describe().to_string()); print(miss.to_string(index=False))
