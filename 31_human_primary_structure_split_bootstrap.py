from pathlib import Path
import json, warnings

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore', category=FutureWarning)
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data_raw'/'dilimap_public'; P4=ROOT/'phase4_robustness'; P5=ROOT/'phase5_final_robustness'
OUT=ROOT/'phase6_human_primary'; OUT.mkdir(exist_ok=True)
SEED=20261030

train=ad.read_h5ad(RAW/'training_data_pathways.h5ad')
valid=ad.read_h5ad(RAW/'validation_data_pathways.h5ad')
shared=valid.var_names.astype(str).tolist(); train,valid=train[:,shared],valid[:,shared]
gen=AllChem.GetMorganGenerator(radius=2,fpSize=2048)

def aggregate(a):
    obs=a.obs.copy().reset_index(drop=True); obs['row']=np.arange(len(obs)); obs['y']=obs.DILI_label_binary.map({'DILI':1,'No DILI':0})
    obs=obs.loc[obs.y.notna() & obs.smiles.notna() & obs.smiles.astype(str).str.len().gt(0)]
    X=np.asarray(a.X); meta=[]; P=[]; F=[]; bitfps=[]
    for compound,g in obs.groupby('compound_name',observed=True):
        smi=str(g.smiles.iloc[0]); mol=Chem.MolFromSmiles(smi)
        if mol is None: continue
        can=Chem.MolToSmiles(mol,canonical=True); scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False)
        if not scaffold: scaffold='ACYCLIC::'+can
        meta.append({'compound':str(compound),'y':int(g.y.iloc[0]),'smiles':can,'scaffold':scaffold})
        P.append(X[g.row.to_numpy()].mean(axis=0)); F.append(gen.GetFingerprintAsNumPy(mol)); bitfps.append(gen.GetFingerprint(mol))
    return pd.DataFrame(meta),np.asarray(P,np.float32),np.asarray(F,np.float32),bitfps

tm,P,F,fps=aggregate(train); vm,Pv,Fv,vfps=aggregate(valid)
keep=~vm.compound.isin(set(tm.compound)); vm,Pv,Fv=vm.loc[keep].reset_index(drop=True),Pv[keep],Fv[keep]

def butina_groups(fps, similarity_cutoff=.40):
    d=[]
    for i in range(1,len(fps)):
        sims=DataStructs.BulkTanimotoSimilarity(fps[i],fps[:i]); d.extend([1-x for x in sims])
    clusters=Butina.ClusterData(d,len(fps),1-similarity_cutoff,isDistData=True,reordering=True)
    groups=np.empty(len(fps),int)
    for cid,cluster in enumerate(clusters):
        for idx in cluster: groups[idx]=cid
    return groups,clusters

cluster_groups,clusters=butina_groups(fps,.40)
scaffold_groups=pd.factorize(tm.scaffold)[0]

def spec(kind):
    if kind=='pathway':
        pipe=Pipeline([('impute',SimpleImputer(strategy='median')),('select',SelectKBest(f_classif)),('scale',StandardScaler()),('clf',LogisticRegression(solver='liblinear',class_weight='balanced',max_iter=3000,random_state=SEED))])
        grid={'select__k':[50,100,200,'all'],'clf__C':[.01,.1,1,10]}
    else:
        pipe=Pipeline([('scale',StandardScaler()),('clf',LogisticRegression(solver='liblinear',class_weight='balanced',max_iter=3000,random_state=SEED))])
        grid={'clf__C':[.001,.01,.1,1,10]}
    return pipe,grid

rows=[]; preds=[]; tuning=[]; y=tm.y.to_numpy()
for split_name,groups in [('scaffold_grouped',scaffold_groups),('butina_cluster_grouped',cluster_groups)]:
    for kind,X in [('pathway',P),('structure',F)]:
        pipe,grid=spec(kind)
        for rep in range(5):
            outer=StratifiedGroupKFold(5,shuffle=True,random_state=SEED+rep)
            oof=np.full(len(y),np.nan)
            for fold,(tr,te) in enumerate(outer.split(X,y,groups)):
                inner=StratifiedGroupKFold(4,shuffle=True,random_state=SEED+100+rep*10+fold)
                gs=GridSearchCV(pipe,grid,scoring='roc_auc',cv=inner,n_jobs=-1,refit=True,error_score=np.nan)
                gs.fit(X[tr],y[tr],groups=groups[tr]); oof[te]=gs.predict_proba(X[te])[:,1]
                tuning.append({'split':split_name,'representation':kind,'repeat':rep,'fold':fold,'best_score':gs.best_score_,'best_params':json.dumps(gs.best_params_)})
            ok=np.isfinite(oof)
            rows.append({'split':split_name,'representation':kind,'repeat':rep,'n':int(ok.sum()),'n_groups':int(pd.Series(groups).nunique()),'auroc':roc_auc_score(y[ok],oof[ok]),'average_precision':average_precision_score(y[ok],oof[ok]),'brier':brier_score_loss(y[ok],oof[ok])})
            for c,yy,pred in zip(tm.compound[ok],y[ok],oof[ok]): preds.append({'split':split_name,'representation':kind,'repeat':rep,'compound':c,'y':yy,'p':pred})

metrics=pd.DataFrame(rows); metrics.to_csv(OUT/'structure_aware_cv_metrics.csv',index=False)
pd.DataFrame(preds).to_csv(OUT/'structure_aware_cv_predictions.csv',index=False)
pd.DataFrame(tuning).to_csv(OUT/'structure_aware_cv_tuning.csv',index=False)
summary=metrics.groupby(['split','representation']).agg(n_runs=('repeat','size'),n_compounds=('n','max'),n_groups=('n_groups','max'),auroc_mean=('auroc','mean'),auroc_sd=('auroc','std'),ap_mean=('average_precision','mean'),ap_sd=('average_precision','std'),brier_mean=('brier','mean'),brier_sd=('brier','std')).reset_index()
summary.to_csv(OUT/'structure_aware_cv_summary.csv',index=False)

def boot_metrics(g,B=5000,seed=SEED):
    rng=np.random.default_rng(seed); arr=[]; n=len(g)
    for _ in range(B):
        z=g.iloc[rng.integers(0,n,n)]
        if z.y.nunique()<2: continue
        arr.append([roc_auc_score(z.y,z.p),average_precision_score(z.y,z.p),brier_score_loss(z.y,z.p),accuracy_score(z.y,z.p>=.5)])
    a=np.asarray(arr)
    point=[roc_auc_score(g.y,g.p),average_precision_score(g.y,g.p),brier_score_loss(g.y,g.p),accuracy_score(g.y,g.p>=.5)]
    out={}
    for j,m in enumerate(['auroc','average_precision','brier','accuracy']):
        out[m]=point[j]; out[m+'_lo']=np.quantile(a[:,j],.025); out[m+'_hi']=np.quantile(a[:,j],.975)
    out['successful_bootstraps']=len(a); return out

ext=pd.read_csv(P4/'dilimap_nested_external_predictions.csv')
overall=[]
for rep,g in ext.groupby('representation'):
    r={'analysis':'primary_nested_external','representation':rep,'subset':'all','n':len(g),'n_positive':int(g.y.sum())}; r.update(boot_metrics(g,5000,SEED+(0 if rep=='structure' else 1))); overall.append(r)
pd.DataFrame(overall).to_csv(OUT/'primary_external_bootstrap.csv',index=False)

app=pd.read_csv(P5/'dilimap_external_predictions_with_applicability.csv')
app_rows=[]
for rep,z in app.groupby('representation'):
    z=z.dropna(subset=['max_tanimoto']).copy(); z['similarity_tertile']=pd.qcut(z.max_tanimoto,3,labels=['low','middle','high'],duplicates='drop')
    for level,g in z.groupby('similarity_tertile',observed=True):
        r={'analysis':'similarity_tertile','representation':rep,'subset':str(level),'n':len(g),'n_positive':int(g.y.sum()),'median_similarity':g.max_tanimoto.median()}; r.update(boot_metrics(g,3000,SEED+len(app_rows))); app_rows.append(r)
    for retained in [.25,.50,.75,1.0]:
        n=max(2,int(np.ceil(len(z)*retained))); g=z.nlargest(n,'confidence')
        r={'analysis':'selective_prediction','representation':rep,'subset':f'{retained:.2f}','n':len(g),'n_positive':int(g.y.sum()),'median_similarity':g.max_tanimoto.median()}; r.update(boot_metrics(g,3000,SEED+100+len(app_rows))); app_rows.append(r)
pd.DataFrame(app_rows).to_csv(OUT/'applicability_bootstrap_intervals.csv',index=False)

# Quantile-bin calibration curve for the fixed primary structure model.
g=ext[ext.representation=='structure'].copy(); g['bin']=pd.qcut(g.p,5,labels=False,duplicates='drop')
curve=g.groupby('bin').agg(n=('y','size'),mean_predicted_probability=('p','mean'),observed_fraction=('y','mean'),min_probability=('p','min'),max_probability=('p','max')).reset_index()
curve.to_csv(OUT/'primary_structure_calibration_curve.csv',index=False)

specification=pd.DataFrame([
 ['Primary endpoint','Human DILI','DILImap binary DILI label'],
 ['Training set','158 compounds','Compound-aggregated DILImap training data'],
 ['Held-out validation set','39 compounds','Name-unseen DILImap blind-validation compounds with complete pathway and structure data'],
 ['Lead representation','Chemical structure','Morgan radius-2, 2048-bit fingerprint'],
 ['Lead model','Logistic regression','Class-weighted; C selected within training data'],
 ['Internal validation','Repeated nested compound-level CV','5 repeats x 5 outer folds; 4-fold inner tuning'],
 ['Chemical-space sensitivity','Scaffold and Butina-cluster grouped CV','Groups retained across inner and outer folds'],
 ['Lead held-out metric','AUROC','Average precision, Brier score and calibration are secondary'],
 ['Exploratory analyses','Pathway, dose representation, applicability','Retrospectively organized benchmark analyses'],
 ['Independent stress test','TG-GATEs to DrugMatrix','Rat cross-database analysis reported in supplementary material'],
],columns=['Item','Designated reporting choice','Operational definition'])
specification.to_csv(OUT/'primary_analysis_specification.csv',index=False)

audit={'seed':SEED,'n_training':len(tm),'n_external':len(vm),'n_scaffolds':int(pd.Series(scaffold_groups).nunique()),'n_butina_clusters':int(pd.Series(cluster_groups).nunique()),'butina_similarity_cutoff':.40,'acyclic_scaffold_rule':'compound-specific canonical SMILES','external_bootstrap_replicates':5000,'applicability_bootstrap_replicates':3000}
(OUT/'phase6_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(json.dumps(audit,indent=2)); print(summary.to_string(index=False)); print(pd.DataFrame(overall).to_string(index=False))
