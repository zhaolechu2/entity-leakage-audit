from pathlib import Path
import json
import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/"data_raw"/"dilimap_public"; O4=ROOT/"phase4_robustness"; OUT=ROOT/"phase5_final_robustness"; OUT.mkdir(exist_ok=True)
pred=pd.read_csv(O4/"dilimap_nested_external_predictions.csv")
tr=ad.read_h5ad(RAW/"training_data_pathways.h5ad").obs; va=ad.read_h5ad(RAW/"validation_data_pathways.h5ad").obs
gen=AllChem.GetMorganGenerator(radius=2,fpSize=2048)
train=tr[["compound_name","smiles"]].dropna().drop_duplicates("compound_name"); valid=va[["compound_name","smiles"]].dropna().drop_duplicates("compound_name")
tfp=[gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in train.smiles]
sim={r.compound_name:max(DataStructs.TanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(r.smiles)),x) for x in tfp) for r in valid.itertuples() if r.compound_name not in set(train.compound_name)}
pred["max_tanimoto"]=pred.compound.map(sim); pred["confidence"]=2*np.abs(pred.p-.5); pred["correct"]=((pred.p>=.5).astype(int)==pred.y).astype(int); pred["absolute_error"]=np.abs(pred.y-pred.p)
pred.to_csv(OUT/"dilimap_external_predictions_with_applicability.csv",index=False)

bins=[]; selective=[]; associations=[]
for representation,z in pred.groupby("representation"):
    z=z.dropna(subset=["max_tanimoto"]).copy(); z["similarity_tertile"]=pd.qcut(z.max_tanimoto,3,labels=["low","middle","high"],duplicates="drop")
    for level,g in z.groupby("similarity_tertile",observed=True):
        row={"representation":representation,"similarity_tertile":str(level),"n":len(g),"n_positive":int(g.y.sum()),"median_similarity":g.max_tanimoto.median(),"accuracy":accuracy_score(g.y,g.p>=.5),"brier":brier_score_loss(g.y,g.p)}
        row["auroc"]=roc_auc_score(g.y,g.p) if g.y.nunique()>1 else np.nan; row["average_precision"]=average_precision_score(g.y,g.p) if g.y.nunique()>1 else np.nan; bins.append(row)
    for retained in [.25,.5,.75,1.0]:
        n=max(2,int(np.ceil(len(z)*retained))); g=z.nlargest(n,"confidence")
        selective.append({"representation":representation,"retained_fraction":retained,"n":len(g),"confidence_threshold":g.confidence.min(),"accuracy":accuracy_score(g.y,g.p>=.5),"auroc":roc_auc_score(g.y,g.p) if g.y.nunique()>1 else np.nan,"brier":brier_score_loss(g.y,g.p)})
    for outcome in ["absolute_error","correct","confidence"]:
        rho,p=spearmanr(z.max_tanimoto,z[outcome]); associations.append({"representation":representation,"outcome":outcome,"spearman_rho":rho,"p_value":p,"n":len(z)})
pd.DataFrame(bins).to_csv(OUT/"dilimap_similarity_tertile_performance.csv",index=False)
pd.DataFrame(selective).to_csv(OUT/"dilimap_selective_prediction.csv",index=False)
pd.DataFrame(associations).to_csv(OUT/"dilimap_applicability_associations.csv",index=False)
audit={"applicability_measure":"maximum Morgan radius-2 Tanimoto to any training compound","similarity_bins":"external-set tertiles","selective_ranking":"distance from probability 0.5"}; (OUT/"dilimap_applicability_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2)); print(pd.DataFrame(bins).to_string(index=False)); print(pd.DataFrame(selective).to_string(index=False)); print(pd.DataFrame(associations).to_string(index=False))
