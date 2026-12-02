from pathlib import Path
import json
import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT=Path(__file__).resolve().parents[1]
P6=ROOT/'phase6_human_primary'; P9=ROOT/'phase9_reviewer_diagnostics'; P9.mkdir(exist_ok=True)
SEED=20261030
manifest=pd.read_csv(P9/'heldout_compound_manifest.csv')

# Reconstruct training compound metadata from the saved structure-aware prediction roster.
pred=pd.read_csv(P6/'structure_aware_cv_predictions.csv')
roster=pred[['compound','y']].drop_duplicates().sort_values('compound').reset_index(drop=True)
# Recover the exact DILImap structures used by the main model.
d=ad.read_h5ad(ROOT/'data_raw'/'dilimap_public'/'training_data_pathways.h5ad')
chem=d.obs[['compound_name','smiles']].dropna().drop_duplicates('compound_name').rename(columns={'compound_name':'compound'})
smicol='smiles'
roster=roster.merge(chem,on='compound',how='left')
if roster[smicol].isna().any(): raise ValueError('Missing training SMILES')
gen=AllChem.GetMorganGenerator(radius=2,fpSize=2048)
mols=[Chem.MolFromSmiles(s) for s in roster[smicol].astype(str)]
fps=[gen.GetFingerprint(m) for m in mols]
scaffolds=[]
for m,s in zip(mols,roster[smicol].astype(str)):
    x=MurckoScaffold.MurckoScaffoldSmiles(mol=m,includeChirality=False)
    scaffolds.append(x if x else 'ACYCLIC::'+s)
scaffold_groups=pd.factorize(scaffolds)[0]

dist=[]
for i in range(1,len(fps)):
    dist.extend([1-v for v in DataStructs.BulkTanimotoSimilarity(fps[i],fps[:i])])
clusters=Butina.ClusterData(dist,len(fps),.60,isDistData=True,reordering=True)
butina_groups=np.empty(len(fps),int)
for cid,cl in enumerate(clusters):
    for i in cl: butina_groups[i]=cid

rows=[]
for split_name,groups in [('scaffold_grouped',scaffold_groups),('butina_cluster_grouped',butina_groups)]:
  for rep in range(5):
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=SEED+rep)
    for fold,(tr,te) in enumerate(cv.split(np.zeros(len(roster)),roster.y,groups)):
      for i in te:
        mx=max(DataStructs.BulkTanimotoSimilarity(fps[i],[fps[j] for j in tr]))
        rows.append({'split':split_name,'repeat':rep,'fold':fold,'compound':roster.compound.iloc[i],
                     'y':roster.y.iloc[i],'max_training_tanimoto':mx})
near=pd.DataFrame(rows)
near.to_csv(P9/'outer_fold_nearest_neighbor_similarity.csv',index=False)
out=[]
for (sp,rep),g in near.groupby(['split','repeat']):
    q=g.merge(pred[(pred.split==sp)&(pred.representation=='structure')& (pred.repeat==rep)][['compound','p']],on='compound')
    for label,mask in [('all',np.ones(len(q),bool)),('similarity_le_0.40',q.max_training_tanimoto.le(.40)),
                       ('similarity_gt_0.40',q.max_training_tanimoto.gt(.40))]:
        z=q.loc[mask]; auc=np.nan if z.y.nunique()<2 else roc_auc_score(z.y,z.p)
        out.append({'split':sp,'repeat':rep,'subset':label,'n':len(z),'fraction':len(z)/len(q),'auroc':auc})
pd.DataFrame(out).to_csv(P9/'nearest_neighbor_stratified_cv.csv',index=False)

summary={'n_scaffolds':int(pd.Series(scaffold_groups).nunique()),
 'n_scaffold_singletons':int((pd.Series(scaffold_groups).value_counts()==1).sum()),
 'n_acyclic_compounds':int(sum(str(x).startswith('ACYCLIC::') for x in scaffolds)),
 'n_butina_clusters_cutoff_0.40':len(clusters),
 'n_butina_singletons_cutoff_0.40':int(sum(len(c)==1 for c in clusters)),
 'butina_test_fraction_with_neighbor_gt_0.40':float(near.loc[near.split.eq('butina_cluster_grouped'),'max_training_tanimoto'].gt(.40).mean())}
(P9/'split_group_diagnostics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2)); print(pd.DataFrame(out).groupby(['split','subset']).mean(numeric_only=True).to_string())
