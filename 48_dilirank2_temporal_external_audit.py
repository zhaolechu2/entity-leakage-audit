from pathlib import Path
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGE_MODE = (HERE / "dilirank2_new_compound_audit.csv").exists()
OUT = HERE / "dilirank2_temporal_external_reproduced" if PACKAGE_MODE else ROOT / "phase14_dilirank2_temporal_external"
OUT.mkdir(exist_ok=True)
FDA = ROOT / "data_raw" / "DILIrank2_FDA_page.csv"
TRAIN_MANIFEST = ROOT / "phase8_chemical_space" / "dilimap_morgan_tsne_coordinates.csv"
STRUCTURES = ROOT / "data_raw" / "calibration-collapse-time-split" / "data" / "processed" / "dilirank2_with_smiles.csv"
SEED = 20261205

def canonical(s):
    m = Chem.MolFromSmiles(str(s)) if pd.notna(s) else None
    return Chem.MolToSmiles(m, isomericSmiles=True) if m else None

def fp(s):
    m = Chem.MolFromSmiles(s)
    return AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m)

def fp_array(f):
    a = np.zeros((2048,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(f, a)
    return a

if PACKAGE_MODE:
    new = pd.read_csv(HERE / "dilirank2_new_compound_audit.csv")
    train = pd.read_csv(HERE / "dilimap_training_structure_manifest.csv")
else:
    fda = pd.read_csv(FDA)
    new = fda.loc[fda.Comment.eq("New")].copy()
    assert len(new) == 300, len(new)
    new["concern"] = new.vDILI_Concern.str.replace(r"\^\{v\}", "", regex=True).str.lower()
    new["y"] = np.select([new.concern.str.contains("most|less"), new.concern.str.contains("no-dili")], [1, 0], default=np.nan)
    structures = pd.read_csv(STRUCTURES, low_memory=False)
    assert len(structures) == 1336, len(structures)
    structures = structures[["LTKBID", "smiles_raw", "pubchem_cid", "inchikey"]].drop_duplicates("LTKBID")
    new = new.merge(structures, on="LTKBID", how="left")
    new["resolution_status"] = np.where(new.smiles_raw.notna(), "public_pubchem_cache", "unresolved")
    new["canonical_smiles"] = new.smiles_raw.map(canonical)
    train = pd.read_csv(TRAIN_MANIFEST).loc[lambda d: d.cohort.eq("Training"), ["compound", "y", "smiles"]].copy()
train = train.rename(columns={"compound":"compound_name"})
train["canonical_smiles"] = train.smiles.map(canonical)
train = train.dropna(subset=["canonical_smiles", "y"]).drop_duplicates("compound_name")
assert len(train) == 158, len(train)

# A stricter label contrast and a chemistry-domain sensitivity are evaluated
# without changing the frozen model.  The chemistry-domain bounds come from
# the observed DILImap training range rather than post hoc performance tuning.
new["y_strict"] = np.select(
    [new.concern.eq("most-dili-concern"), new.concern.eq("no-dili-concern")],
    [1, 0],
    default=np.nan,
)

def chemistry_descriptors(s):
    if pd.isna(s) or not s:
        return pd.Series([np.nan, np.nan, False, False])
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return pd.Series([np.nan, np.nan, False, False])
    return pd.Series([
        Descriptors.MolWt(m),
        m.GetNumHeavyAtoms(),
        len(Chem.GetMolFrags(m)) == 1,
        any(a.GetAtomicNum() == 6 for a in m.GetAtoms()),
    ])

train_desc = train.canonical_smiles.apply(chemistry_descriptors)
train_desc.columns = ["molecular_weight", "heavy_atoms", "single_component", "contains_carbon"]
mw_min, mw_max = train_desc.molecular_weight.min(), train_desc.molecular_weight.max()
ha_min, ha_max = train_desc.heavy_atoms.min(), train_desc.heavy_atoms.max()
new[["molecular_weight", "heavy_atoms", "single_component", "contains_carbon"]] = new.canonical_smiles.apply(chemistry_descriptors)
new["within_training_chemistry_domain"] = (
    new.single_component.fillna(False)
    & new.contains_carbon.fillna(False)
    & new.molecular_weight.between(mw_min, mw_max, inclusive="both")
    & new.heavy_atoms.between(ha_min, ha_max, inclusive="both")
)

train_structures = set(train.canonical_smiles)
new["exact_train_overlap"] = new.canonical_smiles.isin(train_structures)
train_fps = [fp(s) for s in train.canonical_smiles]
train_scaffolds = set()
for s in train.canonical_smiles:
    m = Chem.MolFromSmiles(s)
    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    if sc: train_scaffolds.add(sc)

def similarity_and_scaffold(s):
    if pd.isna(s) or not s: return pd.Series([np.nan, None, False])
    f = fp(s)
    sims = DataStructs.BulkTanimotoSimilarity(f, train_fps)
    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
    return pd.Series([max(sims), sc, bool(sc and sc in train_scaffolds)])
new[["max_train_tanimoto", "murcko_scaffold", "scaffold_train_overlap"]] = new.canonical_smiles.apply(similarity_and_scaffold)

X = np.vstack([fp_array(f) for f in train_fps])
y = train.y.to_numpy(int)
model = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(solver="liblinear", class_weight="balanced", C=0.001, max_iter=3000, random_state=20261029))])
model.fit(X, y)

eligible = new.loc[new.y.notna() & new.canonical_smiles.notna() & ~new.exact_train_overlap].copy()
eligible["y"] = eligible.y.astype(int)
Xe = np.vstack([fp_array(fp(s)) for s in eligible.canonical_smiles])
eligible["p"] = model.predict_proba(Xe)[:, 1]

def metrics(d):
    yy, pp = d.y.to_numpy(int), d.p.to_numpy(float)
    return {"n":len(d), "n_positive":int(yy.sum()), "n_negative":int((1-yy).sum()), "prevalence":float(yy.mean()),
            "auroc":float(roc_auc_score(yy,pp)), "average_precision":float(average_precision_score(yy,pp)),
            "brier":float(brier_score_loss(yy,pp)), "prevalence_brier":float(brier_score_loss(yy,np.repeat(yy.mean(),len(yy)))),
            "median_max_train_tanimoto":float(np.nanmedian(d.max_train_tanimoto)), "scaffold_overlap_fraction":float(d.scaffold_train_overlap.mean())}

def bootstrap(d, n=5000):
    rng=np.random.default_rng(SEED); rows=[]; a=np.arange(len(d))
    for _ in range(n):
        ix=rng.choice(a,len(a),replace=True); b=d.iloc[ix]
        if b.y.nunique()<2: continue
        m=metrics(b); rows.append({k:m[k] for k in ["auroc","average_precision","brier"]})
    q=pd.DataFrame(rows).quantile([.025,.975])
    return {k:[float(q.loc[.025,k]),float(q.loc[.975,k])] for k in q.columns}

strict = eligible.loc[eligible.y_strict.notna()].copy()
strict["y"] = strict.y_strict.astype(int)
subsets={
    "all_nonambiguous_exact_novel": eligible,
    "scaffold_novel": eligible.loc[~eligible.scaffold_train_overlap].copy(),
    "training_chemistry_domain": eligible.loc[eligible.within_training_chemistry_domain].copy(),
    "most_vs_no_exact_novel": strict,
    "most_vs_no_training_chemistry_domain": strict.loc[strict.within_training_chemistry_domain].copy(),
}
summary=[]
for name,d in subsets.items():
    if len(d) and d.y.nunique()==2:
        m=metrics(d); m["subset"]=name; m["bootstrap_95_percentile"]=json.dumps(bootstrap(d)); summary.append(m)
pd.DataFrame(summary).to_csv(OUT/"dilirank2_temporal_external_summary.csv",index=False)
eligible.to_csv(OUT/"dilirank2_temporal_external_predictions.csv",index=False)
new.to_csv(OUT/"dilirank2_new_compound_audit.csv",index=False)
audit={"official_new_records":300,"resolved_structures":int(new.canonical_smiles.notna().sum()),"nonambiguous":int(new.y.notna().sum()),
       "exact_training_overlaps":int(new.exact_train_overlap.sum()),"eligible_exact_novel":len(eligible),
       "label_mapping":{"positive":["vMost-DILI-concern","vLess-DILI-concern"],"negative":["vNo-DILI-concern"],"excluded":["Ambiguous-DILI-concern"]},
       "strict_label_sensitivity":{"positive":["vMost-DILI-concern"],"negative":["vNo-DILI-concern"],"excluded":["vLess-DILI-concern","Ambiguous-DILI-concern"]},
       "training_chemistry_domain":{"single_component":True,"contains_carbon":True,"molecular_weight_range":[float(mw_min),float(mw_max)],"heavy_atom_range":[int(ha_min),int(ha_max)]},
       "model":"frozen DILImap Morgan radius 2 / 2048 + scaled balanced logistic regression, C=0.001", "seed":SEED}
(OUT/"dilirank2_temporal_external_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2)); print(pd.DataFrame(summary).to_string(index=False))

