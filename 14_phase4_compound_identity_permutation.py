from pathlib import Path
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "dilimap_public"
OUT = ROOT / "phase4_robustness"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261029)

a = ad.read_h5ad(RAW / "training_data_pathways.h5ad")
meta = a.obs.copy().reset_index(drop=True)
meta["y"] = meta.DILI_label_binary.map({"DILI": 1, "No DILI": 0})
meta = meta.loc[meta.y.notna() & meta.smiles.notna() & meta.smiles.astype(str).str.len().gt(0)].copy()
compounds = sorted(meta.compound_name.unique())
comp_index = {c: i for i, c in enumerate(compounds)}
meta["compound_id"] = meta.compound_name.astype(str).map(comp_index).astype(int)

gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
fp_cache = {c: gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(
    meta.loc[meta.compound_name == c, "smiles"].iloc[0])) for c in compounds}
X_structure = np.asarray([fp_cache[c] for c in meta.compound_name], dtype=np.float32)
X_identity = np.eye(len(compounds), dtype=np.float32)[meta.compound_id.to_numpy()]
y_true = meta.y.astype(int).to_numpy()
groups = meta.compound_name.to_numpy()

def cv_auc(X, y, split, seed):
    cv = (StratifiedKFold(5, shuffle=True, random_state=seed)
          if split == "random_dose_row" else
          StratifiedGroupKFold(5, shuffle=True, random_state=seed))
    pred = np.empty(len(y), dtype=float)
    iterator = cv.split(X, y, groups if split == "compound_grouped" else None)
    for tr, te in iterator:
        scale = StandardScaler()
        xx = scale.fit_transform(X[tr]); xt = scale.transform(X[te])
        model = LogisticRegression(solver="liblinear", C=.1, class_weight="balanced",
                                   max_iter=2000, random_state=seed)
        model.fit(xx, y[tr]); pred[te] = model.predict_proba(xt)[:, 1]
    # Score at compound level, matching the primary evaluation unit.
    z = pd.DataFrame({"compound": groups, "y": y, "p": pred})
    z = z.groupby("compound", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
    return roc_auc_score(z.y, z.p)

rows = []
for representation, X in [("structure", X_structure), ("compound_identity", X_identity)]:
    for split in ["random_dose_row", "compound_grouped"]:
        for rep in range(10):
            rows.append({"analysis": "observed_labels", "permutation": -1,
                         "representation": representation, "split": split,
                         "repeat": rep, "auroc": cv_auc(X, y_true, split, 20261029 + rep)})

# Permute labels once per compound, then broadcast to all doses. This preserves the
# exact leakage structure while destroying any true structure-to-DILI relationship.
compound_y = meta.groupby("compound_name", observed=True).y.first().reindex(compounds).to_numpy()
for perm in range(200):
    shuffled = RNG.permutation(compound_y)
    y = np.asarray([shuffled[comp_index[c]] for c in groups], dtype=int)
    for representation, X in [("structure", X_structure), ("compound_identity", X_identity)]:
        for split in ["random_dose_row", "compound_grouped"]:
            rows.append({"analysis": "compound_label_permutation", "permutation": perm,
                         "representation": representation, "split": split, "repeat": 0,
                         "auroc": cv_auc(X, y, split, 40261029 + perm)})

res = pd.DataFrame(rows)
res.to_csv(OUT / "compound_identity_permutation_metrics.csv", index=False)
summary = res.groupby(["analysis", "representation", "split"]).agg(
    n_runs=("auroc", "size"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
    auroc_q025=("auroc", lambda x: x.quantile(.025)),
    auroc_q975=("auroc", lambda x: x.quantile(.975))).reset_index()
summary.to_csv(OUT / "compound_identity_permutation_summary.csv", index=False)
audit = {"dose_rows": len(meta), "compounds": len(compounds), "permutations": 50,
         "label_permutation_unit": "compound"}
(OUT / "compound_identity_permutation_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
print(summary.to_string(index=False))
