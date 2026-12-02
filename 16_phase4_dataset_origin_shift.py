from pathlib import Path
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
OUT3 = ROOT / "phase3_baseline_generalization"
OUT = ROOT / "phase4_robustness"
OUT.mkdir(parents=True, exist_ok=True)

def repeated_auc(X, y, select=False):
    rows = []
    for rep in range(10):
        cv = StratifiedKFold(5, shuffle=True, random_state=20261029 + rep)
        pred = np.empty(len(y))
        for tr, te in cv.split(X, y):
            steps = [("impute", SimpleImputer(strategy="median"))]
            if select: steps.append(("select", SelectKBest(f_classif, k=min(200, X.shape[1]))))
            steps += [("scale", StandardScaler()),
                      ("clf", LogisticRegression(solver="liblinear", C=.1,
                                                 class_weight="balanced", max_iter=2000))]
            m = Pipeline(steps); m.fit(X[tr], y[tr]); pred[te] = m.predict_proba(X[te])[:, 1]
        rows.append(roc_auc_score(y, pred))
    return rows

gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
results = []

# DILImap: one mean pathway vector and one fingerprint per resolved compound.
tr = ad.read_h5ad(ROOT / "data_raw" / "dilimap_public" / "training_data_pathways.h5ad")
va = ad.read_h5ad(ROOT / "data_raw" / "dilimap_public" / "validation_data_pathways.h5ad")
shared = va.var_names.astype(str).tolist(); tr, va = tr[:, shared], va[:, shared]
def dilimap_compound(a):
    o = a.obs.copy().reset_index(drop=True); o["row"] = np.arange(len(o))
    o["y_dili"] = o.DILI_label_binary.map({"DILI": 1, "No DILI": 0})
    o = o.loc[o.y_dili.notna() & o.smiles.notna() & o.smiles.astype(str).str.len().gt(0)]
    P, F, names = [], [], []
    for c, g in o.groupby("compound_name", observed=True):
        names.append(str(c)); P.append(np.asarray(a.X)[g.row].mean(axis=0))
        F.append(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(g.smiles.iloc[0])))
    return names, np.asarray(P, np.float32), np.asarray(F, np.float32)
tn, TP, TF = dilimap_compound(tr); vn, VP, VF = dilimap_compound(va)
keep = np.array([x not in set(tn) for x in vn]); VP, VF = VP[keep], VF[keep]
for representation, X in [("pathway", np.vstack([TP, VP])), ("structure", np.vstack([TF, VF]))]:
    y = np.r_[np.zeros(len(TP), dtype=int), np.ones(len(VP), dtype=int)]
    vals = repeated_auc(X, y, select=(representation == "pathway"))
    for rep, auc in enumerate(vals):
        results.append({"benchmark": "DILImap training vs external", "representation": representation,
                        "repeat": rep, "auroc": auc, "n_source0": len(TP), "n_source1": len(VP)})

# Rat: TG-GATEs compound signatures vs DrugMatrix strict-control compound means.
tgz = np.load(OUT3 / "tggates_highdose_log2fc.npz", allow_pickle=False)
TG = tgz["X"]; tggenes = tgz["genes"].astype(str)
tgm = pd.read_csv(OUT3 / "tggates_highdose_signature_metadata.csv")
dmz = np.load(OUT3 / "drugmatrix_strict_control_log2fc.npz", allow_pickle=True)
DX, dgenes = dmz["X"], dmz["genes"].astype(str)
dm = pd.read_csv(OUT3 / "drugmatrix_strict_control_signature_metadata.csv")
DX = DX[:, pd.Index(dgenes).get_indexer(tggenes)]
dm["row"] = np.arange(len(dm))
DM, dmkeys = [], []
for k, g in dm.groupby("key"):
    if k in set(tgm.key): continue
    dmkeys.append(k); DM.append(DX[g.row].mean(axis=0))
DM = np.asarray(DM, np.float32)
X = np.vstack([TG, DM]); y = np.r_[np.zeros(len(TG), int), np.ones(len(DM), int)]
vals = repeated_auc(X, y, select=True)
for rep, auc in enumerate(vals):
    results.append({"benchmark": "TG-GATEs vs unseen DrugMatrix", "representation": "expression",
                    "repeat": rep, "auroc": auc, "n_source0": len(TG), "n_source1": len(DM)})

res = pd.DataFrame(results); res.to_csv(OUT / "dataset_origin_classifier_metrics.csv", index=False)
summary = res.groupby(["benchmark", "representation"]).agg(
    n_runs=("repeat", "size"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
    auroc_min=("auroc", "min"), auroc_max=("auroc", "max"),
    n_source0=("n_source0", "first"), n_source1=("n_source1", "first")).reset_index()
summary.to_csv(OUT / "dataset_origin_classifier_summary.csv", index=False)
audit = {"interpretation": "AUROC near 1 means dataset origin is readily identifiable",
         "repeats": 10, "folds": 5}
(OUT / "dataset_origin_classifier_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2)); print(summary.to_string(index=False))
