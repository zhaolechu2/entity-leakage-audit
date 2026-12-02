from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
PER = ROOT / "data_raw" / "rat_liver_unified_zenodo" / "extracted" / "per_source"
OUT = ROOT / "phase3_baseline_generalization"
OUT.mkdir(parents=True, exist_ok=True)

def norm(x):
    return re.sub(r"[^a-z0-9%+]", "", str(x).casefold())

z = np.load(PER / "tggates_repeat_expr.npz", allow_pickle=False)
expr, genes = z["expr"].T, z["gene_ids"].astype(str)  # conditions x genes
meta = pd.read_csv(PER / "tggates_repeat_metadata.tsv", sep="\t")
meta["row"] = np.arange(len(meta))
meta["key"] = meta.drug.map(norm)
m29 = meta.loc[meta.time.astype(str).str.casefold().eq("29 day")]

signatures = []
for key, g in m29.groupby("key"):
    control = g.loc[g.dose_level.eq("Control")]
    high = g.loc[g.dose_level.eq("High")]
    if len(control) != 1 or len(high) != 1:
        continue
    signatures.append({"key": key, "compound": high.drug.iloc[0],
                       "control_row": int(control.row.iloc[0]),
                       "treated_row": int(high.row.iloc[0]),
                       "dose": float(high.dose_value.iloc[0]),
                       "n_control_reps": int(control.n_reps.iloc[0]),
                       "n_treated_reps": int(high.n_reps.iloc[0])})
sigmeta = pd.DataFrame(signatures)
X_expr = np.vstack([expr[r.treated_row] - expr[r.control_row] for r in sigmeta.itertuples()])

labels = pd.read_csv(ROOT / "phase0_feasibility_audit" / "compound_endpoint_matrix.csv")
labels["key"] = labels.COMPOUND_NAME.map(norm)
struct = pd.read_csv(ROOT / "phase1_structure_space_audit" / "tggates_eligible_structure_clusters.csv")
struct["key"] = struct.compound_name.map(norm)
dat = sigmeta.merge(labels, on="key", validate="one_to_one").merge(
    struct[["key", "smiles", "murcko_scaffold", "similarity_cluster_0.70"]],
    on="key", validate="one_to_one")

# Reorder expression signatures after joins (joins currently preserve left order, assert explicitly).
if dat.key.tolist() != sigmeta.key.tolist():
    pos = {k: i for i, k in enumerate(sigmeta.key)}
    X_expr = X_expr[[pos[k] for k in dat.key]]

fps = []
for smi in dat.smiles:
    mol = Chem.MolFromSmiles(smi)
    fp = AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol)
    fps.append(fp)
X_fp = np.asarray(fps, dtype=np.float32)

expr_model = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("select", SelectKBest(f_classif, k=min(200, X_expr.shape[1]))),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(solver="liblinear", C=0.1,
                               class_weight="balanced", max_iter=2000,
                               random_state=20261029)),
])
fp_model = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(penalty="l2", solver="liblinear", C=0.1,
                               class_weight="balanced", max_iter=5000,
                               random_state=20261029)),
])

def evaluate(X, y, groups, endpoint, representation):
    rows = []
    for split_name, use_groups in [("random_compound", False), ("murcko_scaffold", True)]:
        for rep in range(5):
            cv = (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261029 + rep)
                  if use_groups else StratifiedKFold(n_splits=5, shuffle=True,
                                                     random_state=20261029 + rep))
            pred, truth, fold_id = [], [], []
            iterator = cv.split(X, y, groups if use_groups else None)
            for fold, (tr, te) in enumerate(iterator):
                model = expr_model if representation == "expression" else fp_model
                model.fit(X[tr], y[tr])
                p = model.predict_proba(X[te])[:, 1]
                pred.extend(p); truth.extend(y[te]); fold_id.extend([fold] * len(te))
            truth, pred = np.asarray(truth), np.asarray(pred)
            rows.append({"endpoint": endpoint, "representation": representation,
                         "split": split_name, "repeat": rep,
                         "n_predictions": len(truth), "n_unique_compounds": len(y),
                         "auroc": roc_auc_score(truth, pred),
                         "average_precision": average_precision_score(truth, pred),
                         "brier": brier_score_loss(truth, pred)})
    return rows

results = []
for endpoint in ["hypertrophy", "necrosis", "cytoplasmic_vacuolization",
                 "any_nonspontaneous_29d_liver_finding"]:
    y = dat[endpoint].astype(int).to_numpy()
    for representation, X in [("expression", X_expr), ("structure", X_fp)]:
        results += evaluate(X, y, dat.murcko_scaffold.astype(str).to_numpy(), endpoint, representation)

res = pd.DataFrame(results)
res.to_csv(OUT / "tggates_internal_split_metrics.csv", index=False)
summary = res.groupby(["endpoint", "representation", "split"]).agg(
    n_runs=("repeat", "size"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
    ap_mean=("average_precision", "mean"), brier_mean=("brier", "mean")).reset_index()
summary.to_csv(OUT / "tggates_internal_split_summary.csv", index=False)
dat.to_csv(OUT / "tggates_highdose_signature_metadata.csv", index=False)
np.savez_compressed(OUT / "tggates_highdose_log2fc.npz", X=X_expr.astype(np.float32), genes=genes,
                    compound_keys=dat.key.to_numpy())

audit = {"n_highdose_signatures": len(dat), "n_genes": len(genes),
         "n_scaffolds": int(dat.murcko_scaffold.nunique()),
         "endpoints": {e: {"positive": int(dat[e].sum()), "negative": int((1-dat[e]).sum())}
                       for e in ["hypertrophy", "necrosis", "cytoplasmic_vacuolization",
                                 "any_nonspontaneous_29d_liver_finding"]}}
(OUT / "tggates_signature_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
print(summary.to_string(index=False))
