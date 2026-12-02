from pathlib import Path
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "dilimap_public"
OUT = ROOT / "phase3_baseline_generalization"
OUT.mkdir(parents=True, exist_ok=True)

train = ad.read_h5ad(RAW / "training_data_pathways.h5ad")
valid = ad.read_h5ad(RAW / "validation_data_pathways.h5ad")
shared = valid.var_names.astype(str).tolist()
train = train[:, shared].copy()
valid = valid[:, shared].copy()

def frame(a, cohort):
    z = a.obs.copy().reset_index(drop=True)
    z["cohort"] = cohort
    z["row"] = np.arange(len(z))
    z["y"] = z.DILI_label_binary.map({"DILI": 1, "No DILI": 0})
    return z.loc[z.y.notna()].copy()

tm, vm = frame(train, "training"), frame(valid, "validation")
# Strict external test: remove the one compound shared with training.
shared_compounds = sorted(set(tm.compound_name) & set(vm.compound_name))
vm = vm.loc[~vm.compound_name.isin(shared_compounds)].copy()
# Use the same compounds for pathway and structure comparisons; exclude records
# without a valid public SMILES rather than encoding missing chemistry as zeros.
tm = tm.loc[tm.smiles.notna() & tm.smiles.astype(str).str.len().gt(0)].copy()
vm = vm.loc[vm.smiles.notna() & vm.smiles.astype(str).str.len().gt(0)].copy()
Xt = np.asarray(train.X)[tm.row.to_numpy()]
Xv = np.asarray(valid.X)[vm.row.to_numpy()]
yt, yv = tm.y.astype(int).to_numpy(), vm.y.astype(int).to_numpy()

def fps(meta):
    cache, rows = {}, []
    for r in meta.itertuples():
        name, smi = r.compound_name, r.smiles
        if name not in cache:
            mol = Chem.MolFromSmiles(smi)
            cache[name] = AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol)
        rows.append(cache[name])
    return np.asarray(rows, dtype=np.float32)

Ft, Fv = fps(tm), fps(vm)
path_model = Pipeline([
    ("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
    ("clf", LogisticRegression(solver="liblinear", C=0.1, class_weight="balanced",
                               max_iter=2000, random_state=20261029))])
fp_model = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(solver="liblinear", C=0.1, class_weight="balanced",
                               max_iter=2000, random_state=20261029))])

def compound_metrics(meta, y, p):
    z = pd.DataFrame({"compound": meta.compound_name.to_numpy(), "y": y, "p": p})
    c = z.groupby("compound", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
    return {"n_compounds": len(c), "n_positive": int(c.y.sum()), "n_negative": int((1-c.y).sum()),
            "auroc": roc_auc_score(c.y, c.p),
            "average_precision": average_precision_score(c.y, c.p),
            "brier": brier_score_loss(c.y, c.p)}

rows = []
prediction_rows = []
for representation, Xtrain, Xvalid, model in [
    ("pathway", Xt, Xv, path_model), ("structure", Ft, Fv, fp_model)]:
    for split in ["random_dose_row", "compound_grouped"]:
        for rep in range(10):
            cv = (StratifiedKFold(5, shuffle=True, random_state=20261029 + rep)
                  if split == "random_dose_row" else
                  StratifiedGroupKFold(5, shuffle=True, random_state=20261029 + rep))
            pred = np.empty(len(yt), dtype=float)
            iterator = cv.split(Xtrain, yt, tm.compound_name if split == "compound_grouped" else None)
            for tr, te in iterator:
                model.fit(Xtrain[tr], yt[tr])
                pred[te] = model.predict_proba(Xtrain[te])[:, 1]
            rows.append({"representation": representation, "evaluation": split,
                         "repeat": rep, **compound_metrics(tm, yt, pred)})
            q = pd.DataFrame({"compound": tm.compound_name.to_numpy(), "y": yt, "p": pred})
            q = q.groupby("compound", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
            q["representation"], q["evaluation"], q["repeat"] = representation, split, rep
            prediction_rows.append(q)
    model.fit(Xtrain, yt)
    pv = model.predict_proba(Xvalid)[:, 1]
    rows.append({"representation": representation, "evaluation": "external_validation",
                 "repeat": 0, **compound_metrics(vm, yv, pv)})
    q = pd.DataFrame({"compound": vm.compound_name.to_numpy(), "y": yv, "p": pv})
    q = q.groupby("compound", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
    q["representation"], q["evaluation"], q["repeat"] = representation, "external_validation", 0
    prediction_rows.append(q)

res = pd.DataFrame(rows)
res.to_csv(OUT / "dilimap_leakage_external_metrics.csv", index=False)
pd.concat(prediction_rows, ignore_index=True).to_csv(
    OUT / "dilimap_compound_predictions.csv", index=False)
summary = res.groupby(["representation", "evaluation"]).agg(
    n_runs=("repeat", "size"), n_compounds=("n_compounds", "mean"),
    auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
    ap_mean=("average_precision", "mean"), brier_mean=("brier", "mean")).reset_index()
summary.to_csv(OUT / "dilimap_leakage_external_summary.csv", index=False)
audit = {"shared_pathways": len(shared), "training_rows_resolved": len(tm),
         "training_compounds_resolved": int(tm.compound_name.nunique()),
         "external_rows_resolved_strict": len(vm),
         "external_compounds_resolved_strict": int(vm.compound_name.nunique()),
         "removed_shared_compounds": shared_compounds}
(OUT / "dilimap_baseline_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
print(summary.to_string(index=False))
