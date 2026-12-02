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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "dilimap_public"
OUT = ROOT / "phase3_baseline_generalization"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = [0.30, 0.20, 0.10, 0.05]

train = ad.read_h5ad(RAW / "training_data_pathways.h5ad")
valid = ad.read_h5ad(RAW / "validation_data_pathways.h5ad")
shared = valid.var_names.astype(str).tolist()
train, valid = train[:, shared], valid[:, shared]

def compound_data(a):
    obs = a.obs.copy().reset_index(drop=True)
    obs["row"] = np.arange(len(obs))
    obs["y"] = obs.DILI_label_binary.map({"DILI": 1, "No DILI": 0})
    obs = obs.loc[obs.y.notna() & obs.smiles.notna() & obs.smiles.astype(str).str.len().gt(0)]
    X = np.asarray(a.X)
    rows, xp, xf = [], [], []
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    for compound, g in obs.groupby("compound_name", observed=True):
        rows.append({"compound": compound, "y": int(g.y.iloc[0]), "smiles": g.smiles.iloc[0]})
        xp.append(X[g.row.to_numpy()].mean(axis=0))
        xf.append(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(g.smiles.iloc[0])))
    return pd.DataFrame(rows), np.asarray(xp, dtype=np.float32), np.asarray(xf, dtype=np.float32)

tm, P, F = compound_data(train)
vm, Pv, Fv = compound_data(valid)
keep = ~vm.compound.isin(set(tm.compound))
vm, Pv, Fv = vm.loc[keep].reset_index(drop=True), Pv[keep], Fv[keep]

def model():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", LogisticRegression(solver="liblinear", C=0.1,
                                                class_weight="balanced", max_iter=2000,
                                                random_state=20261029))])

def qhat(prob, y, alpha):
    scores = 1 - prob[np.arange(len(y)), y]
    level = min(1.0, np.ceil((len(scores) + 1) * (1 - alpha)) / len(scores))
    return float(np.quantile(scores, level, method="higher"))

def evaluate(prob, y, q):
    included = (1 - prob) <= q
    return {"coverage": float(included[np.arange(len(y)), y].mean()),
            "mean_set_size": float(included.sum(axis=1).mean()),
            "singleton_rate": float((included.sum(axis=1) == 1).mean()),
            "empty_rate": float((included.sum(axis=1) == 0).mean()),
            "auroc": float(roc_auc_score(y, prob[:, 1]))}

rows = []
y = tm.y.to_numpy(); yv = vm.y.to_numpy()
for representation, X, Xv in [("pathway", P, Pv), ("structure", F, Fv)]:
    idx = np.arange(len(y))
    for rep in range(50):
        dev, test = train_test_split(idx, test_size=.20, stratify=y, random_state=20261029 + rep)
        fit, cal = train_test_split(dev, test_size=.25, stratify=y[dev], random_state=30261029 + rep)
        m = model(); m.fit(X[fit], y[fit])
        pc = m.predict_proba(X[cal])
        for alpha in ALPHAS:
            q = qhat(pc, y[cal], alpha)
            for cohort, xx, yy in [("in_domain_compound_test", X[test], y[test]),
                                   ("external_validation", Xv, yv)]:
                rows.append({"representation": representation, "cohort": cohort,
                             "repeat": rep, "qhat": q, "nominal_coverage": 1 - alpha,
                             "n_evaluated": len(yy), **evaluate(m.predict_proba(xx), yy, q)})

res = pd.DataFrame(rows)
res.to_csv(OUT / "dilimap_conformal_repeats.csv", index=False)
summary = res.groupby(["representation", "cohort", "nominal_coverage"]).agg(
    n_runs=("repeat", "size"), coverage_mean=("coverage", "mean"),
    coverage_sd=("coverage", "std"), set_size_mean=("mean_set_size", "mean"),
    singleton_rate_mean=("singleton_rate", "mean"), auroc_mean=("auroc", "mean"),
    auroc_sd=("auroc", "std")).reset_index()
summary["coverage_gap_from_nominal"] = summary.coverage_mean - summary.nominal_coverage
summary.to_csv(OUT / "dilimap_conformal_summary.csv", index=False)
audit = {"training_compounds": len(tm), "external_unseen_compounds": len(vm),
         "nominal_coverage_levels": [1-a for a in ALPHAS], "repeats": 50}
(OUT / "dilimap_conformal_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
print(summary.to_string(index=False))
