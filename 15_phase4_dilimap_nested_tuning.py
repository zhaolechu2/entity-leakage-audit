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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "dilimap_public"
OUT = ROOT / "phase4_robustness"
OUT.mkdir(parents=True, exist_ok=True)

train = ad.read_h5ad(RAW / "training_data_pathways.h5ad")
valid = ad.read_h5ad(RAW / "validation_data_pathways.h5ad")
shared = valid.var_names.astype(str).tolist()
train, valid = train[:, shared], valid[:, shared]

def compound_data(a):
    obs = a.obs.copy().reset_index(drop=True)
    obs["row"] = np.arange(len(obs))
    obs["y"] = obs.DILI_label_binary.map({"DILI": 1, "No DILI": 0})
    obs = obs.loc[obs.y.notna() & obs.smiles.notna() & obs.smiles.astype(str).str.len().gt(0)]
    X = np.asarray(a.X); gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    rows, P, F = [], [], []
    for compound, g in obs.groupby("compound_name", observed=True):
        rows.append({"compound": str(compound), "y": int(g.y.iloc[0])})
        P.append(X[g.row.to_numpy()].mean(axis=0))
        F.append(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(g.smiles.iloc[0])))
    return pd.DataFrame(rows), np.asarray(P, np.float32), np.asarray(F, np.float32)

tm, P, F = compound_data(train)
vm, Pv, Fv = compound_data(valid)
keep = ~vm.compound.isin(set(tm.compound)); vm, Pv, Fv = vm.loc[keep].reset_index(drop=True), Pv[keep], Fv[keep]

def specification(kind):
    if kind == "pathway":
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("select", SelectKBest(f_classif)), ("scale", StandardScaler()),
                         ("clf", LogisticRegression(solver="liblinear", class_weight="balanced",
                                                    max_iter=3000, random_state=20261029))])
        grid = {"select__k": [50, 100, 200, "all"], "clf__C": [.01, .1, 1, 10]}
    else:
        pipe = Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(solver="liblinear", class_weight="balanced",
                                                    max_iter=3000, random_state=20261029))])
        grid = {"clf__C": [.001, .01, .1, 1, 10]}
    return pipe, grid

rows, selections, external_predictions = [], [], []
y, yv = tm.y.to_numpy(), vm.y.to_numpy()
for kind, X, Xv in [("pathway", P, Pv), ("structure", F, Fv)]:
    pipe, grid = specification(kind)
    for rep in range(5):
        outer = StratifiedKFold(5, shuffle=True, random_state=20261029 + rep)
        pred = np.empty(len(y))
        for fold, (tr, te) in enumerate(outer.split(X, y)):
            inner = StratifiedKFold(4, shuffle=True, random_state=30261029 + rep * 10 + fold)
            gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=-1, refit=True)
            gs.fit(X[tr], y[tr]); pred[te] = gs.predict_proba(X[te])[:, 1]
            selections.append({"representation": kind, "repeat": rep, "fold": fold,
                               "best_score": gs.best_score_, "best_params": json.dumps(gs.best_params_)})
        rows.append({"representation": kind, "evaluation": "nested_compound_cv", "repeat": rep,
                     "n_compounds": len(y), "auroc": roc_auc_score(y, pred),
                     "average_precision": average_precision_score(y, pred),
                     "brier": brier_score_loss(y, pred)})
    inner = StratifiedKFold(5, shuffle=True, random_state=50261029)
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=-1, refit=True)
    gs.fit(X, y); pv = gs.predict_proba(Xv)[:, 1]
    rows.append({"representation": kind, "evaluation": "strict_external", "repeat": 0,
                 "n_compounds": len(yv), "auroc": roc_auc_score(yv, pv),
                 "average_precision": average_precision_score(yv, pv),
                 "brier": brier_score_loss(yv, pv)})
    for c, yy, pp in zip(vm.compound, yv, pv):
        external_predictions.append({"representation": kind, "compound": c, "y": yy, "p": pp})
    selections.append({"representation": kind, "repeat": "full", "fold": "external",
                       "best_score": gs.best_score_, "best_params": json.dumps(gs.best_params_)})

res = pd.DataFrame(rows); res.to_csv(OUT / "dilimap_nested_metrics.csv", index=False)
pd.DataFrame(selections).to_csv(OUT / "dilimap_nested_hyperparameters.csv", index=False)
pd.DataFrame(external_predictions).to_csv(OUT / "dilimap_nested_external_predictions.csv", index=False)
summary = res.groupby(["representation", "evaluation"]).agg(
    n_runs=("repeat", "size"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
    ap_mean=("average_precision", "mean"), brier_mean=("brier", "mean")).reset_index()
summary.to_csv(OUT / "dilimap_nested_summary.csv", index=False)
audit = {"training_compounds": len(tm), "strict_external_compounds": len(vm),
         "outer_repeats": 5, "outer_folds": 5, "inner_folds": 4}
(OUT / "dilimap_nested_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2)); print(summary.to_string(index=False))
