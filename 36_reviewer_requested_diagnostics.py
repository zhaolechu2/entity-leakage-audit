from pathlib import Path
import hashlib, json

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "dilimap_public"
P4 = ROOT / "phase4_robustness"
OUT = ROOT / "phase9_reviewer_diagnostics"
OUT.mkdir(exist_ok=True)
SEED = 20261030
CS = [.001, .01, .1, 1, 10]


def compounds(path):
    d = ad.read_h5ad(path); o = d.obs.copy().reset_index(drop=True)
    o["y"] = o.DILI_label_binary.map({"DILI": 1, "No DILI": 0})
    o = o.loc[o.y.notna() & o.smiles.notna()]
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    rows, x = [], []
    for name, g in o.groupby("compound_name", observed=True):
        mol = Chem.MolFromSmiles(str(g.smiles.iloc[0]))
        if mol is None: continue
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        fp = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        rows.append({"compound": str(name), "y": int(g.y.iloc[0]), "canonical_smiles": can,
                     "fingerprint_sha256": hashlib.sha256(np.packbits(fp.astype(np.uint8)).tobytes()).hexdigest()})
        x.append(fp)
    return pd.DataFrame(rows), np.asarray(x, np.float32)


tm, X = compounds(RAW / "training_data_pathways.h5ad")
vm_all, Xv_all = compounds(RAW / "validation_data_pathways.h5ad")
ext = pd.read_csv(P4 / "dilimap_nested_external_predictions.csv")
primary = ext.loc[ext.representation.eq("structure"), ["compound", "y", "p"]].copy()
vm_index = vm_all.reset_index().set_index("compound")
vm = vm_index.loc[primary.compound].reset_index()
Xv = np.stack([Xv_all[int(vm_index.loc[c, "index"])] for c in primary.compound])
primary = primary.merge(vm[["compound", "canonical_smiles", "fingerprint_sha256"]], on="compound", how="left")
primary.to_csv(OUT / "heldout_compound_manifest.csv", index=False)


def model(weight="balanced"):
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(solver="liblinear", class_weight=weight,
                                                max_iter=3000, random_state=SEED))])


def scores(y, p):
    h = (p >= .5).astype(int)
    return {"auroc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "balanced_accuracy": balanced_accuracy_score(y, h),
            "mcc": matthews_corrcoef(y, h)}


# Unweighted logistic-regression sensitivity under compound-level repeated CV.
y = tm.y.to_numpy(); yv = primary.y.to_numpy(); sens = []
for weight_name, weight in [("balanced", "balanced"), ("unweighted", None)]:
    for rep in range(5):
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
        p = np.zeros(len(y))
        for fold, (tr, te) in enumerate(cv.split(X, y)):
            inner = StratifiedKFold(4, shuffle=True, random_state=SEED + 100 + 10 * rep + fold)
            gs = GridSearchCV(model(weight), {"clf__C": CS}, scoring="roc_auc", cv=inner, n_jobs=-1)
            gs.fit(X[tr], y[tr]); p[te] = gs.predict_proba(X[te])[:, 1]
        sens.append({"weighting": weight_name, "evaluation": "compound_cv", "repeat": rep, **scores(y, p)})
    gs = GridSearchCV(model(weight), {"clf__C": CS}, scoring="roc_auc",
                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED + 999), n_jobs=-1)
    gs.fit(X, y); p = gs.predict_proba(Xv)[:, 1]
    sens.append({"weighting": weight_name, "evaluation": "heldout", "repeat": 0, **scores(yv, p)})
pd.DataFrame(sens).to_csv(OUT / "class_weight_sensitivity.csv", index=False)


# Ranking-screen utility in the fixed 39-compound held-out cohort.
ranked = primary.sort_values("p", ascending=False).reset_index(drop=True)
top_rows = []
for k in [5, 10, 20, len(ranked)]:
    g = ranked.iloc[:k]; tp = int(g.y.sum())
    top_rows.append({"k": k, "positives_retrieved": tp, "recall_at_k": tp / int(ranked.y.sum()),
                     "precision_at_k": tp / k, "enrichment_vs_prevalence": (tp / k) / ranked.y.mean()})
pd.DataFrame(top_rows).to_csv(OUT / "heldout_topk_screening_metrics.csv", index=False)

# Conditional held-out bootstrap for top-k metrics.
rng = np.random.default_rng(SEED); boots = []
for b in range(5000):
    idx = np.r_[rng.choice(np.flatnonzero(yv == 1), int((yv == 1).sum()), replace=True),
                rng.choice(np.flatnonzero(yv == 0), int((yv == 0).sum()), replace=True)]
    z = primary.iloc[idx].sort_values("p", ascending=False)
    for k in [5, 10, 20]:
        g = z.iloc[:k]; boots.append({"bootstrap": b, "k": k, "recall_at_k": g.y.sum()/z.y.sum(),
                                      "precision_at_k": g.y.mean()})
b = pd.DataFrame(boots)
b.groupby("k").agg(recall_lo=("recall_at_k", lambda s: s.quantile(.025)),
                    recall_hi=("recall_at_k", lambda s: s.quantile(.975)),
                    precision_lo=("precision_at_k", lambda s: s.quantile(.025)),
                    precision_hi=("precision_at_k", lambda s: s.quantile(.975))).reset_index().to_csv(
                        OUT / "heldout_topk_bootstrap_intervals.csv", index=False)

# Training-resampling/refitting bootstrap: fixed held-out cohort, full tuning and refit repeated.
refit = []
for b in range(300):
    brng = np.random.default_rng(SEED + b)
    idx = np.r_[brng.choice(np.flatnonzero(y == 1), int((y == 1).sum()), replace=True),
                brng.choice(np.flatnonzero(y == 0), int((y == 0).sum()), replace=True)]
    xb, yb = X[idx], y[idx]
    gs = GridSearchCV(model("balanced"), {"clf__C": CS}, scoring="roc_auc",
                      cv=StratifiedKFold(4, shuffle=True, random_state=SEED + 5000 + b), n_jobs=-1)
    gs.fit(xb, yb); p = gs.predict_proba(Xv)[:, 1]
    refit.append({"bootstrap": b, "best_C": gs.best_params_["clf__C"], **scores(yv, p)})
rf = pd.DataFrame(refit); rf.to_csv(OUT / "training_refit_bootstrap.csv", index=False)
summary = []
for m in ["auroc", "average_precision", "brier", "balanced_accuracy", "mcc"]:
    summary.append({"metric": m, "median": rf[m].median(), "q025": rf[m].quantile(.025),
                    "q975": rf[m].quantile(.975)})
pd.DataFrame(summary).to_csv(OUT / "training_refit_bootstrap_summary.csv", index=False)

seedlog = {"master_seed": SEED, "heldout_bootstrap_replicates": 5000,
           "training_refit_bootstrap_replicates": 300,
           "software": {"numpy": np.__version__, "pandas": pd.__version__,
                        "scikit_learn": sklearn_version, "rdkit": rdBase.rdkitVersion}}
(OUT / "seed_and_software_log.json").write_text(json.dumps(seedlog, indent=2), encoding="utf-8")
print(pd.DataFrame(sens).groupby(["weighting", "evaluation"]).mean(numeric_only=True).to_string())
print(pd.DataFrame(summary).to_string(index=False))
