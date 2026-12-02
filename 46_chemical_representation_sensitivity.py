from pathlib import Path
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "dilimap_public"
OUT = ROOT / "phase13_chemical_sensitivity"
OUT.mkdir(exist_ok=True)
SEED = 20261030


def aggregate(path):
    a = ad.read_h5ad(path)
    obs = a.obs.copy().reset_index(drop=True)
    obs["y"] = obs.DILI_label_binary.map({"DILI": 1, "No DILI": 0})
    obs = obs.loc[obs.y.notna() & obs.smiles.notna() & obs.smiles.astype(str).str.len().gt(0)]
    rows = []
    for compound, g in obs.groupby("compound_name", observed=True):
        mol = Chem.MolFromSmiles(str(g.smiles.iloc[0]))
        if mol is None:
            continue
        rows.append({"compound": str(compound), "y": int(g.y.iloc[0]), "mol": mol})
    return pd.DataFrame(rows)


train = aggregate(RAW / "training_data_pathways.h5ad")
held = aggregate(RAW / "validation_data_pathways.h5ad")
held = held.loc[~held.compound.isin(set(train.compound))].reset_index(drop=True)


def fps(frame, chirality):
    gen = AllChem.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=chirality,
        useBondTypes=True, includeRingMembership=True,
    )
    bit, sparse, arrays = [], [], []
    for mol in frame.mol:
        b = gen.GetFingerprint(mol)
        s = gen.GetSparseCountFingerprint(mol)
        a = np.zeros(2048, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(b, a)
        bit.append(b); sparse.append(s); arrays.append(a)
    return bit, sparse, np.asarray(arrays, np.float32)


summary = []
similarity_rows = []
for chirality in [False, True]:
    tfp, tsparse, tx = fps(train, chirality)
    hfp, hsparse, hx = fps(held, chirality)
    unique_vectors = np.unique(tx, axis=0).shape[0]
    environment_counts = np.array([len(s.GetNonzeroElements()) for s in tsparse])
    bit_counts = np.array([b.GetNumOnBits() for b in tfp])
    collision_fraction = np.where(environment_counts > 0, 1 - bit_counts / environment_counts, 0)
    max_sims = []
    for compound, fp in zip(held.compound, hfp):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, tfp))
        j = int(np.argmax(sims))
        max_sims.append(float(sims[j]))
        similarity_rows.append({
            "include_chirality": chirality,
            "heldout_compound": compound,
            "nearest_training_compound": train.compound.iloc[j],
            "maximum_tanimoto": float(sims[j]),
        })
    scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=chirality) for m in train.mol]
    scaffolds = [s if s else "[ACYCLIC]" for s in scaffolds]
    summary.append({
        "include_chirality": chirality,
        "n_training": len(train),
        "unique_fingerprint_vectors": unique_vectors,
        "identical_vector_excess": len(train) - unique_vectors,
        "median_fold_collision_fraction": float(np.median(collision_fraction)),
        "q95_fold_collision_fraction": float(np.quantile(collision_fraction, .95)),
        "n_scaffold_groups_empty_acyclic_shared": len(set(scaffolds)),
        "heldout_max_similarity_median": float(np.median(max_sims)),
        "heldout_max_similarity_q1": float(np.quantile(max_sims, .25)),
        "heldout_max_similarity_q3": float(np.quantile(max_sims, .75)),
        "heldout_max_similarity_max": float(np.max(max_sims)),
    })
pd.DataFrame(summary).to_csv(OUT / "fingerprint_chirality_sensitivity_summary.csv", index=False)
pd.DataFrame(similarity_rows).to_csv(OUT / "heldout_chirality_similarity.csv", index=False)


# Scaffold sensitivity: compound-specific acyclic groups versus one shared empty scaffold.
_, _, X = fps(train, False)
y = train.y.to_numpy()
base_scaffold = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) for m in train.mol]


def evaluate(policy):
    if policy == "compound_specific_acyclic":
        groups = np.asarray([s if s else f"ACYCLIC::{c}" for s, c in zip(base_scaffold, train.compound)])
    else:
        groups = np.asarray([s if s else "[ACYCLIC]" for s in base_scaffold])
    rows = []
    for repeat in range(5):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + repeat)
        pred, truth = [], []
        for fold, (tr, te) in enumerate(outer.split(X, y, groups), 1):
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + 100 + repeat * 10 + fold)
            pipe = Pipeline([
                ("scale", StandardScaler(with_mean=False)),
                ("clf", LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=3000, random_state=SEED)),
            ])
            fit = GridSearchCV(pipe, {"clf__C": [.001, .01, .1, 1, 10]}, scoring="roc_auc", cv=inner, n_jobs=1)
            fit.fit(X[tr], y[tr], groups=groups[tr])
            pred.extend(fit.predict_proba(X[te])[:, 1]); truth.extend(y[te])
        rows.append({"policy": policy, "repeat": repeat, "auroc": roc_auc_score(truth, pred),
                     "n_groups": len(np.unique(groups)), "n_acyclic": int(sum(not s for s in base_scaffold))})
    return rows


cv = pd.DataFrame(evaluate("compound_specific_acyclic") + evaluate("shared_empty_acyclic"))
cv.to_csv(OUT / "acyclic_scaffold_policy_cv.csv", index=False)
cv.groupby("policy", as_index=False).agg(
    auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
    n_groups=("n_groups", "first"), n_acyclic=("n_acyclic", "first")
).to_csv(OUT / "acyclic_scaffold_policy_summary.csv", index=False)

metadata = {
    "morgan_call": "AllChem.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=<bool>, useBondTypes=True, includeRingMembership=True)",
    "atom_invariants": "RDKit default Morgan atom invariants; feature invariants were not used",
    "count_simulation": False,
    "fold_collision_definition": "1 - number of on bits / number of unique unfolded sparse Morgan environments",
}
(OUT / "chemical_representation_specification.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(OUT)
