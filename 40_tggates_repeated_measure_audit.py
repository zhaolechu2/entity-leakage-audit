from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.ML.Cluster import Butina
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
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
OUT = ROOT / "phase10_second_dataset_tggates"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261109


def norm(value):
    return re.sub(r"[^a-z0-9%+]", "", str(value).casefold())


def butina_clusters(fps, similarity_cutoff=0.40):
    distances = []
    for i in range(1, len(fps)):
        similarities = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        distances.extend([1.0 - value for value in similarities])
    clusters = Butina.ClusterData(distances, len(fps), 1.0 - similarity_cutoff,
                                  isDistData=True, reordering=True)
    assignment = np.full(len(fps), -1, dtype=int)
    for cluster_id, members in enumerate(clusters):
        assignment[list(members)] = cluster_id
    return assignment


z = np.load(PER / "tggates_repeat_expr.npz", allow_pickle=False)
expression = z["expr"].T
genes = z["gene_ids"].astype(str)
meta = pd.read_csv(PER / "tggates_repeat_metadata.tsv", sep="\t")
meta["source_row"] = np.arange(len(meta))
meta["key"] = meta.drug.map(norm)
meta["time_norm"] = meta.time.astype(str).str.casefold()

eligible_times = {"4 day", "15 day", "29 day"}
meta = meta.loc[meta.time_norm.isin(eligible_times)].copy()
records = []
vectors = []
for (key, timepoint), group in meta.groupby(["key", "time_norm"], observed=True):
    control = group.loc[group.dose_level.eq("Control")]
    if len(control) != 1:
        continue
    control_row = int(control.source_row.iloc[0])
    for treated in group.loc[group.dose_value.fillna(0).astype(float) > 0].itertuples():
        records.append({
            "key": key,
            "compound": treated.drug,
            "time": timepoint,
            "dose_level": treated.dose_level,
            "dose_value": float(treated.dose_value),
            "treated_row": int(treated.source_row),
            "control_row": control_row,
        })
        vectors.append(expression[int(treated.source_row)] - expression[control_row])

conditions = pd.DataFrame(records)
X_expression = np.asarray(vectors, dtype=np.float32)
labels = pd.read_csv(ROOT / "phase0_feasibility_audit" / "compound_endpoint_matrix.csv")
labels["key"] = labels.COMPOUND_NAME.map(norm)
structures = pd.read_csv(ROOT / "phase1_structure_space_audit" / "tggates_eligible_structure_clusters.csv")
structures["key"] = structures.compound_name.map(norm)

conditions["condition_order"] = np.arange(len(conditions))
conditions = conditions.merge(labels, on="key", validate="many_to_one").merge(
    structures[["key", "smiles", "murcko_scaffold"]], on="key", validate="many_to_one")
conditions = conditions.sort_values("condition_order").reset_index(drop=True)
X_expression = X_expression[conditions.condition_order.to_numpy()]

compound_table = conditions[["key", "compound", "smiles", "murcko_scaffold"]].drop_duplicates("key").reset_index(drop=True)
generator = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
compound_fps = [generator.GetFingerprint(Chem.MolFromSmiles(smi)) for smi in compound_table.smiles]
compound_arrays = np.asarray([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smi))
                              for smi in compound_table.smiles], dtype=np.float32)
compound_table["butina_cluster_0.40"] = butina_clusters(compound_fps, 0.40)
compound_to_index = dict(zip(compound_table.key, range(len(compound_table))))
row_compound_index = conditions.key.map(compound_to_index).to_numpy()
X_structure = compound_arrays[row_compound_index]
conditions = conditions.merge(compound_table[["key", "butina_cluster_0.40"]], on="key", validate="many_to_one")

identity_vectorizer = DictVectorizer(sparse=True)
X_identity = identity_vectorizer.fit_transform([{"compound=" + key: 1.0} for key in conditions.key])

expression_model = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("select", SelectKBest(f_classif, k=min(200, X_expression.shape[1]))),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(solver="liblinear", C=0.1, class_weight="balanced",
                               max_iter=3000, random_state=SEED)),
])
structure_model = ExtraTreesClassifier(n_estimators=350, min_samples_leaf=2,
                                       class_weight="balanced", max_features="sqrt",
                                       random_state=SEED, n_jobs=-1)
identity_model = LogisticRegression(solver="liblinear", C=10.0, class_weight="balanced",
                                    max_iter=3000, random_state=SEED)


def aggregate_metrics(frame):
    compound = frame.groupby("key", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
    return {
        "n_compounds": int(len(compound)),
        "n_positive": int(compound.y.sum()),
        "n_negative": int((1 - compound.y).sum()),
        "auroc": float(roc_auc_score(compound.y, compound.p)),
        "average_precision": float(average_precision_score(compound.y, compound.p)),
        "brier": float(brier_score_loss(compound.y, compound.p)),
    }


def split_iterator(y, split_name, repeat):
    if split_name == "random_condition_row":
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + repeat)
        return cv.split(np.zeros(len(y)), y)
    group_map = {
        "compound_grouped": conditions.key.to_numpy(),
        "murcko_scaffold_grouped": conditions.murcko_scaffold.astype(str).to_numpy(),
        "butina_cluster_grouped": conditions["butina_cluster_0.40"].astype(str).to_numpy(),
    }
    groups = group_map[split_name]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + repeat)
    return cv.split(np.zeros(len(y)), y, groups)


def evaluate(endpoint, representation, X, split_names, repeats=5, permuted=False):
    compound_labels = conditions[["key", endpoint]].drop_duplicates("key").set_index("key")[endpoint]
    rows = []
    for repeat in range(repeats):
        if permuted:
            rng = np.random.default_rng(SEED + 1000 + repeat)
            perm = compound_labels.copy()
            perm.iloc[:] = rng.permutation(perm.to_numpy())
            y = conditions.key.map(perm).astype(int).to_numpy()
        else:
            y = conditions[endpoint].astype(int).to_numpy()
        for split_name in split_names:
            pred = np.full(len(y), np.nan)
            fold = np.full(len(y), -1)
            for fold_id, (train, test) in enumerate(split_iterator(y, split_name, repeat)):
                if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
                    continue
                model = {"identity": identity_model, "structure": structure_model,
                         "expression": expression_model}[representation]
                model.fit(X[train], y[train])
                pred[test] = model.predict_proba(X[test])[:, 1]
                fold[test] = fold_id
            keep = np.isfinite(pred)
            result_frame = pd.DataFrame({"key": conditions.loc[keep, "key"], "y": y[keep],
                                         "p": pred[keep], "fold": fold[keep]})
            if result_frame.key.nunique() < 10 or result_frame.y.nunique() < 2:
                continue
            metrics = aggregate_metrics(result_frame)
            rows.append({"endpoint": endpoint, "representation": representation,
                         "analysis": "compound_label_permutation" if permuted else "observed_labels",
                         "split": split_name, "repeat": repeat,
                         "n_condition_rows": int(keep.sum()), **metrics})
    return rows


endpoints = ["hypertrophy", "any_nonspontaneous_29d_liver_finding"]
results = []
for endpoint in endpoints:
    results += evaluate(endpoint, "identity", X_identity,
                        ["random_condition_row", "compound_grouped"], repeats=10, permuted=False)
    results += evaluate(endpoint, "identity", X_identity,
                        ["random_condition_row", "compound_grouped"], repeats=200, permuted=True)
    results += evaluate(endpoint, "structure", X_structure,
                        ["random_condition_row", "compound_grouped", "murcko_scaffold_grouped",
                         "butina_cluster_grouped"], repeats=5, permuted=False)
    results += evaluate(endpoint, "expression", X_expression,
                        ["random_condition_row", "compound_grouped"], repeats=5, permuted=False)

metrics = pd.DataFrame(results)
metrics.to_csv(OUT / "tggates_repeated_measure_audit_metrics.csv", index=False)
summary = metrics.groupby(["endpoint", "representation", "analysis", "split"], as_index=False).agg(
    n_runs=("repeat", "size"), n_compounds=("n_compounds", "median"),
    auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
    ap_mean=("average_precision", "mean"), brier_mean=("brier", "mean"))
summary.to_csv(OUT / "tggates_repeated_measure_audit_summary.csv", index=False)
conditions.to_csv(OUT / "tggates_repeated_condition_manifest.csv", index=False)
compound_table.to_csv(OUT / "tggates_repeated_compound_manifest.csv", index=False)

support = {
    "dataset": "Open TG-GATEs rat liver repeated-dose",
    "n_condition_rows": int(len(conditions)),
    "n_compounds": int(conditions.key.nunique()),
    "n_timepoints": int(conditions.time.nunique()),
    "timepoints": sorted(conditions.time.unique().tolist()),
    "median_conditions_per_compound": float(conditions.groupby("key").size().median()),
    "n_scaffolds": int(compound_table.murcko_scaffold.nunique()),
    "n_butina_clusters_0_40": int(compound_table["butina_cluster_0.40"].nunique()),
    "endpoints": {endpoint: {
        "positive_compounds": int(conditions[["key", endpoint]].drop_duplicates("key")[endpoint].sum()),
        "negative_compounds": int((1 - conditions[["key", endpoint]].drop_duplicates("key")[endpoint]).sum()),
    } for endpoint in endpoints},
    "prediction_unit": "compound; condition-row probabilities averaged before scoring",
    "permutation_unit": "compound",
}
(OUT / "tggates_repeated_measure_audit.json").write_text(json.dumps(support, indent=2), encoding="utf-8")
print(json.dumps(support, indent=2))
print(summary.to_string(index=False))
