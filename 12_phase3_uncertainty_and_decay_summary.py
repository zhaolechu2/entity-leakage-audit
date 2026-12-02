from pathlib import Path
import json

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "phase3_baseline_generalization"
RNG = np.random.default_rng(20261029)

def metric_values(y, p):
    return (roc_auc_score(y, p), average_precision_score(y, p), brier_score_loss(y, p))

def stratified_bootstrap(z, n_boot=5000):
    pos, neg = np.flatnonzero(z.y.to_numpy() == 1), np.flatnonzero(z.y.to_numpy() == 0)
    vals = []
    for _ in range(n_boot):
        idx = np.r_[RNG.choice(pos, len(pos), replace=True), RNG.choice(neg, len(neg), replace=True)]
        vals.append(metric_values(z.y.to_numpy()[idx], z.p.to_numpy()[idx]))
    vals = np.asarray(vals)
    point = metric_values(z.y, z.p)
    out = {}
    for j, name in enumerate(["auroc", "average_precision", "brier"]):
        out[name] = point[j]
        out[name + "_lo"] = np.quantile(vals[:, j], .025)
        out[name + "_hi"] = np.quantile(vals[:, j], .975)
    return out

# DILImap strict external predictions and chemical distance.
dp = pd.read_csv(OUT / "dilimap_compound_predictions.csv")
dp = dp.loc[dp.evaluation.eq("external_validation")].copy()
train = ad.read_h5ad(ROOT / "data_raw" / "dilimap_public" / "training_data_pathways.h5ad").obs
valid = ad.read_h5ad(ROOT / "data_raw" / "dilimap_public" / "validation_data_pathways.h5ad").obs
def fp(s):
    return AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(Chem.MolFromSmiles(s))
tr = train[["compound_name", "smiles"]].dropna().drop_duplicates("compound_name")
va = valid[["compound_name", "smiles"]].dropna().drop_duplicates("compound_name")
trfp = [fp(x) for x in tr.smiles]
sim = {r.compound_name: max(DataStructs.TanimotoSimilarity(fp(r.smiles), x) for x in trfp)
       for r in va.itertuples() if r.compound_name not in set(tr.compound_name)}
dp["max_tanimoto"] = dp.compound.map(sim)

ci_rows, distance_rows = [], []
for representation, z in dp.groupby("representation"):
    ci_rows.append({"benchmark": "DILImap external", "endpoint": "DILI",
                    "representation": representation, "aggregation": "mean",
                    "subset": "strict_unseen", "n_compounds": len(z),
                    **stratified_bootstrap(z)})
    rho, pval = spearmanr(z.max_tanimoto, np.abs(z.y - z.p), nan_policy="omit")
    distance_rows.append({"benchmark": "DILImap external", "endpoint": "DILI",
                          "representation": representation, "n_compounds": len(z),
                          "spearman_similarity_abs_error": rho, "p_value": pval})

# DrugMatrix compound-level predictions under both aggregation rules.
pred = pd.read_csv(OUT / "tggates_to_drugmatrix_condition_predictions.csv")
meta = pd.read_csv(OUT / "drugmatrix_strict_control_signature_metadata.csv").reset_index(names="condition_index")
tgkeys = set(pd.read_csv(OUT / "tggates_highdose_signature_metadata.csv").key)
for (endpoint, representation), q in pred.groupby(["endpoint", "representation"]):
    q = q.merge(meta[["condition_index", "key", endpoint]], on=["condition_index", "key"], validate="one_to_one")
    similarity = pd.read_csv(OUT / "drugmatrix_strict_compound_similarity.csv")[["key", "max_tanimoto_to_tg"]]
    for aggregation in ["mean", "max"]:
        c = q.groupby("key", as_index=False).agg(y=(endpoint, "first"), p=("probability", aggregation))
        c = c.merge(similarity, on="key", how="left")
        for subset in ["all_external", "unseen_name"]:
            z = c if subset == "all_external" else c.loc[~c.key.isin(tgkeys)]
            ci_rows.append({"benchmark": "TG-GATEs to DrugMatrix", "endpoint": endpoint,
                            "representation": representation, "aggregation": aggregation,
                            "subset": subset, "n_compounds": len(z), **stratified_bootstrap(z)})
            rho, pval = spearmanr(z.max_tanimoto_to_tg, np.abs(z.y - z.p), nan_policy="omit")
            distance_rows.append({"benchmark": "TG-GATEs to DrugMatrix", "endpoint": endpoint,
                                  "representation": representation, "aggregation": aggregation,
                                  "subset": subset, "n_compounds": len(z),
                                  "spearman_similarity_abs_error": rho, "p_value": pval})

ci = pd.DataFrame(ci_rows)
ci.to_csv(OUT / "external_bootstrap_confidence_intervals.csv", index=False)
distance = pd.DataFrame(distance_rows)
distance.to_csv(OUT / "similarity_error_associations.csv", index=False)

# Quantify leakage and external-generalization gaps from the prespecified baseline tables.
dmet = pd.read_csv(OUT / "dilimap_leakage_external_metrics.csv")
gap_rows = []
for representation in dmet.representation.unique():
    a = dmet.loc[(dmet.representation == representation) &
                 (dmet.evaluation == "random_dose_row")].sort_values("repeat")
    b = dmet.loc[(dmet.representation == representation) &
                 (dmet.evaluation == "compound_grouped")].sort_values("repeat")
    gap = a.auroc.to_numpy() - b.auroc.to_numpy()
    gap_rows.append({"contrast": "DILImap random-dose minus compound-grouped",
                     "endpoint": "DILI", "representation": representation,
                     "gap_mean": gap.mean(), "gap_sd": gap.std(ddof=1),
                     "gap_min": gap.min(), "gap_max": gap.max()})

tgint = pd.read_csv(OUT / "tggates_internal_split_summary.csv")
for endpoint in ["hypertrophy", "necrosis"]:
    internal = tgint.loc[(tgint.endpoint == endpoint) & (tgint.representation == "expression") &
                         (tgint.split == "random_compound"), "auroc_mean"].iloc[0]
    ext = ci.loc[(ci.benchmark == "TG-GATEs to DrugMatrix") & (ci.endpoint == endpoint) &
                 (ci.representation == "expression") & (ci.aggregation == "mean") &
                 (ci.subset == "unseen_name"), "auroc"].iloc[0]
    gap_rows.append({"contrast": "TG-GATEs internal minus unseen DrugMatrix external",
                     "endpoint": endpoint, "representation": "expression",
                     "gap_mean": internal - ext, "gap_sd": np.nan,
                     "gap_min": np.nan, "gap_max": np.nan})
gaps = pd.DataFrame(gap_rows)
gaps.to_csv(OUT / "performance_decay_summary.csv", index=False)

summary = {"external_ci_rows": len(ci), "similarity_error_tests": len(distance),
           "performance_gap_contrasts": len(gaps)}
(OUT / "phase3_uncertainty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print("\nPerformance gaps")
print(gaps.to_string(index=False))
print("\nExternal confidence intervals")
print(ci.to_string(index=False))
print("\nSimilarity-error associations")
print(distance.to_string(index=False))
