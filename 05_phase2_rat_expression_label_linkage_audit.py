from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PER_SOURCE = (
    ROOT
    / "data_raw"
    / "rat_liver_unified_zenodo"
    / "extracted"
    / "per_source"
)
PHASE0 = ROOT / "phase0_feasibility_audit"
OUT = ROOT / "phase2_rat_expression_linkage_audit"
OUT.mkdir(parents=True, exist_ok=True)


def norm_name(value):
    if pd.isna(value):
        return ""
    return re.sub(r"[^a-z0-9%+]", "", str(value).casefold())


def load_source(stem):
    meta = pd.read_csv(PER_SOURCE / f"{stem}_metadata.tsv", sep="\t")
    z = np.load(PER_SOURCE / f"{stem}_expr.npz", allow_pickle=False)
    expr = z["expr"]
    genes = z["gene_ids"].astype(str)
    if expr.shape != (len(genes), len(meta)):
        raise ValueError(
            f"{stem}: expression {expr.shape} does not match genes={len(genes)}, metadata={len(meta)}"
        )
    return meta, expr, genes


source_rows = []
loaded = {}
for stem in [
    "tggates_repeat",
    "tggates_single",
    "dm_affy",
    "dm_codelink",
    "gse8858",
]:
    meta, expr, genes = load_source(stem)
    loaded[stem] = (meta, expr, genes)
    treated = meta.loc[meta["dose_value"].fillna(0).astype(float) > 0].copy()
    source_rows.append(
        {
            "source": stem,
            "n_expression_conditions": int(expr.shape[1]),
            "n_genes": int(expr.shape[0]),
            "n_metadata_rows": int(len(meta)),
            "n_unique_drugs_all": int(meta["drug_norm"].nunique()),
            "n_treated_conditions": int(len(treated)),
            "n_treated_drugs": int(treated["drug_norm"].nunique()),
            "finite_fraction": float(np.isfinite(expr).mean()),
            "n_all_nan_genes": int(np.isnan(expr).all(axis=1).sum()),
            "n_all_constant_genes": int(
                np.sum(np.nanmax(expr, axis=1) == np.nanmin(expr, axis=1))
            ),
        }
    )

source_qc = pd.DataFrame(source_rows)
source_qc.to_csv(OUT / "per_source_expression_qc.csv", index=False)


# TG-GATEs: link 29-day repeat-dose expression support to the official compound-level
# pathology endpoints created in Phase 0.  This is a coverage audit, not a model fit.
tg_meta = loaded["tggates_repeat"][0].copy()
tg_meta["name_key"] = tg_meta["drug"].map(norm_name)
tg_29 = tg_meta.loc[
    (tg_meta["time"].astype(str).str.casefold() == "29 day")
    & (tg_meta["dose_value"].fillna(0).astype(float) > 0)
].copy()

tg_labels = pd.read_csv(PHASE0 / "compound_endpoint_matrix.csv")
tg_labels["name_key"] = tg_labels["COMPOUND_NAME"].map(norm_name)
tg_link = tg_labels.merge(
    tg_29.groupby("name_key", as_index=False).agg(
        n_29d_treated_conditions=("drug", "size"),
        n_29d_dose_levels=("dose_level", "nunique"),
        n_29d_replicates=("n_reps", "sum"),
    ),
    on="name_key",
    how="left",
    validate="one_to_one",
)
tg_link["has_29d_expression"] = tg_link["n_29d_treated_conditions"].notna()
tg_link.to_csv(OUT / "tggates_pathology_expression_linkage.csv", index=False)


# DrugMatrix: use the animal-linked pathology endpoint matrix from Phase 0 and the
# Affymetrix source only, which matches TG-GATEs' platform and preprocessing.
dm_meta = loaded["dm_affy"][0].copy()
dm_meta["name_key"] = dm_meta["drug"].map(norm_name)
dm_treated = dm_meta.loc[dm_meta["dose_value"].fillna(0).astype(float) > 0].copy()
dm_labels = pd.read_csv(PHASE0 / "drugmatrix_compound_endpoint_matrix.csv")
dm_labels["name_key"] = dm_labels["CHEMICAL"].map(norm_name)
dm_link = dm_labels.merge(
    dm_treated.groupby("name_key", as_index=False).agg(
        n_treated_conditions=("drug", "size"),
        n_timepoints=("time", "nunique"),
        n_replicates=("n_reps", "sum"),
    ),
    on="name_key",
    how="left",
    validate="one_to_one",
)
dm_link["has_affy_expression"] = dm_link["n_treated_conditions"].notna()
dm_link.to_csv(OUT / "drugmatrix_pathology_expression_linkage.csv", index=False)


def endpoint_support(link, availability_col, id_col, endpoints, dataset):
    z = link.loc[link[availability_col]].copy()
    rows = []
    for endpoint in endpoints:
        positive = int((z[endpoint] == 1).sum())
        negative = int((z[endpoint] == 0).sum())
        rows.append(
            {
                "dataset": dataset,
                "endpoint": endpoint,
                "n_expression_linked_compounds": int(z[id_col].nunique()),
                "n_positive": positive,
                "n_negative": negative,
                "positive_prevalence": positive / (positive + negative),
                "passes_minimum_15_per_class": positive >= 15 and negative >= 15,
            }
        )
    return rows


tg_endpoints = [
    c
    for c in tg_labels.columns
    if c not in {"COMPOUND_NAME", "name_key"}
]
dm_endpoints = [
    c
    for c in dm_labels.columns
    if c not in {"CHEMICAL", "name_key"}
]
support = pd.DataFrame(
    endpoint_support(
        tg_link,
        "has_29d_expression",
        "COMPOUND_NAME",
        tg_endpoints,
        "TG-GATEs 29-day repeat",
    )
    + endpoint_support(
        dm_link,
        "has_affy_expression",
        "CHEMICAL",
        dm_endpoints,
        "DrugMatrix Affymetrix",
    )
)
support.to_csv(OUT / "expression_linked_endpoint_support.csv", index=False)


summary = {
    "tggates_29d_labeled_compounds": int(len(tg_link)),
    "tggates_29d_expression_linked_compounds": int(tg_link.has_29d_expression.sum()),
    "tggates_29d_expression_link_rate": float(tg_link.has_29d_expression.mean()),
    "drugmatrix_pathology_labeled_compounds": int(len(dm_link)),
    "drugmatrix_affy_expression_linked_compounds": int(dm_link.has_affy_expression.sum()),
    "drugmatrix_affy_expression_link_rate": float(dm_link.has_affy_expression.mean()),
    "tggates_endpoints_passing_15_per_class": int(
        support.loc[
            support.dataset == "TG-GATEs 29-day repeat",
            "passes_minimum_15_per_class",
        ].sum()
    ),
    "drugmatrix_endpoints_passing_15_per_class": int(
        support.loc[
            support.dataset == "DrugMatrix Affymetrix",
            "passes_minimum_15_per_class",
        ].sum()
    ),
}
(OUT / "phase2_linkage_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

print(json.dumps(summary, indent=2))
print("\nPer-source expression QC")
print(source_qc.to_string(index=False))
print("\nExpression-linked endpoint support")
print(support.to_string(index=False))
