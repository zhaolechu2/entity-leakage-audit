from pathlib import Path
import json
import re
import anndata as ad
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RMA = ROOT / "data_raw" / "tggates_phh_zenodo_20204514" / "rma_human.tsv"
ATTR = ROOT / "data_raw" / "open_tggates_metadata" / "open_tggates_cel_file_attribute" / "open_tggates_cel_file_attribute.csv"
DILI = ROOT / "data_raw" / "dilimap_public"
OUT = ROOT / "phase2_human_dili_audit"
OUT.mkdir(parents=True, exist_ok=True)

def key(x):
    return re.sub(r"[^a-z0-9]", "", str(x).casefold())

columns = pd.read_csv(RMA, sep="\t", nrows=0).columns.astype(str).tolist()
barcodes = columns[1:]
attr = pd.read_csv(ATTR, encoding="cp932")
phh = attr.loc[(attr.SPECIES == "Human") & (attr.EXP_TEST_TYPE == "in vitro")].copy()
phh["in_rma_matrix"] = phh.BARCODE.astype(str).isin(barcodes)
matrix_attr = phh.loc[phh.in_rma_matrix].copy()

train = ad.read_h5ad(DILI / "training_data_pathways.h5ad").obs
valid = ad.read_h5ad(DILI / "validation_data_pathways.h5ad").obs
labels = pd.concat([
    train[["compound_name", "DILI_label_binary", "DILIrank"]],
    valid[["compound_name", "DILI_label_binary", "DILIrank"]],
], ignore_index=True).drop_duplicates()
labels["name_key"] = labels.compound_name.map(key)
label_by_name = labels.groupby("name_key", as_index=False).agg(
    dilimap_name=("compound_name", "first"),
    n_binary_labels=("DILI_label_binary", lambda x: x.dropna().nunique()),
    binary_label=("DILI_label_binary", lambda x: "|".join(sorted(set(x.dropna().astype(str))))),
    dilirank=("DILIrank", lambda x: "|".join(sorted(set(x.dropna().astype(str))))),
)

compounds = matrix_attr.groupby("COMPOUND_NAME", as_index=False).agg(
    n_samples=("BARCODE", "size"), n_dose_levels=("DOSE_LEVEL", "nunique"),
    n_timepoints=("SACRIFICE_PERIOD", "nunique"))
compounds["name_key"] = compounds.COMPOUND_NAME.map(key)
linked = compounds.merge(label_by_name, on="name_key", how="left", validate="one_to_one")
linked["has_dilimap_curated_record"] = linked.dilimap_name.notna()
linked["has_resolved_binary_label"] = linked.binary_label.isin(["DILI", "No DILI"])
linked.to_csv(OUT / "tggates_phh_compound_dili_linkage.csv", index=False)

missing = phh.loc[~phh.in_rma_matrix, ["BARCODE", "COMPOUND_NAME", "DOSE_LEVEL", "SACRIFICE_PERIOD"]]
missing.to_csv(OUT / "tggates_phh_samples_not_in_rma_matrix.csv", index=False)

summary = {
    "rma_gene_rows_expected": 20414,
    "rma_sample_columns": len(barcodes),
    "official_phh_attribute_rows": len(phh),
    "rma_columns_matched_to_official_attributes": int(matrix_attr.BARCODE.nunique()),
    "rma_columns_without_official_attribute": len(set(barcodes) - set(phh.BARCODE.astype(str))),
    "official_phh_rows_not_in_rma": int((~phh.in_rma_matrix).sum()),
    "rma_phh_compounds": int(compounds.COMPOUND_NAME.nunique()),
    "compounds_with_dilimap_curated_record": int(linked.has_dilimap_curated_record.sum()),
    "compounds_with_resolved_binary_dili_label": int(linked.has_resolved_binary_label.sum()),
    "resolved_dili_positive": int((linked.binary_label == "DILI").sum()),
    "resolved_dili_negative": int((linked.binary_label == "No DILI").sum()),
    "label_conflicts": int((linked.n_binary_labels.fillna(0) > 1).sum()),
}
(OUT / "tggates_phh_linkage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(linked.binary_label.value_counts(dropna=False).to_string())
