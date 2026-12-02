from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "drugmatrix_metadata"
OUT = ROOT / "phase0_feasibility_audit"
OUT.mkdir(parents=True, exist_ok=True)

hist = pd.read_excel(RAW / "DrugMatrix_Histopathology.xlsx", sheet_name="DrugMatrix_Histopathology")
arrays = pd.read_csv(RAW / "Affymetrix_Microarray_Data_Labels.txt", sep="\t", encoding="latin1")
smiles = pd.read_csv(RAW / "Drugmatrix_Curated_Chemicals_With_SMILES.txt", sep="\t", encoding="latin1")

liver_arrays = arrays.loc[(arrays.ORGAN_OR_CELL_TYPE == "LIVER") & arrays.CHEMICAL.notna()].copy()
liver_hist = hist.loc[hist.TISSUE.str.casefold() == "liver"].copy()

# Animal-level matching avoids relying on inconsistent drug-name spelling between files.
matched = liver_arrays.merge(
    liver_hist[["ANIMAL_ID", "MORPHOLOGY", "SEVERITY", "TEST_ARTICLE", "CASRN"]],
    on="ANIMAL_ID", how="left", validate="many_to_many"
)
matched_compounds = sorted(set(matched.loc[matched.MORPHOLOGY.notna(), "CHEMICAL"]))

endpoint_patterns = {
    "any_recorded_liver_lesion": None,
    "necrosis": "Necrosis",
    "hypertrophy": "Hypertrophy",
    "lipid_accumulation": "Lipid Accumulation",
    "fibrosis": "Fibrosis",
    "bile_duct_hyperplasia": "Bile Duct Hyperplasia",
    "inflammatory_infiltrate": "Inflammatory Cell Infiltrate",
    "degeneration": "Degeneration",
}

rows = []
matrix = pd.DataFrame(index=matched_compounds)
for endpoint, pattern in endpoint_patterns.items():
    if pattern is None:
        z = matched.loc[matched.MORPHOLOGY.notna() &
                        ~matched.MORPHOLOGY.str.contains("No Significant Lesions", case=False, na=False)]
    else:
        z = matched.loc[matched.MORPHOLOGY.str.contains(pattern, case=False, na=False)]
    positive = set(z.CHEMICAL)
    matrix[endpoint] = matrix.index.isin(positive).astype(int)
    rows.append({
        "endpoint": endpoint,
        "n_positive_compounds": len(positive),
        "n_negative_compounds": len(matched_compounds) - len(positive),
        "positive_prevalence": len(positive) / len(matched_compounds) if matched_compounds else None,
        "passes_15_positive_gate": len(positive) >= 15,
    })

support = pd.DataFrame(rows).sort_values("n_positive_compounds", ascending=False)
support.to_csv(OUT / "drugmatrix_endpoint_support.csv", index=False)
matrix.index.name = "CHEMICAL"
matrix.reset_index().to_csv(OUT / "drugmatrix_compound_endpoint_matrix.csv", index=False)

duration = (
    liver_arrays.groupby("DURATION")
    .agg(n_arrays=("ARRAY_ID", "count"), n_compounds=("CHEMICAL", "nunique"))
    .reset_index()
)
duration.to_csv(OUT / "drugmatrix_duration_support.csv", index=False)

smiles_nonempty = smiles.loc[smiles.SMILES.notna() & (smiles.SMILES.astype(str).str.strip() != "")]
summary = {
    "histopathology_rows": int(len(hist)),
    "liver_histopathology_rows": int(len(liver_hist)),
    "liver_histopathology_test_articles": int(liver_hist.TEST_ARTICLE.nunique()),
    "liver_affymetrix_arrays_treated": int(len(liver_arrays)),
    "liver_affymetrix_compounds": int(liver_arrays.CHEMICAL.nunique()),
    "animal_matched_arrays": int(matched.loc[matched.MORPHOLOGY.notna(), "ARRAY_ID"].nunique()),
    "animal_matched_compounds": len(matched_compounds),
    "curated_structure_records": int(len(smiles)),
    "nonempty_smiles_records": int(len(smiles_nonempty)),
    "endpoints_passing_15_positive_gate": int(support.passes_15_positive_gate.sum()),
}
(OUT / "drugmatrix_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(json.dumps(summary, indent=2))
print("\nEndpoint support")
print(support.to_string(index=False))
print("\nDuration support")
print(duration.to_string(index=False))
