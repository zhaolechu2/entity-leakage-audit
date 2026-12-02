from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"
OUT = ROOT / "phase3_baseline_generalization"
OUT.mkdir(parents=True, exist_ok=True)

def norm(x):
    return re.sub(r"[^a-z0-9%+]", "", str(x).casefold())

matrix_path = RAW / "rat_liver_unified_zenodo" / "affy_dm_affy.tsv"
mat = pd.read_csv(matrix_path, sep="\t")
genes = mat.iloc[:, 0].astype(str).to_numpy()
sample_names = mat.columns[1:].astype(str).tolist()
barcodes = [re.sub(r"^GSM\d+_", "", x) for x in sample_names]
X = mat.iloc[:, 1:].to_numpy(dtype=np.float32).T
del mat

labels = pd.read_csv(RAW / "drugmatrix_metadata" / "Affymetrix_Microarray_Data_Labels.txt",
                     sep="\t", encoding="latin1")
labels["barcode"] = labels.ARRAY_ID.str.replace(".CEL", "", regex=False)
labels = labels.set_index("barcode").loc[barcodes].reset_index()

hist = pd.read_excel(RAW / "drugmatrix_metadata" / "DrugMatrix_Histopathology.xlsx",
                     sheet_name="DrugMatrix_Histopathology")
animal_study = hist[["ANIMAL_ID", "STUDY_ID"]].drop_duplicates()
if (animal_study.groupby("ANIMAL_ID").STUDY_ID.nunique() > 1).any():
    raise ValueError("Animal maps to more than one DrugMatrix study")
labels = labels.merge(animal_study, on="ANIMAL_ID", how="left", validate="many_to_one")
labels["expr_row"] = np.arange(len(labels))

liver = labels.loc[labels.ORGAN_OR_CELL_TYPE.eq("LIVER") & labels.STUDY_ID.notna()].copy()
controls = liver.loc[liver.CHEMICAL.isna()].copy()
treated = liver.loc[liver.CHEMICAL.notna()].copy()

rows, vectors = [], []
for (study, duration), g in treated.groupby(["STUDY_ID", "DURATION"], dropna=False):
    cg = controls.loc[(controls.STUDY_ID == study) & (controls.DURATION == duration)]
    if cg.empty:
        continue
    cvec = X[cg.expr_row.to_numpy()].mean(axis=0)
    for (chemical, dose, vehicle, route), t in g.groupby(
            ["CHEMICAL", "DOSE", "VEHICLE", "ROUTE"], dropna=False):
        tvec = X[t.expr_row.to_numpy()].mean(axis=0)
        vectors.append(tvec - cvec)
        rows.append({"study_id": study, "chemical": chemical, "key": norm(chemical),
                     "dose": dose, "duration": duration, "vehicle": vehicle, "route": route,
                     "n_treated_reps": len(t), "n_control_reps": len(cg),
                     "treated_animals": "|".join(sorted(t.ANIMAL_ID.astype(str).unique()))})

meta = pd.DataFrame(rows)
S = np.asarray(vectors, dtype=np.float32)
endpoint = pd.read_csv(ROOT / "phase0_feasibility_audit" / "drugmatrix_compound_endpoint_matrix.csv")
endpoint["key"] = endpoint.CHEMICAL.map(norm)
meta = meta.merge(endpoint, on="key", how="left", validate="many_to_one")
meta.to_csv(OUT / "drugmatrix_strict_control_signature_metadata.csv", index=False)
np.savez_compressed(OUT / "drugmatrix_strict_control_log2fc.npz", X=S, genes=genes,
                    condition_ids=np.arange(len(meta)))

support = []
for e in ["necrosis", "hypertrophy", "lipid_accumulation", "degeneration"]:
    by_compound = meta[["key", e]].drop_duplicates()
    support.append({"endpoint": e, "n_conditions": len(meta),
                    "n_compounds": by_compound.key.nunique(),
                    "positive_compounds": int(by_compound[e].sum()),
                    "negative_compounds": int((1 - by_compound[e]).sum())})
summary = {"matrix_samples": len(barcodes), "matrix_genes": len(genes),
           "liver_samples_with_pathology_study": len(liver),
           "treated_samples_with_pathology_study": len(treated),
           "control_samples_with_pathology_study": len(controls),
           "strict_matched_conditions": len(meta),
           "strict_matched_compounds": int(meta.key.nunique()),
           "studies_with_strict_signatures": int(meta.study_id.nunique()),
           "endpoint_support": support}
(OUT / "drugmatrix_signature_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
