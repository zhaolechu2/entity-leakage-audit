from pathlib import Path
import hashlib
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
FILES=[
 "data_raw/rat_liver_unified_zenodo/per_source.tar.gz",
 "data_raw/rat_liver_unified_zenodo/affy_dm_affy.tsv",
 "data_raw/tggates_phh_zenodo_20204514/rma_human.tsv",
 "data_raw/tggates_phh_zenodo_20204514/pairs_metadata.tsv",
 "data_raw/dilimap_public/training_data_pathways.h5ad",
 "data_raw/dilimap_public/validation_data_counts.h5ad",
 "data_raw/dilimap_public/validation_data_deseq2.h5ad",
 "data_raw/dilimap_public/validation_data_pathways.h5ad",
 "data_raw/dilimap_public/compound_DILI_labels.csv",
 "data_raw/open_tggates_metadata/open_tggates_pathology/open_tggates_pathology.csv",
 "data_raw/open_tggates_metadata/open_tggates_cel_file_attribute/open_tggates_cel_file_attribute.csv",
 "data_raw/drugmatrix_metadata/DrugMatrix_Histopathology.xlsx",
 "data_raw/drugmatrix_metadata/Affymetrix_Microarray_Data_Labels.txt",
 "data_raw/drugmatrix_metadata/Drugmatrix_Curated_Chemicals_With_SMILES.txt"]
rows=[]
for rel in FILES:
    p=ROOT/rel; h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""): h.update(chunk)
    rows.append({"relative_path":rel,"bytes":p.stat().st_size,"sha256":h.hexdigest()})
out=ROOT/"phase5_final_robustness"/"DATA_MANIFEST_SHA256.csv"; pd.DataFrame(rows).to_csv(out,index=False)
print(pd.DataFrame(rows).to_string(index=False))
