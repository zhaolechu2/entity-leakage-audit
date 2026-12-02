from pathlib import Path
import json
import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "dilimap_public"
OUT = ROOT / "phase2_human_dili_audit"
OUT.mkdir(parents=True, exist_ok=True)
files = {"training_pathways": "training_data_pathways.h5ad",
         "validation_counts": "validation_data_counts.h5ad",
         "validation_deseq2": "validation_data_deseq2.h5ad",
         "validation_pathways": "validation_data_pathways.h5ad"}
objects, qc = {}, []
for layer, filename in files.items():
    a = ad.read_h5ad(RAW / filename)
    objects[layer] = a
    compound = "compound_name" if "compound_name" in a.obs else "COMPOUND"
    dose = "dose_level" if "dose_level" in a.obs else "DOSE_LEVEL"
    x = a.X.toarray() if hasattr(a.X, "toarray") else a.X
    finite_fraction = (
        float(np.isfinite(x).mean())
        if x is not None and np.issubdtype(x.dtype, np.number)
        else None
    )
    qc.append({"layer": layer, "file": filename, "n_rows": a.n_obs,
               "n_features": a.n_vars, "n_compounds": a.obs[compound].nunique(),
               "n_dose_levels": a.obs[dose].nunique(),
               "finite_fraction": finite_fraction,
               "duplicate_obs_names": int(a.obs_names.duplicated().sum())})
pd.DataFrame(qc).to_csv(OUT / "dilimap_layer_qc.csv", index=False)

train, valid = objects["training_pathways"], objects["validation_pathways"]
tc, vc = set(train.obs.compound_name.dropna()), set(valid.obs.compound_name.dropna())
tf, vf = set(train.var_names.astype(str)), set(valid.var_names.astype(str))

def labels(a):
    z = a.obs[["compound_name", "DILI_label_binary", "DILIrank"]].drop_duplicates()
    return z.groupby("compound_name", dropna=False).agg(
        n_binary_labels=("DILI_label_binary", lambda x: x.dropna().nunique()),
        binary_label=("DILI_label_binary", lambda x: "|".join(sorted(set(x.dropna().astype(str))))),
        n_dilirank_labels=("DILIrank", lambda x: x.dropna().nunique()),
        dilirank=("DILIrank", lambda x: "|".join(sorted(set(x.dropna().astype(str)))))).reset_index()

tl, vl = labels(train), labels(valid)
tl.to_csv(OUT / "training_compound_labels.csv", index=False)
vl.to_csv(OUT / "validation_compound_labels.csv", index=False)
rows = []
for cohort, z in [("training", tl), ("validation", vl)]:
    for label, count in z.binary_label.replace("", np.nan).value_counts(dropna=False).items():
        rows.append({"cohort": cohort, "binary_label": label, "n_compounds": int(count)})
pd.DataFrame(rows).to_csv(OUT / "compound_label_support.csv", index=False)

summary = {"public_package_layers_readable": len(objects),
           "training_pathway_rows": train.n_obs, "training_compounds": len(tc),
           "validation_pathway_rows": valid.n_obs, "validation_compounds": len(vc),
           "train_validation_shared_compounds": len(tc & vc),
           "shared_compound_names": sorted(tc & vc),
           "training_pathways": len(tf), "validation_pathways": len(vf),
           "shared_pathways": len(tf & vf), "training_only_pathways": len(tf - vf),
           "validation_only_pathways": len(vf - tf),
           "training_binary_label_conflicts": int((tl.n_binary_labels > 1).sum()),
           "validation_binary_label_conflicts": int((vl.n_binary_labels > 1).sum())}
(OUT / "phase2_human_dili_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(pd.DataFrame(qc).to_string(index=False))
print(pd.DataFrame(rows).to_string(index=False))
