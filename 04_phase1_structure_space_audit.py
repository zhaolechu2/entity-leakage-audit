from pathlib import Path
import json
import re
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"
P0 = ROOT / "phase0_feasibility_audit"
OUT = ROOT / "phase1_structure_space_audit"
OUT.mkdir(parents=True, exist_ok=True)

def norm_name(x):
    return re.sub(r"[^a-z0-9]", "", str(x).casefold())

def valid_smiles(s):
    if pd.isna(s):
        return None
    mol = Chem.MolFromSmiles(str(s))
    if mol is None or mol.GetNumHeavyAtoms() < 2:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

tg = pd.read_csv(
    RAW / "open_tggates_metadata" / "open_tggates_main" / "open_tggates_main.csv",
    encoding="cp932",
)
dm = pd.read_csv(
    RAW / "drugmatrix_metadata" / "Drugmatrix_Curated_Chemicals_With_SMILES.txt",
    sep="\t", encoding="latin1",
)
dm_arrays = pd.read_csv(
    RAW / "drugmatrix_metadata" / "Affymetrix_Microarray_Data_Labels.txt",
    sep="\t", encoding="latin1",
)
dili_book = RAW / "dilimap_metadata" / "41467_2025_65690_MOESM7_ESM.xlsx"
dili = pd.read_excel(dili_book, sheet_name="DILIMAP_RESULTS")
drug_info = pd.read_excel(dili_book, sheet_name="DRUG_INFO")

# Build a local, source-traceable structure dictionary.
structure_map = {}
for _, r in dm.iterrows():
    smi = valid_smiles(r.SMILES)
    if smi:
        structure_map.setdefault(norm_name(r.COMPOUND_NAME), (smi, "DrugMatrix curated SMILES"))
for _, r in drug_info.iterrows():
    smi = valid_smiles(r.get("smiles"))
    if not smi:
        continue
    for col in ("compound_name", "pref_name"):
        if pd.notna(r.get(col)):
            structure_map.setdefault(norm_name(r[col]), (smi, "DILImap DRUG_INFO"))

cache_path = OUT / "pubchem_name_query_cache.csv"
if cache_path.exists():
    cache = pd.read_csv(cache_path).to_dict("records")
else:
    cache = []
cached = {norm_name(x["query_name"]): x for x in cache}

def pubchem_lookup(name):
    key = norm_name(name)
    if key in cached:
        return cached[key]
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" +
           quote(str(name), safe="") +
           "/property/CanonicalSMILES,IsomericSMILES,InChIKey/JSON")
    rec = {"query_name": name, "pubchem_cid": None, "canonical_smiles": None,
           "isomeric_smiles": None, "inchikey": None, "status": "not_found"}
    try:
        response = requests.get(url, timeout=30)
        if response.ok:
            prop = response.json()["PropertyTable"]["Properties"][0]
            rec.update({
                "pubchem_cid": prop.get("CID"),
                "canonical_smiles": prop.get("ConnectivitySMILES", prop.get("CanonicalSMILES")),
                "isomeric_smiles": prop.get("SMILES", prop.get("IsomericSMILES")),
                "inchikey": prop.get("InChIKey"),
                "status": "ok",
            })
        else:
            rec["status"] = f"http_{response.status_code}"
    except Exception as exc:
        rec["status"] = type(exc).__name__
    cache.append(rec)
    cached[key] = rec
    pd.DataFrame(cache).to_csv(cache_path, index=False)
    time.sleep(0.22)
    return rec

# Query PubChem only for TG-GATEs compounds that lack an official local structure.
tg_records = []
for name in tg.COMPOUND_NAME:
    key = norm_name(name)
    if key in structure_map:
        smi, source = structure_map[key]
        status = "local_match"
    else:
        q = pubchem_lookup(name)
        smi = valid_smiles(q.get("isomeric_smiles") or q.get("canonical_smiles"))
        source = "PubChem name query" if smi else None
        status = q.get("status")
    tg_records.append({"dataset": "TG-GATEs", "compound_name": name,
                       "normalized_name": key, "smiles": smi,
                       "structure_source": source, "mapping_status": status})

tg_struct = pd.DataFrame(tg_records)

dm_liver_names = sorted(dm_arrays.loc[
    (dm_arrays.ORGAN_OR_CELL_TYPE == "LIVER") & dm_arrays.CHEMICAL.notna(), "CHEMICAL"
].unique())
dm_records = []
for name in dm_liver_names:
    key = norm_name(name)
    smi, source = structure_map.get(key, (None, None))
    dm_records.append({"dataset": "DrugMatrix", "compound_name": name,
                       "normalized_name": key, "smiles": smi,
                       "structure_source": source,
                       "mapping_status": "local_match" if smi else "unmapped"})
dm_struct = pd.DataFrame(dm_records)

dili_records = []
for name in sorted(dili.compound_name.dropna().unique()):
    key = norm_name(name)
    smi, source = structure_map.get(key, (None, None))
    label_rows = dili.loc[dili.compound_name == name, "True_label"].dropna().astype(str)
    label = label_rows.iloc[0] if len(label_rows) else None
    dili_records.append({"dataset": "DILImap", "compound_name": name,
                         "normalized_name": key, "smiles": smi,
                         "structure_source": source,
                         "mapping_status": "local_match" if smi else "unmapped",
                         "true_label": label})
dili_struct = pd.DataFrame(dili_records)

inventory = pd.concat([tg_struct, dm_struct, dili_struct], ignore_index=True, sort=False)

def add_chemistry(df):
    scaffolds, fps = [], []
    for smi in df.smiles:
        mol = Chem.MolFromSmiles(smi) if pd.notna(smi) else None
        if mol is None:
            scaffolds.append(None); fps.append(None); continue
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaffolds.append(scaffold if scaffold else "[ACYCLIC]")
        fps.append(AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol))
    out = df.copy(); out["murcko_scaffold"] = scaffolds; out["_fp"] = fps
    return out

inventory = add_chemistry(inventory)
inventory.drop(columns="_fp").to_csv(OUT / "structure_inventory.csv", index=False)

eligible_names = set(pd.read_csv(P0 / "eligible_PHH_rat29d_compounds.csv").COMPOUND_NAME)
tg_eligible = inventory[(inventory.dataset == "TG-GATEs") &
                        inventory.compound_name.isin(eligible_names) &
                        inventory._fp.notna()].copy()

def butina_clusters(fps, similarity_cutoff=0.70):
    dists = []
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1 - x for x in sims])
    return Butina.ClusterData(dists, len(fps), 1 - similarity_cutoff,
                              isDistData=True, reordering=True)

clusters = butina_clusters(list(tg_eligible._fp), 0.70)
cluster_id = {}
for cid, members in enumerate(clusters, 1):
    for m in members:
        cluster_id[m] = cid
tg_eligible["similarity_cluster_0.70"] = [cluster_id[i] for i in range(len(tg_eligible))]
tg_eligible.drop(columns="_fp").to_csv(OUT / "tggates_eligible_structure_clusters.csv", index=False)

tg_fps = list(tg_eligible._fp)
def external_similarity(df):
    rows = []
    for _, r in df[df._fp.notna()].iterrows():
        sims = DataStructs.BulkTanimotoSimilarity(r._fp, tg_fps) if tg_fps else []
        max_sim = max(sims) if sims else None
        nearest = tg_eligible.iloc[int(np.argmax(sims))].compound_name if sims else None
        rows.append({"dataset": r.dataset, "compound_name": r.compound_name,
                     "true_label": r.get("true_label"),
                     "max_tanimoto_to_TGGATES": max_sim,
                     "nearest_TGGATES_compound": nearest,
                     "strictly_distant_lt0.5": max_sim < 0.5 if max_sim is not None else None,
                     "moderately_distant_lt0.7": max_sim < 0.7 if max_sim is not None else None})
    return pd.DataFrame(rows)

matched_dm_names = set(pd.read_csv(P0 / "drugmatrix_compound_endpoint_matrix.csv").CHEMICAL)
drug_ext = inventory[(inventory.dataset == "DrugMatrix") &
                     inventory.compound_name.isin(matched_dm_names)]
dili_ext = inventory[(inventory.dataset == "DILImap") & inventory.true_label.isin(["+", "-"])]
extsim = pd.concat([external_similarity(drug_ext), external_similarity(dili_ext)], ignore_index=True)
extsim.to_csv(OUT / "external_max_similarity_to_tggates.csv", index=False)

coverage = inventory.groupby("dataset").agg(
    n_compounds=("compound_name", "nunique"),
    n_with_structure=("smiles", lambda x: x.notna().sum()),
    n_unique_scaffolds=("murcko_scaffold", lambda x: x.dropna().nunique()),
).reset_index()
coverage["structure_coverage"] = coverage.n_with_structure / coverage.n_compounds
coverage.to_csv(OUT / "structure_coverage_summary.csv", index=False)

external_summary = extsim.groupby("dataset").agg(
    n_with_structure=("compound_name", "nunique"),
    median_max_similarity=("max_tanimoto_to_TGGATES", "median"),
    n_max_similarity_lt_0_5=("strictly_distant_lt0.5", "sum"),
    n_max_similarity_lt_0_7=("moderately_distant_lt0.7", "sum"),
).reset_index()
external_summary.to_csv(OUT / "external_structure_distance_summary.csv", index=False)

summary = {
    "tggates_eligible_compounds": len(eligible_names),
    "tggates_eligible_with_structure": int(len(tg_eligible)),
    "tggates_unique_murcko_scaffolds": int(tg_eligible.murcko_scaffold.nunique()),
    "tggates_similarity_clusters_at_0.70": int(tg_eligible["similarity_cluster_0.70"].nunique()),
    "largest_similarity_cluster": int(tg_eligible["similarity_cluster_0.70"].value_counts().max()),
    "acyclic_tggates_compounds": int((tg_eligible.murcko_scaffold == "[ACYCLIC]").sum()),
    "external": external_summary.to_dict("records"),
}
(OUT / "phase1_structure_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(json.dumps(summary, indent=2))
print("\nStructure coverage")
print(coverage.to_string(index=False))
print("\nExternal distance")
print(external_summary.to_string(index=False))
