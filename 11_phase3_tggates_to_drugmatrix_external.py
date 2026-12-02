from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "phase3_baseline_generalization"

def norm(x):
    return re.sub(r"[^a-z0-9%+]", "", str(x).casefold())

tgz = np.load(OUT / "tggates_highdose_log2fc.npz", allow_pickle=False)
Xt, tg_genes = tgz["X"], tgz["genes"].astype(str)
tm = pd.read_csv(OUT / "tggates_highdose_signature_metadata.csv")
dmz = np.load(OUT / "drugmatrix_strict_control_log2fc.npz", allow_pickle=True)
Xd, dm_genes = dmz["X"], dmz["genes"].astype(str)
dm = pd.read_csv(OUT / "drugmatrix_strict_control_signature_metadata.csv")
if set(tg_genes) != set(dm_genes):
    raise ValueError("TG-GATEs and DrugMatrix gene sets differ")
order = pd.Index(dm_genes).get_indexer(tg_genes)
Xd = Xd[:, order]

cur = pd.read_csv(ROOT / "data_raw" / "drugmatrix_metadata" /
                  "Drugmatrix_Curated_Chemicals_With_SMILES.txt", sep="\t", encoding="latin1")
cur["key"] = cur.COMPOUND_NAME.map(norm)
cur = cur.drop_duplicates("key")
dm = dm.merge(cur[["key", "SMILES"]], on="key", how="left", validate="many_to_one")

def fp(smi):
    mol = Chem.MolFromSmiles(smi)
    return AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)

tg_rd = [fp(s) for s in tm.smiles]
dm_unique = dm[["key", "chemical", "SMILES"]].drop_duplicates("key").copy()
dm_unique = dm_unique.loc[dm_unique.SMILES.notna()].copy()
dm_unique["rd_fp"] = [fp(s) for s in dm_unique.SMILES]
dm_unique["max_tanimoto_to_tg"] = [max(DataStructs.TanimotoSimilarity(x, t) for t in tg_rd)
                                    for x in dm_unique.rd_fp]
dm = dm.merge(dm_unique[["key", "max_tanimoto_to_tg"]], on="key", how="left")

expr_model = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("select", SelectKBest(f_classif, k=min(200, Xt.shape[1]))),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(solver="liblinear", C=0.1, class_weight="balanced",
                               max_iter=2000, random_state=20261029))])
fp_model = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(solver="liblinear", C=0.1, class_weight="balanced",
                               max_iter=2000, random_state=20261029))])

Ft = np.asarray([AllChem.GetMorganGenerator(radius=2, fpSize=2048)
                 .GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in tm.smiles], dtype=np.float32)
valid_dm_struct = dm.SMILES.notna()
Fd = np.asarray([AllChem.GetMorganGenerator(radius=2, fpSize=2048)
                 .GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in dm.loc[valid_dm_struct, "SMILES"]],
                dtype=np.float32)

def metrics(z, probability, endpoint, representation, aggregation, subset):
    q = z[["key", endpoint, "max_tanimoto_to_tg"]].copy()
    q["p"] = probability
    fun = "mean" if aggregation == "mean" else "max"
    c = q.groupby("key", as_index=False).agg(
        y=(endpoint, "first"), p=("p", fun),
        max_tanimoto_to_tg=("max_tanimoto_to_tg", "first"))
    if subset == "unseen_name":
        c = c.loc[~c.key.isin(set(tm.key))]
    if c.y.nunique() < 2:
        return None
    return {"endpoint": endpoint, "representation": representation,
            "aggregation": aggregation, "subset": subset, "n_compounds": len(c),
            "n_positive": int(c.y.sum()), "n_negative": int((1-c.y).sum()),
            "median_max_tanimoto": float(c.max_tanimoto_to_tg.median()),
            "auroc": roc_auc_score(c.y, c.p),
            "average_precision": average_precision_score(c.y, c.p),
            "brier": brier_score_loss(c.y, c.p)}

rows = []
pred_rows = []
for endpoint in ["hypertrophy", "necrosis"]:
    y = tm[endpoint].astype(int).to_numpy()
    expr_model.fit(Xt, y)
    pe = expr_model.predict_proba(Xd)[:, 1]
    fp_model.fit(Ft, y)
    ps = np.full(len(dm), np.nan)
    ps[valid_dm_struct.to_numpy()] = fp_model.predict_proba(Fd)[:, 1]
    for representation, mask, p in [("expression", np.ones(len(dm), dtype=bool), pe),
                                     ("structure", valid_dm_struct.to_numpy(), ps[valid_dm_struct])]:
        z = dm.loc[mask].copy()
        for aggregation in ["mean", "max"]:
            for subset in ["all_external", "unseen_name"]:
                r = metrics(z, p, endpoint, representation, aggregation, subset)
                if r: rows.append(r)
        for idx, prob in zip(z.index, p):
            pred_rows.append({"endpoint": endpoint, "representation": representation,
                              "condition_index": int(idx), "key": dm.loc[idx, "key"],
                              "probability": float(prob)})

res = pd.DataFrame(rows)
res.to_csv(OUT / "tggates_to_drugmatrix_external_metrics.csv", index=False)
pd.DataFrame(pred_rows).to_csv(OUT / "tggates_to_drugmatrix_condition_predictions.csv", index=False)
dm_unique.drop(columns="rd_fp").to_csv(OUT / "drugmatrix_strict_compound_similarity.csv", index=False)
audit = {"tg_training_compounds": len(tm), "dm_strict_conditions": len(dm),
         "dm_strict_compounds": int(dm.key.nunique()),
         "dm_strict_unseen_name_compounds": int((~dm.drop_duplicates('key').key.isin(set(tm.key))).sum()),
         "dm_compounds_with_structure": int(dm_unique.key.nunique())}
(OUT / "tggates_to_drugmatrix_external_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
print(res.to_string(index=False))
