from pathlib import Path
import json
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "dilimap_metadata"
TG = ROOT / "data_raw" / "open_tggates_metadata" / "open_tggates_main" / "open_tggates_main.csv"
OUT = ROOT / "phase0_feasibility_audit"
OUT.mkdir(parents=True, exist_ok=True)

book = RAW / "41467_2025_65690_MOESM7_ESM.xlsx"
dili = pd.read_excel(book, sheet_name="DILIMAP_RESULTS")
tgp = pd.read_excel(book, sheet_name="TGP_RESULTS")
tg = pd.read_csv(TG, encoding="cp932")

def norm_name(x):
    return re.sub(r"[^a-z0-9]", "", str(x).casefold())

dili_names = {norm_name(x) for x in dili.compound_name.dropna()}
tg_names = {norm_name(x) for x in tg.COMPOUND_NAME.dropna()}
overlap = dili_names & tg_names
unseen = dili_names - tg_names

label_summary = (
    dili.groupby("True_label", dropna=False)
    .agg(n_rows=("compound_name", "size"), n_compounds=("compound_name", "nunique"))
    .reset_index()
)
label_summary["True_label"] = label_summary.True_label.fillna("unresolved")
label_summary.to_csv(OUT / "dilimap_true_label_support.csv", index=False)

dili_class = (
    dili.groupby("DILI_label", dropna=False)
    .agg(n_rows=("compound_name", "size"), n_compounds=("compound_name", "nunique"))
    .reset_index()
)
dili_class["DILI_label"] = dili_class.DILI_label.fillna("missing")
dili_class.to_csv(OUT / "dilimap_detailed_label_support.csv", index=False)

pd.DataFrame({"normalized_compound_name": sorted(overlap)}).to_csv(
    OUT / "dilimap_tggates_exact_normalized_overlap.csv", index=False
)
pd.DataFrame({"normalized_compound_name": sorted(unseen)}).to_csv(
    OUT / "dilimap_exact_normalized_unseen_compounds.csv", index=False
)

summary = {
    "dilimap_rows": int(len(dili)),
    "dilimap_unique_compounds": int(dili.compound_name.nunique()),
    "dilimap_positive_labeled_rows": int((dili.True_label == "+").sum()),
    "dilimap_negative_labeled_rows": int((dili.True_label == "-").sum()),
    "dilimap_unresolved_rows": int(dili.True_label.isna().sum()),
    "tgp_result_rows": int(len(tgp)),
    "tgp_unique_compounds": int(tgp.compound_name.nunique()),
    "exact_normalized_overlap_with_tggates": len(overlap),
    "exact_normalized_unseen_vs_tggates": len(unseen),
    "note": "Name-only matching is conservative and must later be replaced by InChIKey/CAS matching.",
}
(OUT / "dilimap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(json.dumps(summary, indent=2))
print("\nTrue label support")
print(label_summary.to_string(index=False))
