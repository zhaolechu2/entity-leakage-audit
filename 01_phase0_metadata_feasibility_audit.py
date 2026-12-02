from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "open_tggates_metadata"
OUT = ROOT / "phase0_feasibility_audit"
OUT.mkdir(parents=True, exist_ok=True)

def read(name):
    path = RAW / name / f"{name}.csv"
    return pd.read_csv(path, encoding="cp932")

main = read("open_tggates_main")
cel = read("open_tggates_cel_file_attribute")
path = read("open_tggates_pathology")

avail_cols = [
    "Human - in vitro", "Rat - in vitro",
    "Rat - in vivo - Liver - Single", "Rat - in vivo - Liver - Repeat",
    "Rat - in vivo - Kidney - Single", "Rat - in vivo - Kidney - Repeat",
]
availability = []
for col in avail_cols:
    availability.append({
        "data_layer": col,
        "n_compounds": int(main[col].notna().sum()),
    })
pd.DataFrame(availability).to_csv(OUT / "dataset_layer_counts.csv", index=False)

human_iv = set(cel.loc[(cel.SPECIES == "Human") & (cel.EXP_TEST_TYPE == "in vitro"), "COMPOUND_NAME"])
rat_iv = set(cel.loc[(cel.SPECIES == "Rat") & (cel.EXP_TEST_TYPE == "in vitro"), "COMPOUND_NAME"])
rat_single = set(cel.loc[(cel.SPECIES == "Rat") & (cel.EXP_TEST_TYPE == "in vivo") &
                         (cel.SINGLE_REPEAT_TYPE == "Single") & (cel.ORGAN == "Liver"), "COMPOUND_NAME"])
rat_repeat = set(cel.loc[(cel.SPECIES == "Rat") & (cel.EXP_TEST_TYPE == "in vivo") &
                         (cel.SINGLE_REPEAT_TYPE == "Repeat") & (cel.ORGAN == "Liver"), "COMPOUND_NAME"])
rat_29 = set(cel.loc[(cel.SPECIES == "Rat") & (cel.EXP_TEST_TYPE == "in vivo") &
                     (cel.SINGLE_REPEAT_TYPE == "Repeat") & (cel.ORGAN == "Liver") &
                     (cel.SACRIFICE_PERIOD == "29 day"), "COMPOUND_NAME"])

sets = {
    "human_in_vitro": human_iv,
    "rat_in_vitro": rat_iv,
    "rat_liver_single": rat_single,
    "rat_liver_repeat": rat_repeat,
    "rat_liver_repeat_29d": rat_29,
    "PHH_and_rat_29d": human_iv & rat_29,
    "PHH_RPH_rat_single_rat_29d": human_iv & rat_iv & rat_single & rat_29,
}
pd.DataFrame([{"set": k, "n_compounds": len(v)} for k, v in sets.items()]).to_csv(
    OUT / "compound_intersection_counts.csv", index=False
)

eligible = sorted(human_iv & rat_29)
pd.DataFrame({"COMPOUND_NAME": eligible}).to_csv(OUT / "eligible_PHH_rat29d_compounds.csv", index=False)

# SP_FLG marks spontaneous/background findings in the source table. Primary positives
# require a treated animal, 29-day liver examination, and SP_FLG=False.
p29 = path.loc[(path.ORGAN == "Liver") & (path.SACRIFICE_PERIOD == "29 day")].copy()
p29_treated = p29.loc[p29.DOSE_LEVEL != "Control"].copy()
p29_primary = p29_treated.loc[p29_treated.SP_FLG == False].copy()  # noqa: E712
p29_primary = p29_primary.loc[p29_primary.COMPOUND_NAME.isin(eligible)].copy()

raw_endpoint = (
    p29_primary.groupby("FINDING_TYPE")
    .agg(n_compounds=("COMPOUND_NAME", "nunique"), n_animals=("INDIVIDUAL_ID", "count"))
    .sort_values(["n_compounds", "n_animals"], ascending=False)
    .reset_index()
)
raw_endpoint.to_csv(OUT / "raw_29d_liver_endpoint_support.csv", index=False)

endpoint_terms = {
    "hypertrophy": ["Hypertrophy"],
    "necrosis": ["Necrosis", "Single cell necrosis"],
    "bile_duct_proliferation": ["Proliferation, bile duct"],
    "fibrosis": ["Fibrosis"],
    "fatty_degeneration": ["Degeneration, fatty"],
    "inflammatory_infiltration": [
        "Cellular infiltration", "Cellular infiltration, mononuclear cell",
        "Microgranuloma", "Granuloma",
    ],
    "cytoplasmic_vacuolization": ["Vacuolization, cytoplasmic"],
    "hepatocellular_degeneration": [
        "Degeneration, granular, eosinophilic", "Degeneration, hydropic",
        "Swelling",
    ],
}

rows = []
compound_matrix = pd.DataFrame(index=eligible)
for endpoint, terms in endpoint_terms.items():
    positive = set(p29_primary.loc[p29_primary.FINDING_TYPE.isin(terms), "COMPOUND_NAME"])
    compound_matrix[endpoint] = compound_matrix.index.isin(positive).astype(int)
    rows.append({
        "endpoint": endpoint,
        "n_positive_compounds": len(positive),
        "n_negative_compounds": len(eligible) - len(positive),
        "positive_prevalence": len(positive) / len(eligible) if eligible else None,
        "passes_15_positive_gate": len(positive) >= 15,
        "source_terms": " | ".join(terms),
    })

any_positive = set(p29_primary.COMPOUND_NAME)
compound_matrix["any_nonspontaneous_29d_liver_finding"] = compound_matrix.index.isin(any_positive).astype(int)
rows.append({
    "endpoint": "any_nonspontaneous_29d_liver_finding",
    "n_positive_compounds": len(any_positive),
    "n_negative_compounds": len(eligible) - len(any_positive),
    "positive_prevalence": len(any_positive) / len(eligible) if eligible else None,
    "passes_15_positive_gate": len(any_positive) >= 15,
    "source_terms": "all non-spontaneous liver findings",
})

endpoint_support = pd.DataFrame(rows).sort_values("n_positive_compounds", ascending=False)
endpoint_support.to_csv(OUT / "grouped_endpoint_support.csv", index=False)
compound_matrix.index.name = "COMPOUND_NAME"
compound_matrix.reset_index().to_csv(OUT / "compound_endpoint_matrix.csv", index=False)

grade_order = {"P": 0, "minimal": 1, "slight": 2, "moderate": 3, "severe": 4}
p29_primary["grade_numeric"] = p29_primary.GRADE_TYPE.map(grade_order)
severity = (
    p29_primary.groupby(["COMPOUND_NAME", "FINDING_TYPE"])
    .agg(max_grade=("grade_numeric", "max"), affected_records=("INDIVIDUAL_ID", "count"))
    .reset_index()
)
severity.to_csv(OUT / "endpoint_severity_by_compound.csv", index=False)

summary = {
    "total_database_compounds": int(main.COMPOUND_NAME.nunique()),
    "human_in_vitro_compounds": len(human_iv),
    "rat_repeat_29d_liver_compounds": len(rat_29),
    "PHH_rat29d_intersection": len(eligible),
    "four_system_complete_intersection": len(sets["PHH_RPH_rat_single_rat_29d"]),
    "overall_liver_finding_positive": len(any_positive),
    "overall_liver_finding_negative": len(eligible) - len(any_positive),
    "n_grouped_endpoints_passing_15_positive_gate": int(endpoint_support.passes_15_positive_gate.sum()),
    "n_raw_findings": int(p29_primary.FINDING_TYPE.nunique()),
}
(OUT / "phase0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(json.dumps(summary, indent=2))
print("\nGrouped endpoint support")
print(endpoint_support.to_string(index=False))
