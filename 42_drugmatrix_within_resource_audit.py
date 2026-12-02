from pathlib import Path
import json
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "journal_of_cheminformatics_submission" / "code_and_reproducibility"
sys.path.insert(0, str(CODE))

from audit_checklist import run_entity_level_permutation_audit  # noqa: E402


OUT = ROOT / "phase11_drugmatrix_audit"
OUT.mkdir(parents=True, exist_ok=True)


def normalized_name(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)


metadata = pd.read_csv(
    ROOT / "data_raw" / "rat_liver_unified_zenodo" / "extracted" /
    "per_source" / "dm_affy_metadata.tsv",
    sep="\t",
)
endpoints = pd.read_csv(
    ROOT / "phase0_feasibility_audit" / "drugmatrix_compound_endpoint_matrix.csv"
)
structures = pd.read_csv(
    ROOT / "phase1_structure_space_audit" / "structure_inventory.csv"
)

endpoints["key"] = normalized_name(endpoints["CHEMICAL"])
structures = (
    structures.loc[
        structures["dataset"].eq("DrugMatrix") & structures["smiles"].notna(),
        ["normalized_name", "smiles"],
    ]
    .drop_duplicates("normalized_name")
)

audit_input = (
    metadata.merge(endpoints, left_on="drug_norm", right_on="key", how="inner")
    .merge(structures, left_on="drug_norm", right_on="normalized_name", how="inner")
)

endpoint_names = ["hypertrophy", "lipid_accumulation", "necrosis"]
summary_rows = []
diagnostic_rows = []

for endpoint_index, endpoint in enumerate(endpoint_names):
    frame = audit_input[["drug_norm", "smiles", endpoint]].rename(
        columns={"drug_norm": "compound_id", endpoint: "label"}
    )
    metrics, report = run_entity_level_permutation_audit(
        frame,
        compound_id="compound_id",
        smiles="smiles",
        label="label",
        n_splits=5,
        n_permutations=200,
        seed=20261120 + endpoint_index * 100,
    )
    metrics.insert(0, "endpoint", endpoint)
    metrics.to_csv(OUT / f"drugmatrix_{endpoint}_audit_metrics.csv", index=False)
    (OUT / f"drugmatrix_{endpoint}_audit_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    observed = metrics.loc[metrics["label_status"].eq("observed")]
    for row in observed.itertuples(index=False):
        summary_rows.append(
            {
                "endpoint": endpoint,
                "representation": row.representation,
                "analysis": "observed_labels",
                "split": row.split,
                "n_compounds": row.n_compounds,
                "n_positive": row.n_positive,
                "n_negative": row.n_negative,
                "auroc_mean": row.auroc,
                "auroc_sd": 0.0,
                "average_precision_mean": row.average_precision,
                "brier_mean": row.brier,
            }
        )
    permuted = metrics.loc[metrics["label_status"].eq("entity_permuted")]
    grouped = (
        permuted.groupby(["representation", "split"], as_index=False)
        .agg(
            n_compounds=("n_compounds", "first"),
            n_positive=("n_positive", "mean"),
            n_negative=("n_negative", "mean"),
            auroc_mean=("auroc", "mean"),
            auroc_sd=("auroc", "std"),
            average_precision_mean=("average_precision", "mean"),
            brier_mean=("brier", "mean"),
        )
    )
    for row in grouped.itertuples(index=False):
        summary_rows.append(
            {
                "endpoint": endpoint,
                "representation": row.representation,
                "analysis": "compound_label_permutation",
                "split": row.split,
                "n_compounds": row.n_compounds,
                "n_positive": row.n_positive,
                "n_negative": row.n_negative,
                "auroc_mean": row.auroc_mean,
                "auroc_sd": row.auroc_sd,
                "average_precision_mean": row.average_precision_mean,
                "brier_mean": row.brier_mean,
            }
        )
    for diagnostic in report["leakage_diagnostics"]:
        diagnostic_rows.append(
            {
                "endpoint": endpoint,
                "representation": diagnostic["representation"],
                "n_paired_permutations": diagnostic["n_paired_permutations"],
                "random_row_auroc_mean": diagnostic["random_row_auroc"]["mean"],
                "random_row_auroc_q025": diagnostic["random_row_auroc"]["q025"],
                "random_row_auroc_q975": diagnostic["random_row_auroc"]["q975"],
                "entity_grouped_auroc_mean": diagnostic["entity_grouped_auroc"]["mean"],
                "entity_grouped_auroc_q025": diagnostic["entity_grouped_auroc"]["q025"],
                "entity_grouped_auroc_q975": diagnostic["entity_grouped_auroc"]["q975"],
                "auroc_gap_mean": diagnostic["random_minus_grouped_auroc_gap"]["mean"],
                "auroc_gap_q025": diagnostic["random_minus_grouped_auroc_gap"]["q025"],
                "auroc_gap_q975": diagnostic["random_minus_grouped_auroc_gap"]["q975"],
                "leakage_evidence": diagnostic["leakage_evidence"],
            }
        )

pd.DataFrame(summary_rows).to_csv(
    OUT / "drugmatrix_within_resource_audit_summary.csv", index=False
)
pd.DataFrame(diagnostic_rows).to_csv(
    OUT / "drugmatrix_within_resource_leakage_diagnostics.csv", index=False
)

manifest = {
    "resource": "DrugMatrix rat-liver Affymetrix",
    "n_condition_rows": int(len(audit_input)),
    "n_compounds": int(audit_input["drug_norm"].nunique()),
    "median_rows_per_compound": float(audit_input.groupby("drug_norm").size().median()),
    "endpoints": endpoint_names,
    "role": "third within-resource replication of the entity-level leakage diagnostic",
}
(OUT / "drugmatrix_within_resource_manifest.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)
print(json.dumps(manifest, indent=2))
