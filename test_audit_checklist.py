import json
import sys

import pandas as pd
import pytest

from audit_checklist import (
    _cli,
    permute_labels_once_per_entity,
    run_entity_level_permutation_audit,
    validate_report,
)


def synthetic_data():
    smiles = [
        "CCO", "CCN", "CCC", "CCCl", "CCBr", "CC(=O)O",
        "c1ccccc1", "c1ccncc1", "CCOC", "CCCN", "CCS", "CCF",
    ]
    rows = []
    for i, smi in enumerate(smiles):
        for dose in range(3):
            rows.append({"compound": f"C{i:02d}", "smiles": smi, "label": int(i >= 6), "dose": dose})
    return pd.DataFrame(rows)


def test_permutation_is_constant_within_entity():
    df = synthetic_data()
    df["internal_label"] = df["label"]
    y = permute_labels_once_per_entity(df, "compound", "internal_label", 17)
    check = pd.DataFrame({"compound": df.compound, "y": y}).groupby("compound").y.nunique()
    assert check.eq(1).all()


def test_public_api_emits_metrics_and_checklist():
    metrics, report = run_entity_level_permutation_audit(
        synthetic_data(), "compound", "smiles", "label", n_splits=3, n_permutations=20, seed=19
    )
    assert set(metrics["split"]) == {"random_row", "entity_grouped"}
    assert set(metrics["representation"]) == {"identity", "structure"}
    assert len(report["five_item_checklist"]) == 5
    assert all(item["executed"] for item in report["five_item_checklist"])
    assert all("pass" not in item for item in report["five_item_checklist"])
    assert report["schema_version"] == "0.3.1"
    assert report["label_mapping"] == {"0": "0", "1": "1"}
    assert report["structure_diagnostics"]["n_canonical_structure_collisions"] == 0
    validate_report(report)
    assert {d["representation"] for d in report["leakage_diagnostics"]} == {"identity", "structure"}
    assert all(d["n_paired_permutations"] == 20 for d in report["leakage_diagnostics"])
    assert all(d["leakage_evidence"] == "insufficient_permutations" for d in report["leakage_diagnostics"])
    assert report["input"]["n_compounds"] == 12
    overlap = pd.DataFrame(report["split_overlap_diagnostics"])
    assert overlap.loc[overlap.split.eq("entity_grouped"), "test_compound_overlap_fraction"].eq(0).all()
    assert overlap.loc[overlap.split.eq("random_row"), "test_compound_overlap_fraction"].gt(0).all()
    assert overlap.loc[overlap.split.eq("entity_grouped"), "test_rows_from_seen_compounds_fraction"].eq(0).all()


def test_missing_required_column_is_rejected():
    with pytest.raises(ValueError, match="Missing required columns"):
        run_entity_level_permutation_audit(synthetic_data().drop(columns="smiles"), "compound", "smiles", "label")


def test_conflicting_labels_within_compound_are_rejected():
    df = synthetic_data()
    df.loc[df.compound.eq("C00"), "label"] = [0, 1, 0]
    with pytest.raises(ValueError, match="one propagated label"):
        run_entity_level_permutation_audit(df, "compound", "smiles", "label")


def test_conflicting_smiles_within_compound_are_rejected():
    df = synthetic_data()
    df.loc[df.compound.eq("C00"), "smiles"] = ["CCO", "CCN", "CCO"]
    with pytest.raises(ValueError, match="one canonical structure"):
        run_entity_level_permutation_audit(df, "compound", "smiles", "label")


def test_string_labels_require_and_record_positive_class():
    df = synthetic_data()
    df["label"] = df["label"].map({0: "No DILI", 1: "DILI"})
    with pytest.raises(ValueError, match="positive_label is required"):
        run_entity_level_permutation_audit(df, "compound", "smiles", "label", n_permutations=0)
    _, report = run_entity_level_permutation_audit(
        df, "compound", "smiles", "label", positive_label="DILI", n_permutations=0
    )
    assert report["label_mapping"] == {"No DILI": "0", "DILI": "1"}
    validate_report(report)


def test_duplicate_canonical_structures_are_rejected_or_reported():
    df = synthetic_data()
    df.loc[df.compound.eq("C01"), "smiles"] = "C(C)O"
    with pytest.raises(ValueError, match="Canonical structures must not occur"):
        run_entity_level_permutation_audit(df, "compound", "smiles", "label", n_permutations=0)
    _, report = run_entity_level_permutation_audit(
        df, "compound", "smiles", "label", n_permutations=0,
        allow_duplicate_structures=True,
    )
    assert report["structure_diagnostics"]["n_canonical_structure_collisions"] == 1
    assert report["structure_diagnostics"]["n_compounds_in_collisions"] == 2
    validate_report(report)


def test_nonbinary_labels_are_rejected():
    df = synthetic_data()
    df.loc[df.compound.eq("C00"), "label"] = 2
    with pytest.raises(ValueError, match="Binary labels"):
        run_entity_level_permutation_audit(df, "compound", "smiles", "label")


def test_invalid_smiles_is_rejected():
    df = synthetic_data()
    df.loc[df.compound.eq("C00"), "smiles"] = "not_a_smiles"
    with pytest.raises(ValueError, match="could not parse SMILES"):
        run_entity_level_permutation_audit(df, "compound", "smiles", "label", n_splits=3, n_permutations=0)


def test_invalid_analysis_parameters_are_rejected():
    df = synthetic_data()
    with pytest.raises(ValueError, match="n_splits"):
        run_entity_level_permutation_audit(df, "compound", "smiles", "label", n_splits=1)
    with pytest.raises(ValueError, match="n_permutations"):
        run_entity_level_permutation_audit(df, "compound", "smiles", "label", n_permutations=-1)
    with pytest.raises(ValueError, match="fingerprint_bits"):
        run_entity_level_permutation_audit(df, "compound", "smiles", "label", fingerprint_bits=4)


def test_grouped_split_adapts_to_entity_level_class_support():
    df = synthetic_data()
    metrics, report = run_entity_level_permutation_audit(
        df, "compound", "smiles", "label", n_splits=10, n_permutations=1, seed=23
    )
    assert not metrics.empty
    assert report["configuration"]["n_splits"] == 10


def test_output_schema_and_permutation_count_are_stable():
    metrics, report = run_entity_level_permutation_audit(
        synthetic_data(), "compound", "smiles", "label", n_splits=3, n_permutations=3, seed=29
    )
    assert set(["label_status", "permutation", "representation", "split", "auroc", "brier"]).issubset(metrics.columns)
    assert sorted(metrics.loc[metrics.label_status.eq("entity_permuted"), "permutation"].unique()) == [1, 2, 3]
    assert report["schema_version"] == "0.3.1"
    validate_report(report)


def test_cli_records_positive_class_and_writes_valid_report(tmp_path, monkeypatch):
    frame = synthetic_data()
    frame["label"] = frame["label"].map({0: "No DILI", 1: "DILI"})
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output"
    frame.to_csv(input_path, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "entity-leakage-audit",
            "--input", str(input_path),
            "--compound-id", "compound",
            "--smiles", "smiles",
            "--label", "label",
            "--positive-label", "DILI",
            "--output", str(output_path),
            "--n-splits", "3",
            "--n-permutations", "1",
        ],
    )
    _cli()
    report = json.loads((output_path / "entity_level_audit_report.json").read_text(encoding="utf-8"))
    assert report["label_mapping"] == {"No DILI": "0", "DILI": "1"}
    assert all(row["auroc_sd"] == 0.0 for row in report["permutation_summary"])
    assert (output_path / "entity_level_audit_metrics.csv").is_file()
    validate_report(report)
