from pathlib import Path
import json
import time
import tracemalloc

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "phase12_protocol_validation"
OUT.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(ROOT / "journal_of_cheminformatics_submission" / "code_and_reproducibility"))
from audit_checklist import AuditConfig, _validate_input, run_entity_level_permutation_audit


def synthetic(seed: int, n_compounds: int = 60, rows_per_compound: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1], n_compounds // 2)
    rng.shuffle(labels)
    records = []
    unique_smiles = (["C" * n for n in range(1, 21)]
                     + ["C" * n + "N" for n in range(1, 21)]
                     + ["C" * n + "O" for n in range(1, 21)])
    for i, y in enumerate(labels):
        # The 60-compound stability experiment mirrors the distributed example and
        # gives each entity a distinct parseable structure. Large scale timing runs
        # recycle this vocabulary to avoid creating chemically implausible long chains.
        smiles = unique_smiles[i] if n_compounds <= 60 else unique_smiles[i % len(unique_smiles)]
        for condition in range(rows_per_compound):
            records.append((f"cmp_{i:05d}", smiles, int(y), condition))
    return pd.DataFrame(records, columns=["compound_id", "smiles", "label", "condition"])


stability_path = OUT / "synthetic_multiseed_stability.csv"
seed_rows = []
example_report = None
if stability_path.exists():
    # Preserve the already completed ten-seed table during document-only rebuilds,
    # while regenerating the example report under the current schema/API.
    seed_rows = pd.read_csv(stability_path).to_dict(orient="records")
    df = synthetic(20261030)
    _, example_report = run_entity_level_permutation_audit(
        df, "compound_id", "smiles", "label", n_splits=5, n_permutations=200, seed=20261030
    )
else:
    for offset in range(10):
        seed = 20261030 + offset
        df = synthetic(seed)
        _, report = run_entity_level_permutation_audit(
            df, "compound_id", "smiles", "label", n_splits=5, n_permutations=200, seed=seed
        )
        if offset == 0:
            example_report = report
        for diag in report["leakage_diagnostics"]:
            seed_rows.append({
                "seed": seed, "representation": diag["representation"], "evidence": diag["leakage_evidence"],
                "n_paired_permutations": diag["n_paired_permutations"],
                "random_row_auroc_mean": diag["random_row_auroc"]["mean"], "random_row_auroc_q025": diag["random_row_auroc"]["q025"], "random_row_auroc_q975": diag["random_row_auroc"]["q975"],
                "entity_grouped_auroc_mean": diag["entity_grouped_auroc"]["mean"], "entity_grouped_auroc_q025": diag["entity_grouped_auroc"]["q025"], "entity_grouped_auroc_q975": diag["entity_grouped_auroc"]["q975"],
                "paired_gap_mean": diag["random_minus_grouped_auroc_gap"]["mean"], "paired_gap_q025": diag["random_minus_grouped_auroc_gap"]["q025"], "paired_gap_q975": diag["random_minus_grouped_auroc_gap"]["q975"],
            })
    pd.DataFrame(seed_rows).to_csv(stability_path, index=False)


bench_rows = []
for n_compounds, rows_per_compound, mode in [
    (1000, 10, "full_audit_5_permutations"),
    (10000, 10, "input_validation_only"),
]:
    df = synthetic(20261111, n_compounds=n_compounds, rows_per_compound=rows_per_compound)
    tracemalloc.start()
    start = time.perf_counter()
    if mode.startswith("full"):
        run_entity_level_permutation_audit(
            df, "compound_id", "smiles", "label",
            n_splits=5, n_permutations=5, seed=20261111,
        )
    else:
        cfg = AuditConfig("compound_id", "smiles", "label", n_splits=5, n_permutations=0)
        _validate_input(df, cfg)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    bench_rows.append({
        "mode": mode,
        "n_compounds": n_compounds,
        "n_rows": len(df),
        "elapsed_seconds": elapsed,
        "python_peak_memory_mb": peak / 1024**2,
        "hardware_note": "single local process; wall time is environment-specific",
    })
pd.DataFrame(bench_rows).to_csv(OUT / "software_scale_benchmark.csv", index=False)


schema = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "urn:compound-leakage-audit:report-schema:0.3.0",
    "title": "Entity-level leakage audit report",
    "type": "object",
    "required": [
        "schema_version", "configuration", "input", "five_item_checklist",
        "permutation_summary", "leakage_diagnostics", "split_overlap_diagnostics",
        "diagnostic_rule", "interpretation"
    ],
    "properties": {
        "schema_version": {"const": "0.3.0"},
        "configuration": {
            "type": "object",
            "required": ["compound_id", "smiles", "label", "n_splits", "n_permutations", "fingerprint_bits", "fingerprint_radius", "seed"],
            "properties": {
                "compound_id": {"type": "string", "minLength": 1},
                "smiles": {"type": "string", "minLength": 1},
                "label": {"type": "string", "minLength": 1},
                "n_splits": {"type": "integer", "minimum": 2},
                "n_permutations": {"type": "integer", "minimum": 0},
                "fingerprint_bits": {"type": "integer", "minimum": 8},
                "fingerprint_radius": {"type": "integer", "minimum": 0},
                "seed": {"type": "integer"}
            },
            "additionalProperties": False
        },
        "input": {
            "type": "object",
            "required": ["n_rows", "n_compounds", "rows_per_compound_median"],
            "properties": {
                "n_rows": {"type": "integer", "minimum": 1},
                "n_compounds": {"type": "integer", "minimum": 2},
                "rows_per_compound_median": {"type": "number", "minimum": 1}
            },
            "additionalProperties": False
        },
        "five_item_checklist": {
            "type": "array", "minItems": 5, "maxItems": 5,
            "items": {
                "type": "object", "required": ["item", "status", "executed"],
                "properties": {"item": {"type": "string"}, "status": {"type": "string"}, "executed": {"type": "boolean"}},
                "additionalProperties": False
            }
        },
        "permutation_summary": {
            "type": "array", "minItems": 4,
            "items": {
                "type": "object", "required": ["representation", "split", "auroc_mean", "auroc_sd"],
                "properties": {
                    "representation": {"enum": ["identity", "structure"]},
                    "split": {"enum": ["random_row", "entity_grouped"]},
                    "auroc_mean": {"type": "number", "minimum": 0, "maximum": 1},
                    "auroc_sd": {"type": "number", "minimum": 0}
                },
                "additionalProperties": False
            }
        },
        "leakage_diagnostics": {
            "type": "array", "minItems": 2,
            "items": {"$ref": "#/$defs/leakageDiagnostic"}
        },
        "split_overlap_diagnostics": {
            "type": "array", "minItems": 4,
            "items": {"$ref": "#/$defs/overlapDiagnostic"}
        },
        "diagnostic_rule": {
            "type": "object",
            "required": ["minimum_permutations", "strong", "suggestive", "not_detected", "caution"],
            "properties": {
                "minimum_permutations": {"type": "integer", "minimum": 100},
                "strong": {"type": "string"}, "suggestive": {"type": "string"},
                "not_detected": {"type": "string"}, "caution": {"type": "string"}
            },
            "additionalProperties": False
        },
        "interpretation": {"type": "string", "minLength": 1}
    },
    "$defs": {
        "interval01": {
            "type": "object", "required": ["mean", "sd", "q025", "q975"],
            "properties": {
                "mean": {"type": "number", "minimum": 0, "maximum": 1},
                "sd": {"type": "number", "minimum": 0},
                "q025": {"type": "number", "minimum": 0, "maximum": 1},
                "q975": {"type": "number", "minimum": 0, "maximum": 1}
            }, "additionalProperties": False
        },
        "intervalGap": {
            "type": "object", "required": ["mean", "sd", "q025", "q975"],
            "properties": {
                "mean": {"type": "number", "minimum": -1, "maximum": 1},
                "sd": {"type": "number", "minimum": 0},
                "q025": {"type": "number", "minimum": -1, "maximum": 1},
                "q975": {"type": "number", "minimum": -1, "maximum": 1}
            }, "additionalProperties": False
        },
        "leakageDiagnostic": {
            "type": "object",
            "required": ["representation", "n_paired_permutations", "random_row_auroc", "entity_grouped_auroc", "random_minus_grouped_auroc_gap", "leakage_evidence", "leakage_flag"],
            "properties": {
                "representation": {"enum": ["identity", "structure"]},
                "n_paired_permutations": {"type": "integer", "minimum": 0},
                "random_row_auroc": {"$ref": "#/$defs/interval01"},
                "entity_grouped_auroc": {"$ref": "#/$defs/interval01"},
                "random_minus_grouped_auroc_gap": {"$ref": "#/$defs/intervalGap"},
                "leakage_evidence": {"enum": ["strong", "suggestive", "not_detected", "insufficient_permutations"]},
                "leakage_flag": {"type": ["boolean", "null"]}
            }, "additionalProperties": False
        },
        "overlapDiagnostic": {
            "type": "object",
            "required": ["split", "fold", "n_train_compounds", "n_test_compounds", "n_overlapping_test_compounds", "test_compound_overlap_fraction", "n_test_rows", "n_test_rows_from_seen_compounds", "test_rows_from_seen_compounds_fraction"],
            "properties": {
                "split": {"enum": ["random_row", "entity_grouped"]}, "fold": {"type": "integer", "minimum": 1},
                "n_train_compounds": {"type": "integer", "minimum": 1}, "n_test_compounds": {"type": "integer", "minimum": 1},
                "n_overlapping_test_compounds": {"type": "integer", "minimum": 0},
                "test_compound_overlap_fraction": {"type": "number", "minimum": 0, "maximum": 1},
                "n_test_rows": {"type": "integer", "minimum": 1}, "n_test_rows_from_seen_compounds": {"type": "integer", "minimum": 0},
                "test_rows_from_seen_compounds_fraction": {"type": "number", "minimum": 0, "maximum": 1}
            }, "additionalProperties": False
        }
    },
    "additionalProperties": False
}
(OUT / "entity_level_audit_report.schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

if example_report is None:
    raise RuntimeError("No synthetic example report was generated")
try:
    from jsonschema import Draft202012Validator
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(example_report)
    validation_status = "passed Draft 2020-12 validation"
except ImportError:
    validation_status = "jsonschema package unavailable; structural schema check not run"

(OUT / "schema_validated_example_report.json").write_text(
    json.dumps(example_report, indent=2), encoding="utf-8"
)
excerpt = {
    "schema_version": example_report["schema_version"],
    "input": example_report["input"],
    "representations": [
        {
            "representation": d["representation"],
            "n_paired_permutations": d["n_paired_permutations"],
            "leakage_evidence": d["leakage_evidence"],
        }
        for d in example_report["leakage_diagnostics"]
    ],
    "split_overlap": [
        {
            "split": split,
            "mean_test_compound_overlap_fraction": float(np.mean([
                d["test_compound_overlap_fraction"]
                for d in example_report["split_overlap_diagnostics"] if d["split"] == split
            ])),
            "mean_test_rows_from_seen_compounds_fraction": float(np.mean([
                d["test_rows_from_seen_compounds_fraction"]
                for d in example_report["split_overlap_diagnostics"] if d["split"] == split
            ])),
        }
        for split in ("random_row", "entity_grouped")
    ],
    "schema_validation": validation_status,
}
(OUT / "schema_example_excerpt.json").write_text(
    json.dumps(excerpt, indent=2), encoding="utf-8"
)
print(OUT)
