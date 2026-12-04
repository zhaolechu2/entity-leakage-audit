from pathlib import Path
import json
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "journal_of_cheminformatics_submission" / "code_and_reproducibility"
OUT = ROOT / "phase12_protocol_validation"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(CODE))

from audit_checklist import AuditConfig, _validate_input, run_entity_level_permutation_audit, validate_report  # noqa: E402


def synthetic(seed: int, n_compounds: int = 60, rows_per_compound: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = np.resize([0, 1], n_compounds)
    rng.shuffle(labels)
    vocabulary = (["C" * n for n in range(1, 21)] + ["C" * n + "N" for n in range(1, 21)] + ["C" * n + "O" for n in range(1, 21)])
    records = []
    for i, label in enumerate(labels):
        smiles = vocabulary[i] if n_compounds <= 60 else vocabulary[i % len(vocabulary)]
        for condition in range(rows_per_compound):
            records.append((f"cmp_{i:05d}", smiles, int(label), condition))
    return pd.DataFrame(records, columns=["compound_id", "smiles", "label", "condition"])


def diagnostic_rows(report: dict, seed: int) -> list[dict]:
    rows = []
    for diag in report["leakage_diagnostics"]:
        rows.append({
            "seed": seed, "representation": diag["representation"], "evidence": diag["leakage_evidence"],
            "n_paired_permutations": diag["n_paired_permutations"],
            "random_row_auroc_mean": diag["random_row_auroc"]["mean"], "random_row_auroc_q025": diag["random_row_auroc"]["q025"], "random_row_auroc_q975": diag["random_row_auroc"]["q975"],
            "entity_grouped_auroc_mean": diag["entity_grouped_auroc"]["mean"], "entity_grouped_auroc_q025": diag["entity_grouped_auroc"]["q025"], "entity_grouped_auroc_q975": diag["entity_grouped_auroc"]["q975"],
            "paired_gap_mean": diag["random_minus_grouped_auroc_gap"]["mean"], "paired_gap_q025": diag["random_minus_grouped_auroc_gap"]["q025"], "paired_gap_q975": diag["random_minus_grouped_auroc_gap"]["q975"],
        })
    return rows


stability_path = OUT / "synthetic_multiseed_stability.csv"
seed_rows = []
example_report = None
if stability_path.exists():
    seed_rows = pd.read_csv(stability_path).to_dict(orient="records")
    _, example_report = run_entity_level_permutation_audit(synthetic(20261030), "compound_id", "smiles", "label", n_splits=5, n_permutations=200, seed=20261030)
else:
    for offset in range(10):
        seed = 20261030 + offset
        _, report = run_entity_level_permutation_audit(synthetic(seed), "compound_id", "smiles", "label", n_splits=5, n_permutations=200, seed=seed)
        example_report = report if example_report is None else example_report
        seed_rows.extend(diagnostic_rows(report, seed))
    pd.DataFrame(seed_rows).to_csv(stability_path, index=False)

bench_rows = []
for n_compounds, rows_per_compound, mode in ((1000, 10, "full_audit_5_permutations"), (10000, 10, "input_validation_only")):
    frame = synthetic(20261111, n_compounds, rows_per_compound)
    tracemalloc.start()
    start = time.perf_counter()
    if mode.startswith("full"):
        run_entity_level_permutation_audit(frame, "compound_id", "smiles", "label", n_splits=5, n_permutations=5, seed=20261111, allow_duplicate_structures=True)
    else:
        config = AuditConfig("compound_id", "smiles", "label", n_splits=5, n_permutations=0, allow_duplicate_structures=True)
        _validate_input(frame, config, positive_label=None)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    bench_rows.append({"mode": mode, "n_compounds": n_compounds, "n_rows": len(frame), "elapsed_seconds": elapsed, "python_peak_memory_mb": peak / 1024**2, "hardware_note": "single local process; wall time is environment-specific"})
pd.DataFrame(bench_rows).to_csv(OUT / "software_scale_benchmark.csv", index=False)

schema_path = CODE / "entity_level_audit_report.schema.json"
schema = json.loads(schema_path.read_text(encoding="utf-8"))
(OUT / schema_path.name).write_text(json.dumps(schema, indent=2), encoding="utf-8")
if example_report is None:
    raise RuntimeError("No synthetic example report was generated")
validate_report(example_report)
(OUT / "schema_validated_example_report.json").write_text(json.dumps(example_report, indent=2), encoding="utf-8")
excerpt = {
    "schema_version": example_report["schema_version"], "input": example_report["input"],
    "label_mapping": example_report["label_mapping"], "structure_diagnostics": example_report["structure_diagnostics"],
    "representations": [{"representation": d["representation"], "n_paired_permutations": d["n_paired_permutations"], "leakage_evidence": d["leakage_evidence"]} for d in example_report["leakage_diagnostics"]],
    "schema_validation": "passed packaged Draft 2020-12 schema validation",
}
(OUT / "schema_example_excerpt.json").write_text(json.dumps(excerpt, indent=2), encoding="utf-8")
print(OUT)
