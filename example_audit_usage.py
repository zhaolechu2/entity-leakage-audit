"""Minimal, self-contained example for the reusable leakage audit."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from audit_checklist import run_entity_level_permutation_audit, validate_report


# A deliberately generic balanced example. Labels are assigned independently of
# the generated structures so that entity-grouped permutation performance should
# return to chance as the number of permutations increases.
smiles = (["C" * n for n in range(1, 21)]
          + ["C" * n + "N" for n in range(1, 21)]
          + ["C" * n + "O" for n in range(1, 21)])
rng = np.random.default_rng(20261030)
labels = np.array([0] * 30 + [1] * 30)
rng.shuffle(labels)
df = pd.DataFrame(
    [
        {"compound": f"C{i:02d}", "smiles": smi, "toxicity": int(labels[i]), "condition": dose}
        for i, smi in enumerate(smiles)
        for dose in range(4)
    ]
)

metrics, report = run_entity_level_permutation_audit(
    df,
    compound_id="compound",
    smiles="smiles",
    label="toxicity",
    n_splits=5,
    n_permutations=200,
)
validate_report(report)

out = Path(__file__).resolve().parent / "example_audit_output"
out.mkdir(exist_ok=True)
df.to_csv(out / "synthetic_repeated_measure_input.csv", index=False)
metrics.to_csv(out / "entity_level_audit_metrics.csv", index=False)
(out / "entity_level_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(out)
