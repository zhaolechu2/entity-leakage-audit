# Compound-level permutation audit

Archived v0.3.0 release: https://doi.org/10.5281/zenodo.24740114

The current source tree is the v0.3.1 release candidate. It adds explicit
positive-class handling, canonical-structure collision checks, and runtime
JSON Schema validation. Its version-specific DOI should replace the v0.3.0
DOI above after the v0.3.1 GitHub release is archived.

`audit_checklist.py` implements the paper's hierarchy-preserving negative
control for repeated-condition chemical tables. DILImap, Open TG-GATEs, and
DrugMatrix are demonstrations and are not software dependencies. In the API,
the generic prediction entity is operationalized by `compound_id`.

Authors: Jingjing Lu, Zhaole Chu, Biying Liu, Shizhen Lu, Jiayi Zhang, Anqi
Cheng, Jiaren Liu, Wanqun Xing, and Bin Xu. The software is distributed under
the BSD 3-Clause License; see `LICENSE`.

## Install

```bash
python -m pip install .
```

This installs the `entity-leakage-audit` command and the `audit_checklist`
Python module.

To run the distributed regression tests and synthetic example, install the
test extra instead:

```bash
python -m pip install ".[test]"
```

## Python API

```python
from audit_checklist import run_entity_level_permutation_audit

metrics, report = run_entity_level_permutation_audit(
    df,
    compound_id="compound",
    smiles="smiles",
    label="toxicity",
    positive_label="toxic",  # omit only when labels are encoded as 0 and 1
)
```

## Command line

```bash
python audit_checklist.py \
  --input repeated_measure_data.csv \
  --compound-id compound \
  --smiles smiles \
  --label toxicity \
  --positive-label toxic \
  --output audit_report
```

After installation, the equivalent console command is:

```bash
entity-leakage-audit --input repeated_measure_data.csv --compound-id compound \
  --smiles smiles --label toxicity --positive-label toxic --output audit_report
```

The command writes `entity_level_audit_metrics.csv` and
`entity_level_audit_report.json`. Labels must be binary and constant within a
compound. For labels other than numeric 0/1, `positive_label` or
`--positive-label` is required; the resolved mapping is written to the report.
SMILES are canonicalized before validation. By default, one canonical
structure cannot occur under multiple compound IDs, because that would allow
the same chemistry to cross grouped folds. A documented sensitivity analysis
may override this check with `allow_duplicate_structures=True` or
`--allow-duplicate-structures`; all collisions are then reported. The compound
is the scoring unit under both random-row and compound-grouped evaluation.

The report conforms to `entity_level_audit_report.schema.json`, which is
installed with the package. The CLI validates every report before writing it;
Python users can call `validate_report(report)`. The schema
defines required top-level metadata, representation-specific permutation
summaries, paired split contrasts, evidence categories, class support, and
execution status.

## Leakage diagnostic output

The JSON report distinguishes successful execution from evidence about the
data. Checklist entries use `executed: true`; this means that the audit step
ran successfully, not that the dataset passed a leakage test.

For each representation, the report pairs the random-row and entity-grouped
AUROC from every entity-level label permutation and returns:

- the mean, standard deviation, and empirical 2.5th and 97.5th percentiles for
  random-row AUROC;
- the same summaries for entity-grouped AUROC;
- the paired random-row minus entity-grouped AUROC gap;
- `leakage_evidence` (`strong`, `suggestive`, `not_detected`, or
  `insufficient_permutations`); and
- a nullable `leakage_flag`.

`strong` requires the lower empirical 95% bound of random-row AUROC to exceed
0.5 and the lower bound of the paired AUROC gap to exceed zero. `suggestive`
requires both corresponding means to exceed those values. These categories are
transparent descriptive audit rules, not formal hypothesis tests. Failure to
detect identity leakage does not exclude leakage through another grouping
variable, preprocessing step, or feature representation. At least 100
permutations are required for an evidence category. This is an eligibility
threshold and does not make empirical 2.5th percentiles exact. The distributed
multi-seed stability experiment and the API/CLI default therefore use 200
permutations per seed.

## Quick reproducibility check (no external datasets required)

```bash
python run_analysis.py
```

The default command runs the unit tests and regenerates the synthetic example
without requiring DILImap, Open TG-GATEs, or DrugMatrix. The numbered analysis
scripts reproduce the article analyses after the public resource files have
been downloaded and arranged in the project layout documented in the scripts.
Use `python run_analysis.py --full-project-root PATH` to run that extended
workflow. The public toxicogenomic source files are not redistributed in this
peer-review archive.

## Public repository and archival release

The public repository is https://github.com/zhaolechu2/entity-leakage-audit.
Version 0.3.0 is permanently archived at the DOI above. For v0.3.1, publish a
GitHub release from the tested source tree and archive that release through the
existing Zenodo integration. Cite the new version-specific DOI in the final
manuscript so the reviewed code remains recoverable if the main branch changes.

The self-contained software checks and synthetic example require no external
data. Reproducing the three article applications additionally requires the
public DILImap, Open TG-GATEs, and DrugMatrix source files. Those source files
are not redistributed because their hosting and access terms are controlled
by the original providers; the numbered scripts document the expected input
objects and derived outputs.

## Test

```bash
pytest -q test_audit_checklist.py
```

`45_software_protocol_validation.py` adds ten-seed, 200-permutation synthetic stability tests
and illustrative scale benchmarks. In the recorded single-process run, a full
audit of 1,000 compounds and 10,000 rows with five permutations required about
41.9 seconds and 284 MB of Python-traced peak memory; input validation alone
processed 10,000 compounds and 100,000 rows in about 0.03 seconds and 12.5 MB.
Timings depend on hardware, software versions, estimator, and permutation
count and are not performance guarantees.
