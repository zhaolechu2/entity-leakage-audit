# Clean-environment verification

Original clean-environment verification: 10 November 2026  
Version 0.3.0 source regression verification: 24 November 2026
Version 0.3.1 release-candidate verification: 4 December 2026
Version 0.3.2 release-candidate verification: 5 December 2026

- Python: 3.12.14, Windows 64-bit
- Fresh isolated environment: passed
- Installation from `requirements-lock.txt`: passed
- Source-tree regression of `entity-leakage-audit==0.3.0`: passed
- Public releases installed: `rdkit==2026.9.1`, `scikit-learn==1.9.1`, `numpy==2.5.3`
- Version 0.3.1 unit, label-direction, canonical-collision, schema, split-overlap, and CLI tests: 13 passed
- Version 0.3.2 source tree and DILIrank 2.0 sensitivity workflow: passed
- Dataset-independent Python API example: passed
- CSV command-line smoke test: passed
- Installed `entity-leakage-audit` console entry (`--help`): passed
- Resolved dependency freeze: `requirements-full-lock.txt`

The original dependency installation was verified in an environment separate
from the development environment. Version 0.3.1 additionally requires an
explicit positive class for non-0/1 labels, detects canonical structures shared
across compound IDs, packages the JSON Schema, and validates reports at runtime.
The v0.3.2 source tree retains the v0.3.1 report schema, passed all thirteen
tests, and reproduced the temporal label and chemistry-domain sensitivities.
A clean wheel installation and API/CLI smoke test are repeated before its
GitHub and Zenodo release. The
generic audit does not require the three demonstration resources.
