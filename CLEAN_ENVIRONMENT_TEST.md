# Clean-environment verification

Original clean-environment verification: 10 November 2026  
Version 0.3.0 source regression verification: 24 November 2026

- Python: 3.12.14, Windows 64-bit
- Fresh isolated environment: passed
- Installation from `requirements-lock.txt`: passed
- Source-tree regression of `entity-leakage-audit==0.3.0`: passed
- Public releases installed: `rdkit==2026.9.1`, `scikit-learn==1.9.1`, `numpy==2.5.3`
- Version 0.3.0 unit, input-validation, and split-overlap tests: 10 passed (rechecked 24 November 2026)
- Dataset-independent Python API example: passed
- CSV command-line smoke test: passed
- Installed `entity-leakage-audit` console entry (`--help`): passed
- Resolved dependency freeze: `requirements-full-lock.txt`

The original dependency installation was verified in an environment separate
from the development environment. After the version 0.3.0 schema and split-overlap
revision, the source-tree API and all ten unit and edge-case tests were rechecked
with the same locked dependencies. The previously verified CSV and installed-console
smoke tests are retained as provenance for the packaging route; a fresh 0.3.0 wheel
should be built and smoke-tested immediately before public archival. The generic
audit does not require the three demonstration resources.
