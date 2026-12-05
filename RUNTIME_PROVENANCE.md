# Runtime provenance

Versions were copied from the interpreter that generated the final analyses, not inferred from publication dates.

- Python: `3.12.14` (64-bit, MSC v.1944)
- Environment command: `python -m pip freeze`
- Independent verification: `importlib.metadata.version()`
- RDKit: `2026.9.1`
- scikit-learn: `1.9.1`
- NumPy: `2.5.3`

The three version strings above were returned identically by `pip freeze` and package metadata and were independently installed from the public package index in a fresh Python 3.12.14 environment on 10 November 2026. They are public release identifiers, not custom package names or manually projected versions. Top-level dependencies are retained in `requirements-lock.txt` and `environment.yml`; the fully resolved clean environment is pinned in `requirements-full-lock.txt`. The v0.3.2 release candidate passed thirteen unit and edge-case tests on 5 December 2026, including positive-label mapping, canonical-structure collision, packaged-schema, split-overlap, and CLI-output checks. The report schema remains at v0.3.1 because the audit API and required report fields did not change. Machine-readable status is recorded in `runtime-provenance.json`.
