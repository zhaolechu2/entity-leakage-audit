# Runtime provenance

Versions were copied from the interpreter that generated the final analyses, not inferred from publication dates.

- Python: `3.12.14` (64-bit, MSC v.1944)
- Environment command: `python -m pip freeze`
- Independent verification: `importlib.metadata.version()`
- RDKit: `2026.9.1`
- scikit-learn: `1.9.1`
- NumPy: `2.5.3`

The three version strings above were returned identically by `pip freeze` and package metadata and were independently installed from the public package index in a fresh Python 3.12.14 environment on 10 November 2026. They are public release identifiers, not custom package names or manually projected versions. Top-level dependencies are retained in `requirements-lock.txt` and `environment.yml`; the fully resolved clean environment is pinned in `requirements-full-lock.txt`. Following the schema-version-0.3.0 and split-overlap revision, the source package passed all ten unit and edge-case tests on 24 November 2026. A fresh wheel should be built from this source immediately before public archival. Machine-readable status is recorded in `runtime-provenance.json`.
