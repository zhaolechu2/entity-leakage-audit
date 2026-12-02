# Random-seed registry

The workflow uses master seed `20261030` unless a script explicitly records a deterministic offset.

- Repeated compound/scaffold/Butina outer splits: `20261030 + repeat`.
- Inner tuning splits: deterministic offsets from the master seed, outer repeat, and fold.
- Compound-label permutations: master seed plus permutation index, recorded in the corresponding output rows.
- Fixed-prediction bootstrap: `20261030` with representation-specific deterministic offsets.
- Training-resampling/refitting bootstrap: `20261030 + bootstrap index`.
- Conformal calibration splits: deterministic repeat-specific offsets from the master seed; all 50 repeat outputs are shipped.
- t-SNE visualization: `20261030`.
- CV-selected Youden threshold: outer seed `20261030`; inner seeds `20261130 + fold`.

The machine-readable software and seed summary is `phase9_reviewer_diagnostics/seed_and_software_log.json`. Split-level and permutation-level seeds remain in the generated CSV outputs or source scripts. No stochastic result in the submitted figures is generated without an explicit seed.
