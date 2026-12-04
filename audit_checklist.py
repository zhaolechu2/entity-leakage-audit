"""Reusable entity-level leakage audit for repeated-measure chemical datasets.

The public API is :func:`run_entity_level_permutation_audit`.  It accepts a
rectangular table in which several rows may belong to one chemical entity and
compares random-row evaluation with entity-grouped evaluation.  Labels are
permuted once per entity and propagated to all repeated rows, providing a
negative control for identity memorisation.

This module is deliberately independent of DILImap and Open TG-GATEs.  Those
resources are example applications rather than runtime dependencies.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class AuditConfig:
    compound_id: str
    smiles: str
    label: str
    n_splits: int = 5
    n_permutations: int = 200
    fingerprint_bits: int = 2048
    fingerprint_radius: int = 2
    seed: int = 20261030
    positive_label: str = "1"
    allow_duplicate_structures: bool = False


def _resolve_positive_label(values: list[Any], positive_label: Any | None) -> Any:
    """Return an unambiguous positive label without silently reversing semantics."""
    if positive_label is None:
        if set(values) == {0, 1} or set(values) == {False, True}:
            return 1
        raise ValueError(
            "positive_label is required when labels are not encoded as 0 and 1; "
            f"observed values were {values}"
        )
    direct = [value for value in values if value == positive_label]
    if len(direct) == 1:
        return direct[0]
    text = [value for value in values if str(value) == str(positive_label)]
    if len(text) == 1:
        return text[0]
    raise ValueError(f"positive_label={positive_label!r} did not uniquely match observed labels {values}")


def _validate_input(
    df: pd.DataFrame, cfg: AuditConfig, positive_label: Any | None
) -> tuple[pd.DataFrame, dict[str, str], dict[str, Any]]:
    required = [cfg.compound_id, cfg.smiles, cfg.label]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    data = df.dropna(subset=required).copy()
    if data.empty:
        raise ValueError("No complete rows remain after removing missing identifiers, SMILES, or labels")
    labels = data.groupby(cfg.compound_id, observed=True)[cfg.label].nunique()
    if (labels != 1).any():
        bad = labels[labels != 1].index.astype(str).tolist()[:5]
        raise ValueError(f"Each compound must have one propagated label; inconsistent compounds include {bad}")
    canonical = []
    for value in data[cfg.smiles]:
        mol = Chem.MolFromSmiles(str(value))
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES: {value}")
        canonical.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    data["__canonical_smiles"] = canonical
    structures = data.groupby(cfg.compound_id, observed=True)["__canonical_smiles"].nunique()
    if (structures != 1).any():
        bad = structures[structures != 1].index.astype(str).tolist()[:5]
        raise ValueError(f"Each compound must have one canonical structure; inconsistent compounds include {bad}")

    entity_structures = data[[cfg.compound_id, "__canonical_smiles"]].drop_duplicates()
    collisions = entity_structures.groupby("__canonical_smiles")[cfg.compound_id].nunique()
    duplicate_smiles = collisions[collisions > 1].index.tolist()
    duplicate_entities = entity_structures[
        entity_structures["__canonical_smiles"].isin(duplicate_smiles)
    ][cfg.compound_id].astype(str).unique().tolist()
    if duplicate_smiles and not cfg.allow_duplicate_structures:
        raise ValueError(
            "Canonical structures must not occur under multiple compound IDs; "
            f"colliding compounds include {duplicate_entities[:5]}. "
            "Use allow_duplicate_structures=True only for a documented sensitivity analysis."
        )

    values = list(pd.unique(data[cfg.label]))
    if len(values) != 2:
        raise ValueError(f"Binary labels are required; observed values were {values}")
    positive = _resolve_positive_label(values, positive_label)
    negative = next(value for value in values if value != positive)
    mapping = {negative: 0, positive: 1}
    data["__audit_label"] = data[cfg.label].map(mapping).astype(int)
    label_mapping = {str(negative): "0", str(positive): "1"}
    structure_diagnostics = {
        "n_unique_canonical_structures": int(entity_structures["__canonical_smiles"].nunique()),
        "n_canonical_structure_collisions": int(len(duplicate_smiles)),
        "n_compounds_in_collisions": int(len(duplicate_entities)),
        "duplicate_structures_allowed": bool(cfg.allow_duplicate_structures),
        "example_colliding_compound_ids": duplicate_entities[:10],
    }
    return data.reset_index(drop=True), label_mapping, structure_diagnostics


def _morgan(smiles: Iterable[str], radius: int, n_bits: int) -> np.ndarray:
    rows = []
    for value in smiles:
        mol = Chem.MolFromSmiles(str(value))
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES: {value}")
        fp = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits).GetFingerprint(mol)
        arr = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        rows.append(arr)
    return np.asarray(rows, dtype=np.float32)


def permute_labels_once_per_entity(
    data: pd.DataFrame, compound_id: str, label_column: str, seed: int
) -> np.ndarray:
    """Shuffle one label per entity and propagate it to all repeated rows."""
    entity = data[[compound_id, label_column]].drop_duplicates(compound_id).copy()
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(entity[label_column].to_numpy())
    lookup = dict(zip(entity[compound_id], shuffled))
    return data[compound_id].map(lookup).to_numpy(dtype=int)


def _splitter(data: pd.DataFrame, y: np.ndarray, groups: np.ndarray, split: str, n_splits: int, seed: int):
    if split == "random_row":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(data, y)
    if split == "entity_grouped":
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(data, y, groups)
    raise ValueError(f"Unknown split: {split}")


def _predict_cv(
    data: pd.DataFrame,
    y: np.ndarray,
    cfg: AuditConfig,
    representation: str,
    split: str,
    seed: int,
) -> pd.DataFrame:
    groups = data[cfg.compound_id].astype(str).to_numpy()
    if split == "entity_grouped":
        entity_labels = pd.DataFrame({"group": groups, "label": y}).drop_duplicates("group")
        n_splits = min(cfg.n_splits, int(entity_labels["label"].value_counts().min()))
    else:
        n_splits = min(cfg.n_splits, int(pd.Series(y).value_counts().min()))
    if n_splits < 2:
        raise ValueError("At least two observations from each class are required")
    if representation == "structure":
        x = _morgan(data[cfg.smiles], cfg.fingerprint_radius, cfg.fingerprint_bits)
    elif representation == "identity":
        x = data[[cfg.compound_id]].astype(str)
    else:
        raise ValueError("representation must be 'structure' or 'identity'")

    records = []
    for fold, (train, test) in enumerate(_splitter(data, y, groups, split, n_splits, seed), 1):
        if representation == "identity":
            model = make_pipeline(
                ColumnTransformer(
                    [("entity", OneHotEncoder(handle_unknown="ignore"), [cfg.compound_id])],
                    remainder="drop",
                ),
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
            )
        else:
            model = make_pipeline(
                StandardScaler(with_mean=False),
                LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=seed),
            )
        model.fit(x.iloc[train] if hasattr(x, "iloc") else x[train], y[train])
        prob = model.predict_proba(x.iloc[test] if hasattr(x, "iloc") else x[test])[:, 1]
        for idx, p in zip(test, prob):
            records.append((groups[idx], int(y[idx]), float(p), fold))

    pred = pd.DataFrame(records, columns=["compound_id", "label", "probability", "fold"])
    # The compound is always the scoring unit, including random-row evaluation.
    return pred.groupby("compound_id", as_index=False).agg(
        label=("label", "first"), probability=("probability", "mean"), n_test_rows=("probability", "size")
    )


def _metrics(pred: pd.DataFrame) -> dict[str, float | int]:
    y = pred["label"].to_numpy()
    p = pred["probability"].to_numpy()
    return {
        "n_compounds": int(len(pred)),
        "n_positive": int(y.sum()),
        "n_negative": int((1 - y).sum()),
        "auroc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def _interval(values: pd.Series) -> dict[str, float]:
    """Return descriptive moments and an empirical central 95% interval."""
    clean = values.dropna().astype(float)
    return {
        "mean": float(clean.mean()),
        "sd": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
        "q025": float(clean.quantile(0.025)),
        "q975": float(clean.quantile(0.975)),
    }


def _split_overlap_diagnostics(
    data: pd.DataFrame, y: np.ndarray, cfg: AuditConfig, seed: int
) -> list[dict]:
    """Quantify compound overlap between training and test folds.

    These diagnostics expose the mechanism that the permutation audit is
    designed to detect: random-row folds may place repeated rows from the same
    compound on both sides of the split, whereas grouped folds must not.
    """
    groups = data[cfg.compound_id].astype(str).to_numpy()
    records: list[dict] = []
    for split in ("random_row", "entity_grouped"):
        if split == "entity_grouped":
            entity_labels = pd.DataFrame({"group": groups, "label": y}).drop_duplicates("group")
            n_splits = min(cfg.n_splits, int(entity_labels["label"].value_counts().min()))
        else:
            n_splits = min(cfg.n_splits, int(pd.Series(y).value_counts().min()))
        for fold, (train, test) in enumerate(_splitter(data, y, groups, split, n_splits, seed), 1):
            train_entities = set(groups[train])
            test_entities = set(groups[test])
            overlapping = test_entities & train_entities
            seen_rows = int(sum(entity in train_entities for entity in groups[test]))
            records.append(
                {
                    "split": split,
                    "fold": fold,
                    "n_train_compounds": len(train_entities),
                    "n_test_compounds": len(test_entities),
                    "n_overlapping_test_compounds": len(overlapping),
                    "test_compound_overlap_fraction": len(overlapping) / len(test_entities),
                    "n_test_rows": int(len(test)),
                    "n_test_rows_from_seen_compounds": seen_rows,
                    "test_rows_from_seen_compounds_fraction": seen_rows / len(test),
                }
            )
    return records


def _leakage_diagnostics(metrics: pd.DataFrame, minimum_permutations: int = 100) -> list[dict]:
    """Summarize paired split contrasts under entity-level label permutation.

    The evidence level is a transparent diagnostic rule, not a formal
    hypothesis test.  A strong signal requires both the lower empirical 95%
    bound of random-row AUROC to exceed chance and the lower bound of the
    paired random-row minus entity-grouped AUROC gap to exceed zero.
    """
    perm = metrics[metrics["label_status"] == "entity_permuted"]
    diagnostics = []
    for representation, subset in perm.groupby("representation", sort=True):
        paired = subset.pivot(index="permutation", columns="split", values="auroc").dropna()
        if not {"random_row", "entity_grouped"}.issubset(paired.columns):
            continue
        gap = paired["random_row"] - paired["entity_grouped"]
        random_stats = _interval(paired["random_row"])
        grouped_stats = _interval(paired["entity_grouped"])
        gap_stats = _interval(gap)
        n = int(len(paired))
        if n < minimum_permutations:
            evidence = "insufficient_permutations"
            leakage_flag = None
        elif random_stats["q025"] > 0.5 and gap_stats["q025"] > 0.0:
            evidence = "strong"
            leakage_flag = True
        elif random_stats["mean"] > 0.5 and gap_stats["mean"] > 0.0:
            evidence = "suggestive"
            leakage_flag = True
        else:
            evidence = "not_detected"
            leakage_flag = False
        diagnostics.append(
            {
                "representation": representation,
                "n_paired_permutations": n,
                "random_row_auroc": random_stats,
                "entity_grouped_auroc": grouped_stats,
                "random_minus_grouped_auroc_gap": gap_stats,
                "leakage_evidence": evidence,
                "leakage_flag": leakage_flag,
            }
        )
    return diagnostics


def run_entity_level_permutation_audit(
    df: pd.DataFrame,
    compound_id: str,
    smiles: str,
    label: str,
    *,
    n_splits: int = 5,
    n_permutations: int = 200,
    fingerprint_bits: int = 2048,
    fingerprint_radius: int = 2,
    seed: int = 20261030,
    positive_label: Any | None = None,
    allow_duplicate_structures: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Run observed-label and entity-level permutation leakage diagnostics.

    Returns
    -------
    metrics:
        One row per representation, label status, split, and permutation.
    report:
        Machine-readable five-item checklist and input diagnostics.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if n_permutations < 0:
        raise ValueError("n_permutations cannot be negative")
    if fingerprint_bits < 8 or fingerprint_radius < 0:
        raise ValueError("fingerprint_bits must be at least 8 and fingerprint_radius cannot be negative")
    cfg = AuditConfig(
        compound_id, smiles, label, n_splits, n_permutations,
        fingerprint_bits, fingerprint_radius, seed,
        str(positive_label if positive_label is not None else 1),
        allow_duplicate_structures,
    )
    data, label_mapping, structure_diagnostics = _validate_input(df, cfg, positive_label)
    groups = data[cfg.compound_id].astype(str)
    y_observed = data["__audit_label"].to_numpy()
    rows = []

    def evaluate(y: np.ndarray, status: str, permutation: int, local_seed: int):
        for representation in ("identity", "structure"):
            for split in ("random_row", "entity_grouped"):
                pred = _predict_cv(data, y, cfg, representation, split, local_seed)
                row = {
                    "label_status": status,
                    "permutation": permutation,
                    "representation": representation,
                    "split": split,
                    **_metrics(pred),
                }
                rows.append(row)

    evaluate(y_observed, "observed", 0, seed)
    for i in range(1, n_permutations + 1):
        y_perm = permute_labels_once_per_entity(data, cfg.compound_id, "__audit_label", seed + i)
        evaluate(y_perm, "entity_permuted", i, seed + i)

    metrics = pd.DataFrame(rows)
    perm = metrics[metrics.label_status == "entity_permuted"]
    summary = perm.groupby(["representation", "split"], as_index=False).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std")
    )
    # A single permutation has a defined point estimate but no sample SD.
    # Report 0.0 rather than the non-standard JSON token NaN.
    summary["auroc_sd"] = summary["auroc_sd"].fillna(0.0)
    leakage_diagnostics = _leakage_diagnostics(metrics)
    split_overlap_diagnostics = _split_overlap_diagnostics(data, y_observed, cfg, seed)
    report = {
        "schema_version": "0.3.1",
        "configuration": asdict(cfg),
        "label_mapping": label_mapping,
        "input": {
            "n_rows": int(len(data)),
            "n_compounds": int(groups.nunique()),
            "rows_per_compound_median": float(groups.value_counts().median()),
        },
        "structure_diagnostics": structure_diagnostics,
        "five_item_checklist": [
            {"item": "prediction_unit", "status": "compound", "executed": True},
            {"item": "entity_level_negative_control", "status": "completed", "executed": True},
            {"item": "validation_ladder", "status": "random_row_and_entity_grouped", "executed": True},
            {"item": "minimum_reporting", "status": "class_support_and_compound_level_metrics", "executed": True},
            {"item": "probability_audit", "status": "brier_reported", "executed": True},
        ],
        "permutation_summary": summary.to_dict(orient="records"),
        "leakage_diagnostics": leakage_diagnostics,
        "split_overlap_diagnostics": split_overlap_diagnostics,
        "diagnostic_rule": {
            "minimum_permutations": 100,
            "strong": "random-row AUROC q025 > 0.5 and paired AUROC-gap q025 > 0",
            "suggestive": "random-row AUROC mean > 0.5 and paired AUROC-gap mean > 0",
            "not_detected": "the above descriptive criteria were not met",
            "caution": "Evidence levels are descriptive audit rules, not formal hypothesis tests or proof that all leakage sources are absent.",
        },
        "interpretation": (
            "High random-row performance after entity-level label permutation indicates identity memorisation. "
            "A positive paired random-row minus entity-grouped gap localises the inflation to the row split. "
            "Entity-grouped performance estimates transfer to unseen compounds only under the evaluated split and representation."
        ),
    }
    return metrics, report


def validate_report(report: dict) -> None:
    """Validate an audit report against the schema distributed with the package."""
    # Reject NaN and infinity before schema validation because they are accepted
    # by Python's encoder but are not valid JSON values.
    json.dumps(report, allow_nan=False)
    schema_path = files("entity_leakage_audit_data").joinpath("entity_level_audit_report.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(report)


def _cli() -> None:
    p = argparse.ArgumentParser(description="Audit compound-identity leakage in repeated-measure chemical data")
    p.add_argument("--input", required=True, help="CSV input file")
    p.add_argument("--compound-id", required=True)
    p.add_argument("--smiles", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-permutations", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261030)
    p.add_argument(
        "--positive-label",
        help="Value representing the positive class; required unless labels are encoded as 0 and 1",
    )
    p.add_argument(
        "--allow-duplicate-structures", action="store_true",
        help="Allow one canonical structure under multiple compound IDs and record the collisions",
    )
    args = p.parse_args()
    metrics, report = run_entity_level_permutation_audit(
        pd.read_csv(args.input), args.compound_id, args.smiles, args.label,
        n_splits=args.n_splits, n_permutations=args.n_permutations, seed=args.seed,
        positive_label=args.positive_label,
        allow_duplicate_structures=args.allow_duplicate_structures,
    )
    validate_report(report)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "entity_level_audit_metrics.csv", index=False)
    (out / "entity_level_audit_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(out.resolve())


if __name__ == "__main__":
    _cli()
