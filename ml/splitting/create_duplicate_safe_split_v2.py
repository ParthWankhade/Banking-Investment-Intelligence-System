from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "01_original_dataset.csv"
EXPERIMENT_VERSION = "v2"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / f"duplicate_safe_{EXPERIMENT_VERSION}"
REPORT_DIR = PROJECT_ROOT / "reports" / "splitting" / f"duplicate_safe_{EXPERIMENT_VERSION}"
RANDOM_SEED = 42

NUMERIC_FEATURES = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
BINARY_FEATURES = ["previously_contacted"]
CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
MODEL_FEATURE_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model_feature_frame(raw: pd.DataFrame) -> pd.DataFrame:
    missing = set(MODEL_FEATURE_COLUMNS) - set(raw.columns) - {"previously_contacted"}
    if missing:
        raise RuntimeError(f"Missing model feature columns: {sorted(missing)}")

    frame = pd.DataFrame(index=raw.index)
    for column in NUMERIC_FEATURES:
        frame[column] = raw[column]
    frame["pdays"] = frame["pdays"].replace(999, 0)
    frame["previously_contacted"] = raw["pdays"].ne(999).astype(np.int64)
    for column in CATEGORICAL_FEATURES:
        frame[column] = raw[column]
    return frame.loc[:, MODEL_FEATURE_COLUMNS]


def detect_conflicting_target_groups(
    raw: pd.DataFrame,
    model_features: pd.DataFrame,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    group_ids = model_features.groupby(
        MODEL_FEATURE_COLUMNS, sort=False, dropna=False
    ).ngroup().to_numpy(dtype=np.int64)

    # Build group membership in one pass. Repeatedly searching the entire
    # dataset for every group makes this audit quadratic on mostly-unique data.
    group_positions: dict[int, list[int]] = {}
    group_targets: dict[int, set[object]] = {}
    for position, (group_id, target) in enumerate(zip(group_ids, raw["y"].tolist())):
        key = int(group_id)
        group_positions.setdefault(key, []).append(position)
        group_targets.setdefault(key, set()).add(target)

    conflicts: list[dict[str, object]] = []
    for group_id, targets in group_targets.items():
        if len(targets) > 1:
            positions = group_positions[group_id]
            conflicts.append(
                {
                    "group_id": group_id,
                    "original_positions": positions,
                    "targets": sorted(targets),
                }
            )
    return group_ids, conflicts


def audit_v1_group_leakage(group_ids: np.ndarray) -> dict[str, int]:
    """Measure v1 leakage using the corrected model-input groups."""
    v1_split_dir = PROJECT_ROOT / "data" / "splits" / "duplicate_safe_v1"
    v1_report_dir = PROJECT_ROOT / "reports" / "splitting" / "duplicate_safe_v1"
    train = pd.read_csv(v1_split_dir / "train_indices.csv")
    test = pd.read_csv(v1_split_dir / "test_indices.csv")
    folds = pd.read_csv(v1_report_dir / "cross_validation_folds.csv")

    train_groups = set(group_ids[train["original_index"].to_numpy(dtype=np.int64)])
    test_groups = set(group_ids[test["original_index"].to_numpy(dtype=np.int64)])
    fold_groups = pd.DataFrame(
        {
            "group_id": group_ids[folds["original_index"].to_numpy(dtype=np.int64)],
            "fold": folds["fold"].to_numpy(dtype=np.int64),
        }
    )
    return {
        "train_test_crossing_groups": len(train_groups & test_groups),
        "cv_crossing_groups": int(
            (fold_groups.groupby("group_id")["fold"].nunique() > 1).sum()
        ),
    }


def main() -> None:
    source_hash = sha256_file(SOURCE_PATH)
    raw = pd.read_csv(SOURCE_PATH)
    model_features = build_model_feature_frame(raw)
    group_ids, conflicts = detect_conflicting_target_groups(raw, model_features)
    v1_leakage = audit_v1_group_leakage(group_ids)

    duplicate_mask = model_features.duplicated(keep=False)
    duplicate_extra = int(model_features.duplicated(keep="first").sum())
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_groups = int(
        model_features.loc[duplicate_mask]
        .groupby(MODEL_FEATURE_COLUMNS, sort=False, dropna=False)
        .ngroups
    )

    duplicate_analysis = {
        "model_feature_duplicate_extra_occurrences": duplicate_extra,
        "model_feature_distinct_duplicate_groups": duplicate_groups,
        "model_feature_duplicate_rows": duplicate_rows,
        "identical_feature_conflicting_target_groups": len(conflicts),
        "conflicting_group_records": int(
            sum(len(item["original_positions"]) for item in conflicts)
        ),
        "conflicting_group_yes_records": int(
            sum(
                sum(raw.iloc[item["original_positions"]]["y"] == "yes")
                for item in conflicts
            )
        ),
        "conflicting_group_no_records": int(
            sum(
                sum(raw.iloc[item["original_positions"]]["y"] == "no")
                for item in conflicts
            )
        ),
    }
    expected_duplicate_analysis = {
        "model_feature_duplicate_extra_occurrences": 2021,
        "model_feature_distinct_duplicate_groups": 1710,
        "model_feature_duplicate_rows": 3731,
        "identical_feature_conflicting_target_groups": 237,
        "conflicting_group_records": 542,
        "conflicting_group_yes_records": 251,
        "conflicting_group_no_records": 291,
    }
    if duplicate_analysis != expected_duplicate_analysis:
        raise RuntimeError(
            "Duplicate statistics differ from the Phase 2D verified findings; "
            "refusing to create v2 artifacts. Observed: "
            + json.dumps(duplicate_analysis, sort_keys=True)
        )

    print(
        json.dumps(
            {
                "experiment_version": EXPERIMENT_VERSION,
                "source_sha256": source_hash,
                "duplicate_analysis": duplicate_analysis,
                "v1_leakage_using_model_features": v1_leakage,
                "mixed_target_groups_retained": True,
                "status": "Verified Phase 2D statistics; continuing with group-aware split",
            },
            indent=2,
        )
    )

    if SPLIT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing split: {SPLIT_DIR}")
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {REPORT_DIR}")

    y = raw["y"].map({"no": 0, "yes": 1}).to_numpy(dtype=np.int64)
    test_splitter = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    train_positions, test_positions = next(
        test_splitter.split(raw, y, groups=group_ids)
    )
    train_positions = np.asarray(train_positions, dtype=np.int64)
    test_positions = np.asarray(test_positions, dtype=np.int64)

    train_set = set(map(int, train_positions))
    test_set = set(map(int, test_positions))
    all_positions = set(range(len(raw)))
    if not train_set.isdisjoint(test_set):
        raise RuntimeError("Train/test partitions overlap")
    if train_set | test_set != all_positions:
        raise RuntimeError("Train/test partitions do not cover every original row")
    partition_by_position = np.full(len(raw), -1, dtype=np.int8)
    partition_by_position[train_positions] = 0
    partition_by_position[test_positions] = 1
    group_partition_counts = pd.DataFrame(
        {"group_id": group_ids, "partition": partition_by_position}
    ).groupby("group_id")["partition"].nunique()
    if (group_partition_counts > 1).any():
        raise RuntimeError("Duplicate group crosses train/test")

    train_global_positions = np.sort(train_positions)

    train_index_frame = pd.DataFrame(
        {
            "original_index": train_global_positions,
            "y": y[train_global_positions],
            "duplicate_group_id": group_ids[train_global_positions],
        }
    )
    test_index_frame = pd.DataFrame(
        {
            "original_index": test_positions,
            "y": y[test_positions],
            "duplicate_group_id": group_ids[test_positions],
        }
    ).sort_values("original_index")

    X_train = model_features.iloc[train_global_positions].reset_index(drop=True)
    y_train = y[train_global_positions]
    train_group_ids = group_ids[train_global_positions]
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    cv_splits = list(cv.split(X_train, y_train, groups=train_group_ids))

    fold_rows = []
    cv_manifest = {
        "method": "StratifiedGroupKFold",
        "n_splits": 5,
        "shuffle": True,
        "random_state": RANDOM_SEED,
        "coordinate_system": {
            "local_training_position": "position in X_train",
            "original_index": "zero-based position in raw CSV",
        },
        "folds": [],
    }
    fold_summary = []
    validation_original_sets: list[set[int]] = []

    for fold_number, (local_train, local_validation) in enumerate(cv_splits, start=1):
        local_train = np.asarray(local_train, dtype=np.int64)
        local_validation = np.asarray(local_validation, dtype=np.int64)
        if set(map(int, local_train)) & set(map(int, local_validation)):
            raise RuntimeError(f"Fold {fold_number} has training/validation overlap")
        if set(map(int, local_train)) | set(map(int, local_validation)) != set(
            range(len(X_train))
        ):
            raise RuntimeError(f"Fold {fold_number} does not partition X_train")
        if set(train_group_ids[local_train]) & set(train_group_ids[local_validation]):
            raise RuntimeError(f"Duplicate group crosses train/validation in fold {fold_number}")
        if any(position < 0 or position >= len(X_train) for positions in (local_train, local_validation) for position in positions):
            raise RuntimeError(f"Fold {fold_number} has out-of-range positions")

        global_validation = train_global_positions[local_validation]
        validation_original_sets.append(set(map(int, global_validation)))
        for local_position, original_position in zip(local_validation, global_validation):
            fold_rows.append(
                {
                    "fold": fold_number,
                    "local_training_position": int(local_position),
                    "original_index": int(original_position),
                    "y": int(y[original_position]),
                    "duplicate_group_id": int(group_ids[original_position]),
                }
            )

        validation_targets = y[global_validation]
        no_count = int((validation_targets == 0).sum())
        yes_count = int((validation_targets == 1).sum())
        total = len(validation_targets)
        fold_summary.append(
            {
                "fold": fold_number,
                "validation_records": total,
                "no": no_count,
                "yes": yes_count,
                "no_percent": no_count / total * 100,
                "yes_percent": yes_count / total * 100,
            }
        )
        cv_manifest["folds"].append(
            {
                "fold": fold_number,
                "training_local_positions": local_train.tolist(),
                "validation_local_positions": local_validation.tolist(),
                "training_original_indices": train_global_positions[local_train].tolist(),
                "validation_original_indices": global_validation.tolist(),
            }
        )

    if set().union(*validation_original_sets) != train_set:
        raise RuntimeError("A training row is missing or duplicated in CV validation")
    if sum(map(len, validation_original_sets)) != len(train_set):
        raise RuntimeError("A training row occurs more than once as CV validation")

    validation_fold_by_group = {}
    for fold_number, (_, local_validation) in enumerate(cv_splits, start=1):
        for group_id in np.unique(train_group_ids[local_validation]):
            validation_fold_by_group.setdefault(int(group_id), set()).add(fold_number)
    if any(len(folds) > 1 for folds in validation_fold_by_group.values()):
        raise RuntimeError("Duplicate group crosses CV folds")

    SPLIT_DIR.mkdir(parents=True)
    REPORT_DIR.mkdir(parents=True)
    train_index_frame.to_csv(SPLIT_DIR / "train_indices.csv", index=False)
    test_index_frame.to_csv(SPLIT_DIR / "test_indices.csv", index=False)

    pd.DataFrame(fold_rows).sort_values(
        ["fold", "local_training_position"]
    ).to_csv(REPORT_DIR / "cross_validation_folds.csv", index=False)
    pd.DataFrame(fold_summary).to_csv(
        REPORT_DIR / "cross_validation_fold_summary.csv", index=False
    )
    (REPORT_DIR / "grid_search_cv_splits.json").write_text(
        json.dumps(cv_manifest, indent=2), encoding="utf-8"
    )

    train_counts = pd.Series(y[train_global_positions]).value_counts()
    test_counts = pd.Series(y[test_positions]).value_counts()
    manifest = {
        "experiment_version": EXPERIMENT_VERSION,
        "source_path": "data/raw/01_original_dataset.csv",
        "source_sha256": source_hash,
        "source_rows": len(raw),
        "random_seed": RANDOM_SEED,
        "model_feature_columns": MODEL_FEATURE_COLUMNS,
        "target_column": "y",
        "train_test_method": "StratifiedGroupKFold",
        "train_test_parameters": {
            "n_splits": 3,
            "test_fold_number": 1,
            "test_fraction_target": "approximately one third",
            "selection_rationale": (
                "Reserve one of three group-stratified folds for held-out testing; "
                "group constraints make the realized ratio approximate."
            ),
            "shuffle": True,
            "random_state": RANDOM_SEED,
        },
        "cv_method": "StratifiedGroupKFold",
        "cv_parameters": {
            "n_splits": 5,
            "shuffle": True,
            "random_state": RANDOM_SEED,
        },
        "train_rows": len(train_positions),
        "test_rows": len(test_positions),
        "train_class_distribution": {
            "no": int(train_counts.get(0, 0)),
            "yes": int(train_counts.get(1, 0)),
        },
        "test_class_distribution": {
            "no": int(test_counts.get(0, 0)),
            "yes": int(test_counts.get(1, 0)),
        },
        "cv_fold_summary": fold_summary,
        "duplicate_analysis": {
            **duplicate_analysis,
            "mixed_target_groups_retained": True,
        },
        "validation": {
            "every_row_exactly_once": True,
            "no_duplicate_group_train_test": True,
            "no_duplicate_group_cross_cv": True,
            "cv_indices_valid": True,
            "cv_training_validation_disjoint": True,
        },
        "sklearn_version": sklearn.__version__,
    }
    (SPLIT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
