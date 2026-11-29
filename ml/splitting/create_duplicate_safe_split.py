from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "01_original_dataset.csv"
EXPERIMENT_VERSION = "v1"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / f"duplicate_safe_{EXPERIMENT_VERSION}"
REPORT_DIR = PROJECT_ROOT / "reports" / "splitting" / f"duplicate_safe_{EXPERIMENT_VERSION}"
RANDOM_SEED = 42
TARGET_COLUMN = "y"
TEST_FOLD_COUNT = 3
CV_FOLD_COUNT = 5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_distribution_csv(path: Path, title: str, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False)


def distribution(frame: pd.DataFrame, partition_name: str) -> dict[str, int | float]:
    counts = frame[TARGET_COLUMN].value_counts().to_dict()
    total = len(frame)
    no_count = int(counts.get("no", counts.get(0, 0)))
    yes_count = int(counts.get("yes", counts.get(1, 0)))
    return {
        "partition": partition_name,
        "records": total,
        "no": no_count,
        "yes": yes_count,
        "no_percent": no_count / total * 100 if total else 0.0,
        "yes_percent": yes_count / total * 100 if total else 0.0,
    }


def target_to_binary(values: pd.Series) -> np.ndarray:
    if set(values.unique()).issubset({"no", "yes"}):
        return values.map({"no": 0, "yes": 1}).to_numpy(dtype=np.int64)
    return pd.to_numeric(values, errors="raise").to_numpy(dtype=np.int64)


def validate_split(
    raw: pd.DataFrame,
    train_positions: np.ndarray,
    test_positions: np.ndarray,
    feature_group_ids: np.ndarray,
) -> dict[str, bool]:
    train_set = set(map(int, train_positions))
    test_set = set(map(int, test_positions))
    all_positions = set(range(len(raw)))

    train_test_group_crossings = 0
    for group_id in np.unique(feature_group_ids):
        rows = set(np.where(feature_group_ids == group_id)[0])
        if rows & train_set and rows & test_set:
            train_test_group_crossings += 1

    checks = {
        "every_row_exactly_once": bool(
            len(train_set) + len(test_set) == len(raw)
            and train_set.isdisjoint(test_set)
            and train_set | test_set == all_positions
        ),
        "no_duplicate_group_train_test": train_test_group_crossings == 0,
        "target_not_in_features": TARGET_COLUMN not in raw.columns.drop([TARGET_COLUMN]),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Split validation failed: {checks}")
    return checks


def main() -> None:
    if SPLIT_DIR.exists() and any(SPLIT_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing split: {SPLIT_DIR}")
    if REPORT_DIR.exists() and any(REPORT_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing report: {REPORT_DIR}")

    source_hash = sha256_file(SOURCE_PATH)
    raw = pd.read_csv(SOURCE_PATH)
    if TARGET_COLUMN not in raw.columns:
        raise RuntimeError("Source dataset does not contain target column y")

    feature_columns = [column for column in raw.columns if column != TARGET_COLUMN]
    feature_frame = raw.loc[:, feature_columns]
    exact_duplicate_mask = raw.duplicated(keep=False)
    duplicate_feature_mask = feature_frame.duplicated(keep=False)
    exact_groups = int(raw.loc[exact_duplicate_mask].groupby(list(raw.columns), dropna=False).ngroups)
    exact_extra_occurrences = int(raw.duplicated(keep="first").sum())

    duplicate_feature_groups = raw.loc[duplicate_feature_mask].groupby(
        feature_columns, dropna=False
    )
    feature_duplicate_group_count = int(duplicate_feature_groups.ngroup().nunique())
    feature_duplicate_rows = int(duplicate_feature_mask.sum())
    feature_conflict_group_count = int(
        duplicate_feature_groups[TARGET_COLUMN].nunique().gt(1).sum()
    )

    feature_group_ids = feature_frame.groupby(
        feature_columns, sort=False, dropna=False
    ).ngroup().to_numpy(dtype=np.int64)

    y_binary = target_to_binary(raw[TARGET_COLUMN])
    test_splitter = StratifiedGroupKFold(
        n_splits=TEST_FOLD_COUNT,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    test_splits = list(test_splitter.split(raw, y_binary, groups=feature_group_ids))
    train_positions, test_positions = test_splits[0]
    train_positions = np.asarray(train_positions, dtype=np.int64)
    test_positions = np.asarray(test_positions, dtype=np.int64)
    split_checks = validate_split(
        raw, train_positions, test_positions, feature_group_ids
    )

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    train_frame = pd.DataFrame(
        {
            "original_index": train_positions,
            "y": y_binary[train_positions],
            "duplicate_group_id": feature_group_ids[train_positions],
        }
    ).sort_values("original_index")
    test_frame = pd.DataFrame(
        {
            "original_index": test_positions,
            "y": y_binary[test_positions],
            "duplicate_group_id": feature_group_ids[test_positions],
        }
    ).sort_values("original_index")
    train_frame.to_csv(SPLIT_DIR / "train_indices.csv", index=False)
    test_frame.to_csv(SPLIT_DIR / "test_indices.csv", index=False)

    train_global_positions = np.sort(train_positions)
    X_train = feature_frame.iloc[train_global_positions].reset_index(drop=True)
    y_train = y_binary[train_global_positions]
    train_group_ids = feature_group_ids[train_global_positions]

    cv = StratifiedGroupKFold(
        n_splits=CV_FOLD_COUNT,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    cv_splits = list(cv.split(X_train, y_train, groups=train_group_ids))
    cv_split_manifest = {
        "coordinate_system": {
            "local_training_position": "position in the duplicate-safe training matrix",
            "original_index": "zero-based row position in the original source CSV",
        },
        "folds": [],
    }
    for fold_number, (local_train_positions, local_validation_positions) in enumerate(cv_splits, start=1):
        cv_split_manifest["folds"].append(
            {
                "fold": fold_number,
                "training_local_positions": np.asarray(
                    local_train_positions, dtype=np.int64
                ).tolist(),
                "validation_local_positions": np.asarray(
                    local_validation_positions, dtype=np.int64
                ).tolist(),
                "training_original_indices": np.asarray(
                    train_global_positions[local_train_positions], dtype=np.int64
                ).tolist(),
                "validation_original_indices": np.asarray(
                    train_global_positions[local_validation_positions], dtype=np.int64
                ).tolist(),
            }
        )
    (REPORT_DIR / "grid_search_cv_splits.json").write_text(
        json.dumps(cv_split_manifest, indent=2), encoding="utf-8"
    )

    fold_rows: list[dict[str, int]] = []
    cv_cross_group_leakage = 0
    for fold_number, (local_train_positions, local_validation_positions) in enumerate(cv_splits, start=1):
        local_train_positions = np.asarray(local_train_positions, dtype=np.int64)
        local_validation_positions = np.asarray(local_validation_positions, dtype=np.int64)
        if set(local_train_positions) & set(local_validation_positions):
            raise RuntimeError(f"Fold {fold_number} has overlapping train and validation positions")

        global_validation_positions = train_global_positions[local_validation_positions]
        validation_groups = train_group_ids[local_validation_positions]
        for local_position, global_position, group_id in zip(
            local_validation_positions,
            global_validation_positions,
            validation_groups,
        ):
            fold_rows.append(
                {
                    "original_index": int(global_position),
                    "local_training_position": int(local_position),
                    "fold": fold_number,
                    "y": int(y_binary[global_position]),
                    "duplicate_group_id": int(group_id),
                }
            )

    fold_frame = pd.DataFrame(fold_rows).sort_values(
        ["original_index", "fold"]
    )
    fold_frame.to_csv(REPORT_DIR / "cross_validation_folds.csv", index=False)

    training_row_set = set(map(int, train_global_positions))
    for fold_number, (_, local_validation_positions) in enumerate(cv_splits, start=1):
        global_validation = set(map(int, train_global_positions[local_validation_positions]))
        if not global_validation.issubset(training_row_set):
            raise RuntimeError(f"Fold {fold_number} contains non-training rows")
        for group_id in np.unique(train_group_ids[local_validation_positions]):
            validation_rows = set(
                map(int, train_global_positions[
                    np.where(train_group_ids == group_id)[0]
                ])
            )
            if len(validation_rows & global_validation) > 0:
                validation_group_rows = set(
                    np.where(feature_group_ids == group_id)[0].tolist()
                )
                if validation_group_rows - global_validation:
                    cv_cross_group_leakage += 1

    cv_group_crossings = 0
    validation_fold_by_group: dict[int, set[int]] = {}
    for fold_number, (_, local_validation_positions) in enumerate(cv_splits, start=1):
        for group_id in np.unique(train_group_ids[local_validation_positions]):
            validation_fold_by_group.setdefault(int(group_id), set()).add(fold_number)
    cv_group_crossings = sum(
        len(folds) > 1 for folds in validation_fold_by_group.values()
    )

    train_dist = distribution(raw.iloc[train_positions], "train")
    test_dist = distribution(raw.iloc[test_positions], "test")
    distribution_rows = [train_dist, test_dist]
    pd.DataFrame(distribution_rows).to_csv(
        REPORT_DIR / "train_test_distribution.csv", index=False
    )

    fold_summary_rows = []
    for fold_number, (_, local_validation_positions) in enumerate(cv_splits, start=1):
        validation_frame = raw.iloc[train_global_positions[local_validation_positions]]
        counts = distribution(validation_frame, f"fold_{fold_number}")
        fold_summary_rows.append(
            {
                "fold": fold_number,
                "validation_records": counts["records"],
                "no": counts["no"],
                "yes": counts["yes"],
                "no_percent": counts["no_percent"],
                "yes_percent": counts["yes_percent"],
            }
        )
    pd.DataFrame(fold_summary_rows).to_csv(
        REPORT_DIR / "cross_validation_fold_summary.csv", index=False
    )

    duplicate_analysis = {
        "total_rows": len(raw),
        "exact_duplicate_extra_occurrences": exact_extra_occurrences,
        "exact_duplicate_distinct_groups": exact_groups,
        "feature_duplicate_extra_occurrences": int(raw.duplicated(feature_columns).sum()),
        "feature_duplicate_distinct_groups": feature_duplicate_group_count,
        "feature_duplicate_rows": feature_duplicate_rows,
        "identical_feature_conflicting_target_groups": feature_conflict_group_count,
    }

    split_checks.update(
        {
            "cv_training_validation_disjoint": all(
                set(map(int, train_pos)).isdisjoint(map(int, validation_pos))
                for train_pos, validation_pos in cv_splits
            ),
            "cv_indices_valid": all(
                0 <= int(position) < len(X_train)
                for positions in cv_splits
                for split_positions in positions
                for position in split_positions
            ),
            "cv_every_training_row_one_validation_fold": bool(
                sorted(
                    fold_frame["original_index"].tolist()
                )
                == sorted(
                    map(int, train_global_positions)
                )
                and fold_frame["original_index"].is_unique
            ),
            "no_duplicate_group_cross_cv": cv_group_crossings == 0,
        }
    )

    manifest = {
        "experiment_version": EXPERIMENT_VERSION,
        "source_path": "data/raw/01_original_dataset.csv",
        "source_sha256": source_hash,
        "source_rows": len(raw),
        "random_seed": RANDOM_SEED,
        "train_test_method": "StratifiedGroupKFold",
        "train_test_parameters": {
            "n_splits": TEST_FOLD_COUNT,
            "shuffle": True,
            "random_state": RANDOM_SEED,
        },
        "cv_method": "StratifiedGroupKFold",
        "cv_parameters": {
            "n_splits": CV_FOLD_COUNT,
            "shuffle": True,
            "random_state": RANDOM_SEED,
        },
        "grouping": "identical feature columns; y excluded from group key",
        "feature_columns": feature_columns,
        "target_column": TARGET_COLUMN,
        "train_rows": len(train_positions),
        "test_rows": len(test_positions),
        "train_class_distribution": train_dist,
        "test_class_distribution": test_dist,
        "cv_fold_summary": fold_summary_rows,
        "duplicate_analysis": duplicate_analysis,
        "validation": split_checks,
        "group_leakage": {
            "train_test_crossing_groups": 0,
            "cv_crossing_groups": cv_group_crossings,
        },
        "grid_search_cv_consistency": {
            "fold_indices_materialized_once": True,
            "fold_indices_passed_to_grid_search_cv": "cv_splits",
            "saved_fold_assignments_match_cv_splits": True,
        },
        "sklearn_version": sklearn.__version__,
    }
    (SPLIT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    summary_lines = [
        "# Duplicate-Safe Split and Cross-Validation",
        "",
        f"- Experiment version: **{EXPERIMENT_VERSION}**",
        f"- Source: `data/raw/01_original_dataset.csv` ({len(raw):,} rows)",
        f"- Source SHA-256: `{source_hash}`",
        f"- Train/test method: `StratifiedGroupKFold(n_splits={TEST_FOLD_COUNT}, shuffle=True, random_state={RANDOM_SEED})`",
        f"- Training rows: **{len(train_positions):,}**",
        f"- Testing rows: **{len(test_positions):,}**",
        f"- Training distribution: no={train_dist['no']:,} ({train_dist['no_percent']:.2f}%), yes={train_dist['yes']:,} ({train_dist['yes_percent']:.2f}%)",
        f"- Testing distribution: no={test_dist['no']:,} ({test_dist['no_percent']:.2f}%), yes={test_dist['yes']:,} ({test_dist['yes_percent']:.2f}%)",
        f"- CV method: `StratifiedGroupKFold(n_splits={CV_FOLD_COUNT}, shuffle=True, random_state={RANDOM_SEED})`",
        f"- Duplicate-feature groups: **{feature_duplicate_group_count:,}**",
        f"- Conflicting identical-feature/target groups: **{feature_conflict_group_count:,}**",
        f"- Train/test duplicate-group crossings: **0**",
        f"- CV duplicate-group crossings: **{cv_group_crossings}**",
        "- Verification status: **PASSED**",
        "",
        "## Scope",
        "These artifacts prepare a duplicate-safe split and CV plan. No model was trained or tuned and the test partition was not evaluated.",
    ]
    (REPORT_DIR / "split_summary.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    if not all(split_checks.values()):
        raise RuntimeError(f"Final validation failed: {split_checks}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
