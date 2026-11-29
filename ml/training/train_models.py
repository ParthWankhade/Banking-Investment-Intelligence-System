from __future__ import annotations

import csv
import hashlib
import argparse
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "01_original_dataset.csv"
TRAIN_INDEX_PATH = PROJECT_ROOT / "data" / "splits" / "train_indices.csv"
TEST_INDEX_PATH = PROJECT_ROOT / "data" / "splits" / "test_indices.csv"
SECTION_E_FOLDS_PATH = (
    PROJECT_ROOT / "reports" / "splitting" / "cross_validation_folds.csv"
)
V2_SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "duplicate_safe_v2"
V2_REPORT_DIR = PROJECT_ROOT / "reports" / "splitting" / "duplicate_safe_v2"
V2_TRAIN_INDEX_PATH = V2_SPLIT_DIR / "train_indices.csv"
V2_TEST_INDEX_PATH = V2_SPLIT_DIR / "test_indices.csv"
V2_CV_FOLD_PATH = V2_REPORT_DIR / "grid_search_cv_splits.json"
LEGACY_TRAIN_INDEX_PATH = TRAIN_INDEX_PATH
LEGACY_TEST_INDEX_PATH = TEST_INDEX_PATH
LEGACY_CV_FOLD_PATH = SECTION_E_FOLDS_PATH
MODEL_DIR = PROJECT_ROOT / "ml" / "saved_models" / "six_model_run"
REPORT_DIR = PROJECT_ROOT / "reports" / "model_training" / "six_model_run"
V2_MODEL_DIR = PROJECT_ROOT / "ml" / "saved_models" / "duplicate_safe_v2"
V2_MODEL_REPORT_DIR = PROJECT_ROOT / "reports" / "model_training" / "duplicate_safe_v2"
V2_EVALUATION_REPORT_DIR = PROJECT_ROOT / "reports" / "model_evaluation" / "duplicate_safe_v2"

EXPECTED_SOURCE_HASH = (
    "5797716d254c8259177486baf6b0695df48c2fa8e33bda4c40c2fbf5cf34e475"
)
RANDOM_STATE = 42
TARGET_MAP = {"no": 0, "yes": 1}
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
FEATURE_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
MODEL_KEYS = ("svm", "decision_tree", "knn", "naive_bayes", "mlp", "random_forest")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split_file(path: Path) -> tuple[list[int], dict[int, int]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Split file has no header: {path}")
        if "original_index" not in reader.fieldnames or "y" not in reader.fieldnames:
            raise ValueError(f"Unexpected split file schema: {reader.fieldnames}")
        indices: list[int] = []
        labels: dict[int, int] = {}
        for row in reader:
            index = int(row["original_index"])
            label = int(row["y"])
            if label not in (0, 1):
                raise ValueError(f"Invalid target value in {path}: {label}")
            indices.append(index)
            labels[index] = label
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate row indices in split file: {path}")
    return indices, labels


def read_test_indices_only(path: Path) -> list[int]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, None)
        if headers is None or "original_index" not in headers:
            raise ValueError(f"Test split has no original_index field: {headers}")
        index_position = headers.index("original_index")
        return [int(row[index_position]) for row in reader]


def validate_section_e_folds(
    path: Path,
    training_indices: set[int],
    test_indices: set[int],
    training_labels: dict[int, int],
) -> None:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        expected_fields = {"original_index", "fold", "y"}
        if reader.fieldnames is None or not expected_fields.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected Section E fold schema: {reader.fieldnames}")
        seen: set[int] = set()
        fold_values: set[int] = set()
        for row in reader:
            index = int(row["original_index"])
            fold = int(row["fold"])
            label = int(row["y"])
            if index in seen:
                raise ValueError(f"Duplicate index in Section E folds: {index}")
            if index not in training_indices or index in test_indices:
                raise ValueError(f"Non-training index in Section E folds: {index}")
            if label != training_labels[index]:
                raise ValueError(f"Target mismatch in Section E folds: {index}")
            seen.add(index)
            fold_values.add(fold)
    if seen != training_indices or fold_values != {1, 2, 3, 4, 5}:
        raise ValueError("Section E fold assignments do not cover the training set")


def make_preprocessor(
    scale_numeric: bool,
    dense_output: bool = False,
) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=not dense_output,
                ),
            ),
        ]
    )
    transformers = [
        ("numeric", Pipeline(steps=numeric_steps), NUMERIC_FEATURES),
        (
            "binary",
            SimpleImputer(strategy="most_frequent"),
            BINARY_FEATURES,
        ),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ]
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0 if dense_output else 1.0,
    )


def make_pipeline(
    estimator: Any,
    scale_numeric: bool,
    dense_output: bool = False,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(scale_numeric, dense_output)),
            ("classifier", estimator),
        ]
    )


def format_params(params: dict[str, Any]) -> str:
    return repr(
        {
            key.removeprefix("classifier__"): value
            for key, value in params.items()
        }
    )


def shared_cv_for_models(
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Return the same materialized CV object for each model configuration."""
    if len(cv_folds) != 5:
        raise ValueError("Six-model configurations require five materialized folds")
    return {model_key: cv_folds for model_key in MODEL_KEYS}


def build_v2_model_features(raw: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURE_COLUMNS) - set(raw.columns) - {"previously_contacted"}
    if missing:
        raise RuntimeError(f"Source CSV is missing model features: {sorted(missing)}")
    frame = raw.loc[:, NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    frame["pdays"] = frame["pdays"].replace(999, 0)
    frame["previously_contacted"] = raw["pdays"].ne(999).astype(np.int64)
    return frame.loc[:, FEATURE_COLUMNS]


def class_counts(labels: np.ndarray) -> dict[str, int]:
    values = np.asarray(labels, dtype=np.int64)
    return {"no": int((values == 0).sum()), "yes": int((values == 1).sum())}


def validate_v2_configuration() -> dict[str, Any]:
    required = (
        V2_SPLIT_DIR / "manifest.json",
        V2_TRAIN_INDEX_PATH,
        V2_TEST_INDEX_PATH,
        V2_CV_FOLD_PATH,
        V2_REPORT_DIR / "cross_validation_folds.csv",
        V2_REPORT_DIR / "cross_validation_fold_summary.csv",
        V2_REPORT_DIR / "manifest.json",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(
            "duplicate_safe_v2 is not ready; missing required artifacts: "
            + ", ".join(missing)
        )

    manifest = json.loads((V2_SPLIT_DIR / "manifest.json").read_text(encoding="utf-8"))
    report_manifest = json.loads(
        (V2_REPORT_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    if report_manifest != manifest:
        raise RuntimeError("v2 split and report manifests differ")
    if sha256_file(SOURCE_PATH) != manifest.get("source_sha256"):
        raise RuntimeError("v2 manifest source checksum does not match the raw CSV")
    raw = pd.read_csv(SOURCE_PATH)
    if len(raw) != manifest.get("source_rows"):
        raise RuntimeError("v2 manifest source row count does not match the raw CSV")

    features = build_v2_model_features(raw)
    forbidden = {"duration", "y", "duplicate_group_id", "group_id"}
    if forbidden.intersection(features.columns):
        raise RuntimeError("A target, duration, or group identifier is in model inputs")
    if manifest.get("model_feature_columns") != FEATURE_COLUMNS:
        raise RuntimeError("v2 manifest model feature columns do not match training")

    y = raw["y"].map(TARGET_MAP)
    if y.isna().any():
        raise RuntimeError("Source target contains labels outside no/yes")
    y = y.to_numpy(dtype=np.int64)
    group_ids = features.groupby(FEATURE_COLUMNS, sort=False, dropna=False).ngroup().to_numpy(
        dtype=np.int64
    )
    duplicate_mask = features.duplicated(keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_extra = int(features.duplicated(keep="first").sum())
    duplicate_groups = int(
        features.loc[duplicate_mask].groupby(FEATURE_COLUMNS, sort=False, dropna=False).ngroups
    )
    group_targets = pd.DataFrame({"group_id": group_ids, "y": y}).groupby("group_id")["y"]
    mixed_group_count = int((group_targets.nunique() > 1).sum())
    mixed_row_count = int(sum(len(values) for values in group_targets.agg(list) if len(set(values)) > 1))
    mixed_yes = int(
        sum(sum(value == 1 for value in values) for values in group_targets.agg(list) if len(set(values)) > 1)
    )
    mixed_no = mixed_row_count - mixed_yes
    observed_duplicates = {
        "model_feature_duplicate_extra_occurrences": duplicate_extra,
        "model_feature_distinct_duplicate_groups": duplicate_groups,
        "model_feature_duplicate_rows": duplicate_rows,
        "identical_feature_conflicting_target_groups": mixed_group_count,
        "conflicting_group_records": mixed_row_count,
        "conflicting_group_yes_records": mixed_yes,
        "conflicting_group_no_records": mixed_no,
    }
    if manifest.get("duplicate_analysis", {}).get("mixed_target_groups_retained") is not True:
        raise RuntimeError("v2 manifest does not attest to retaining mixed-target groups")
    for key, value in observed_duplicates.items():
        if manifest.get("duplicate_analysis", {}).get(key) != value:
            raise RuntimeError(f"v2 duplicate statistic mismatch for {key}: {value}")
    expected_stats = {
        "model_feature_duplicate_extra_occurrences": 2021,
        "model_feature_distinct_duplicate_groups": 1710,
        "model_feature_duplicate_rows": 3731,
        "identical_feature_conflicting_target_groups": 237,
        "conflicting_group_records": 542,
        "conflicting_group_yes_records": 251,
        "conflicting_group_no_records": 291,
    }
    if observed_duplicates != expected_stats:
        raise RuntimeError(f"Verified Phase 2D duplicate counts changed: {observed_duplicates}")

    train_frame = pd.read_csv(V2_TRAIN_INDEX_PATH)
    test_frame = pd.read_csv(V2_TEST_INDEX_PATH)
    for frame, name in ((train_frame, "train"), (test_frame, "test")):
        if not {"original_index", "y", "duplicate_group_id"}.issubset(frame.columns):
            raise RuntimeError(f"v2 {name} index file has an invalid schema")
        if frame["original_index"].duplicated().any():
            raise RuntimeError(f"v2 {name} index file repeats original positions")
    train_positions = train_frame["original_index"].to_numpy(dtype=np.int64)
    test_positions = test_frame["original_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(train_positions, np.sort(train_positions)):
        raise RuntimeError("v2 train positions must be sorted for local-index mapping")
    if set(train_positions) & set(test_positions):
        raise RuntimeError("v2 train/test partitions overlap")
    if set(train_positions) | set(test_positions) != set(range(len(raw))):
        raise RuntimeError("v2 train/test positions do not cover every source row once")
    for frame, positions, name in (
        (train_frame, train_positions, "train"),
        (test_frame, test_positions, "test"),
    ):
        expected_labels = y[positions]
        expected_groups = group_ids[positions]
        if not np.array_equal(frame["y"].to_numpy(dtype=np.int64), expected_labels):
            raise RuntimeError(f"v2 {name} labels do not match the raw source")
        if not np.array_equal(
            frame["duplicate_group_id"].to_numpy(dtype=np.int64), expected_groups
        ):
            raise RuntimeError(f"v2 {name} group IDs do not match model input features")
    if set(group_ids[train_positions]) & set(group_ids[test_positions]):
        raise RuntimeError("A duplicate model-input group crosses train/test")
    if manifest.get("train_rows") != len(train_positions) or manifest.get("test_rows") != len(test_positions):
        raise RuntimeError("v2 manifest partition row counts are inconsistent")
    if manifest.get("train_class_distribution") != class_counts(y[train_positions]):
        raise RuntimeError("v2 manifest training class counts are inconsistent")
    if manifest.get("test_class_distribution") != class_counts(y[test_positions]):
        raise RuntimeError("v2 manifest test class counts are inconsistent")

    X_train = features.iloc[train_positions].reset_index(drop=True)
    y_train = y[train_positions].copy()
    if not X_train.index.equals(pd.RangeIndex(len(X_train))):
        raise RuntimeError("v2 X_train local index was not reset")
    if not np.array_equal(y_train, y[train_positions]):
        raise RuntimeError("v2 y_train does not map to the original training positions")
    train_group_ids = group_ids[train_positions]

    cv_manifest = json.loads(V2_CV_FOLD_PATH.read_text(encoding="utf-8"))
    fold_entries = cv_manifest.get("folds", [])
    if (
        cv_manifest.get("method") != "StratifiedGroupKFold"
        or cv_manifest.get("n_splits") != 5
        or cv_manifest.get("shuffle") is not True
        or cv_manifest.get("random_state") != RANDOM_STATE
    ):
        raise RuntimeError("v2 materialized CV configuration is unexpected")
    if len(fold_entries) != 5:
        raise RuntimeError("v2 CV manifest does not contain exactly five folds")
    loaded_folds: list[tuple[np.ndarray, np.ndarray]] = []
    validation_seen: list[int] = []
    fold_summaries = []
    for expected_fold, entry in enumerate(fold_entries, start=1):
        if entry.get("fold") != expected_fold:
            raise RuntimeError("v2 CV fold identifiers are not 1 through 5")
        local_train = np.asarray(entry["training_local_positions"], dtype=np.int64)
        local_valid = np.asarray(entry["validation_local_positions"], dtype=np.int64)
        expected_local = set(range(len(train_positions)))
        if local_train.size == 0 or local_valid.size == 0:
            raise RuntimeError(f"v2 CV fold {expected_fold} is empty")
        if (local_train < 0).any() or (local_train >= len(train_positions)).any():
            raise RuntimeError(f"v2 CV fold {expected_fold} has invalid train positions")
        if (local_valid < 0).any() or (local_valid >= len(train_positions)).any():
            raise RuntimeError(f"v2 CV fold {expected_fold} has invalid validation positions")
        if set(local_train) & set(local_valid) or set(local_train) | set(local_valid) != expected_local:
            raise RuntimeError(f"v2 CV fold {expected_fold} does not partition local training rows")
        expected_global_train = train_positions[local_train]
        expected_global_valid = train_positions[local_valid]
        if not np.array_equal(
            np.asarray(entry["training_original_indices"], dtype=np.int64), expected_global_train
        ):
            raise RuntimeError(f"v2 CV fold {expected_fold} train local/global mapping is invalid")
        if not np.array_equal(
            np.asarray(entry["validation_original_indices"], dtype=np.int64), expected_global_valid
        ):
            raise RuntimeError(f"v2 CV fold {expected_fold} validation local/global mapping is invalid")
        if set(train_group_ids[local_train]) & set(train_group_ids[local_valid]):
            raise RuntimeError(f"v2 CV fold {expected_fold} splits a duplicate group")
        validation_seen.extend(local_valid.tolist())
        loaded_folds.append((local_train, local_valid))
        distribution = class_counts(y_train[local_valid])
        fold_summaries.append(
            {
                "fold": expected_fold,
                "validation_records": int(len(local_valid)),
                **distribution,
                "no_percent": distribution["no"] / len(local_valid) * 100,
                "yes_percent": distribution["yes"] / len(local_valid) * 100,
            }
        )
    if sorted(validation_seen) != list(range(len(train_positions))):
        raise RuntimeError("v2 CV validation rows do not occur exactly once")
    validation_fold_by_group: dict[int, set[int]] = {}
    for fold_number, (_, local_valid) in enumerate(loaded_folds, start=1):
        for group_id in np.unique(train_group_ids[local_valid]):
            validation_fold_by_group.setdefault(int(group_id), set()).add(fold_number)
    if any(len(folds) != 1 for folds in validation_fold_by_group.values()):
        raise RuntimeError("A duplicate group crosses v2 CV validation folds")
    if manifest.get("cv_fold_summary") != fold_summaries:
        raise RuntimeError("v2 manifest CV class distributions do not match materialized folds")

    fold_frame = pd.read_csv(V2_REPORT_DIR / "cross_validation_folds.csv")
    expected_rows = []
    for fold_number, (_, local_valid) in enumerate(loaded_folds, start=1):
        for local_position in local_valid:
            original_position = int(train_positions[local_position])
            expected_rows.append(
                (
                    fold_number,
                    int(local_position),
                    original_position,
                    int(y[original_position]),
                    int(group_ids[original_position]),
                )
            )
    expected_fold_frame = set(expected_rows)
    actual_fold_frame = set(
        zip(
            fold_frame["fold"].astype(int),
            fold_frame["local_training_position"].astype(int),
            fold_frame["original_index"].astype(int),
            fold_frame["y"].astype(int),
            fold_frame["duplicate_group_id"].astype(int),
        )
    )
    if actual_fold_frame != expected_fold_frame or len(fold_frame) != len(expected_rows):
        raise RuntimeError("v2 CV CSV does not match the authoritative JSON fold mapping")
    fold_summary_frame = pd.read_csv(V2_REPORT_DIR / "cross_validation_fold_summary.csv")
    expected_summary = pd.DataFrame(fold_summaries)
    if not fold_summary_frame.equals(expected_summary):
        # CSV float formatting can differ slightly while still representing the
        # same distributions, so compare integer counts exactly and percentages
        # with a tight numeric tolerance.
        integer_columns = ["fold", "validation_records", "no", "yes"]
        if not fold_summary_frame[integer_columns].equals(expected_summary[integer_columns]):
            raise RuntimeError("v2 saved CV fold counts differ from materialized folds")
        for column in ("no_percent", "yes_percent"):
            if not np.allclose(
                fold_summary_frame[column].to_numpy(dtype=float),
                expected_summary[column].to_numpy(dtype=float),
                rtol=0,
                atol=1e-10,
            ):
                raise RuntimeError("v2 saved CV fold percentages are inaccurate")

    # Regenerate only in memory to check the recorded fixed-seed result. The
    # trainer below still receives the materialized artifact folds above.
    split_again = next(
        StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE).split(
            features, y, groups=group_ids
        )
    )
    if set(split_again[0]) != set(train_positions) or set(split_again[1]) != set(test_positions):
        raise RuntimeError("v2 train/test split is not reproducible with seed 42")
    cv_again = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(
            X_train, y_train, groups=train_group_ids
        )
    )
    for (saved_train, saved_valid), (again_train, again_valid) in zip(loaded_folds, cv_again):
        if not np.array_equal(saved_train, again_train) or not np.array_equal(saved_valid, again_valid):
            raise RuntimeError("v2 CV folds are not reproducible with seed 42")

    model_cv = shared_cv_for_models(loaded_folds)
    if tuple(model_cv) != MODEL_KEYS or any(value is not loaded_folds for value in model_cv.values()):
        raise RuntimeError("Six model configurations do not share the same CV fold object")
    print("duplicate_safe_v2 validation: PASSED")
    print(f"Duplicate groups/rows/extra occurrences: {duplicate_groups:,}/{duplicate_rows:,}/{duplicate_extra:,}")
    print(f"Mixed-target groups/rows (yes/no): {mixed_group_count:,}/{mixed_row_count:,} ({mixed_yes:,}/{mixed_no:,})")
    print(f"Training/test rows: {len(train_positions):,}/{len(test_positions):,}")
    print(f"Training distribution: {class_counts(y_train)}; test: {class_counts(y[test_positions])}")
    print(f"CV validation folds: {fold_summaries}")
    print("No train/test or CV group crossings; local/global mappings and seed reproducibility verified.")
    print("All six model configurations share the same materialized CV folds.")
    print("Validation-only: no fitting, tuning, or test evaluation was invoked.")
    return {
        "manifest": manifest,
        "train_frame": train_frame,
        "test_frame": test_frame,
        "fold_frame": fold_frame,
        "train_positions": train_positions,
        "test_positions": test_positions,
        "training_labels": {int(i): int(y[i]) for i in train_positions},
        "X_train": X_train,
        "y_train": y_train,
        "cv_folds": loaded_folds,
        "model_cv": model_cv,
        "model_features": features,
    }


def train_and_evaluate_v2(
    model_specs: list[dict[str, Any]],
    v2_configuration: dict[str, Any],
) -> None:
    """Run six-model CV on materialized v2 folds, then test the CV winner once."""
    run_started_at = datetime.now(timezone.utc).isoformat()
    run_started_clock = time.perf_counter()
    for output_directory in (
        V2_MODEL_DIR,
        V2_MODEL_REPORT_DIR,
        V2_EVALUATION_REPORT_DIR,
    ):
        if output_directory.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing v2 experiment output: {output_directory}"
            )

    X_train = v2_configuration["X_train"]
    y_train = v2_configuration["y_train"]
    cv_folds = v2_configuration["cv_folds"]
    cv_by_model = shared_cv_for_models(cv_folds)
    if tuple(spec["key"] for spec in model_specs) != MODEL_KEYS:
        raise RuntimeError("Six-model specification does not match the expected model set")
    if any(cv_by_model[spec["key"]] is not cv_folds for spec in model_specs):
        raise RuntimeError("Models are not configured with the identical v2 CV folds")

    metric_scoring = {
        "f1": make_scorer(f1_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "accuracy": "accuracy",
    }
    cv_result_rows: list[dict[str, Any]] = []
    fold_metric_rows: list[dict[str, Any]] = []
    model_summary: list[dict[str, Any]] = []
    best_hyperparameters: dict[str, Any] = {}
    warnings_log: list[dict[str, Any]] = []
    best_pipelines: dict[str, Pipeline] = {}
    candidate_fit_durations: dict[str, float] = {}

    for spec in model_specs:
        pipeline = make_pipeline(
            clone(spec["estimator"]),
            spec["scale_numeric"],
            spec.get("dense_output", False),
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["param_grid"],
            scoring=metric_scoring,
            refit=False,
            cv=cv_by_model[spec["key"]],
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
            pre_dispatch=1,
        )
        print(
            f"Starting v2 CV for {spec['display_name']} "
            f"({len(cv_folds)} fixed folds)...",
            flush=True,
        )
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            search.fit(X_train, y_train)
        elapsed = time.perf_counter() - started
        candidate_fit_durations[spec["key"]] = elapsed
        for warning in caught:
            warning_row = {
                "model": spec["key"],
                "phase": "cross_validation",
                "category": warning.category.__name__,
                "message": str(warning.message),
                "filename": warning.filename,
                "lineno": warning.lineno,
            }
            warnings_log.append(warning_row)
            # Warnings are recorded and explicitly re-emitted; none are hidden.
            warnings.showwarning(
                warning.message,
                warning.category,
                warning.filename,
                warning.lineno,
            )

        results = search.cv_results_
        mean_f1 = np.asarray(results["mean_test_f1"], dtype=float)
        if not np.isfinite(mean_f1).any():
            raise RuntimeError(f"{spec['key']} produced no finite mean CV F1 scores")
        best_index = int(np.nanargmax(mean_f1))
        best_params = dict(results["params"][best_index])
        best_f1 = float(mean_f1[best_index])
        best_hyperparameters[spec["key"]] = {
            "display_name": spec["display_name"],
            "best_parameters": best_params,
            "best_mean_cv_f1": best_f1,
            "candidate_index": best_index,
        }

        fold_values: dict[str, list[float]] = {}
        for fold_number in range(len(cv_folds)):
            row = {
                "model": spec["key"],
                "display_name": spec["display_name"],
                "candidate_index": best_index,
                "fold": fold_number + 1,
                "parameters": json.dumps(best_params, sort_keys=True, default=str),
            }
            for metric_name in ("f1", "precision", "recall", "accuracy"):
                score = float(results[f"split{fold_number}_test_{metric_name}"][best_index])
                row[metric_name] = score
                fold_values.setdefault(metric_name, []).append(score)
            fold_metric_rows.append(row)

        summary_row: dict[str, Any] = {
            "model": spec["key"],
            "display_name": spec["display_name"],
            "candidate_index": best_index,
            "parameters": json.dumps(best_params, sort_keys=True, default=str),
            "training_duration_seconds": elapsed,
            "convergence_warning_count": sum(
                row["model"] == spec["key"]
                and row["category"] == "ConvergenceWarning"
                for row in warnings_log
            ),
        }
        for metric_name, values in fold_values.items():
            summary_row[f"mean_{metric_name}"] = float(np.mean(values))
            summary_row[f"std_{metric_name}"] = float(np.std(values, ddof=0))
        model_summary.append(summary_row)

        for candidate_index, params in enumerate(results["params"]):
            candidate_row: dict[str, Any] = {
                "model": spec["key"],
                "display_name": spec["display_name"],
                "candidate_index": candidate_index,
                "parameters": json.dumps(params, sort_keys=True, default=str),
                "is_best_candidate": candidate_index == best_index,
                "mean_fit_time": float(results["mean_fit_time"][candidate_index]),
                "std_fit_time": float(results["std_fit_time"][candidate_index]),
            }
            for metric_name in metric_scoring:
                candidate_row[f"mean_{metric_name}"] = float(
                    results[f"mean_test_{metric_name}"][candidate_index]
                )
                candidate_row[f"std_{metric_name}"] = float(
                    results[f"std_test_{metric_name}"][candidate_index]
                )
                candidate_row[f"rank_{metric_name}"] = int(
                    results[f"rank_test_{metric_name}"][candidate_index]
                )
            cv_result_rows.append(candidate_row)

        selected_pipeline = make_pipeline(
            clone(spec["estimator"]),
            spec["scale_numeric"],
            spec.get("dense_output", False),
        )
        selected_pipeline.set_params(**best_params)
        best_pipelines[spec["key"]] = selected_pipeline
        print(
            f"Completed {spec['display_name']} CV: mean F1={best_f1:.6f}; "
            f"best parameters={best_params}",
            flush=True,
        )

    complexity_tiebreak = {
        "svm": 0,
        "decision_tree": 1,
        "naive_bayes": 2,
        "knn": 3,
        "random_forest": 4,
        "mlp": 5,
    }
    model_summary.sort(
        key=lambda row: (
            -row["mean_f1"],
            -row["mean_recall"],
            -row["mean_precision"],
            row["std_f1"],
            row["convergence_warning_count"],
            complexity_tiebreak[row["model"]],
        )
    )
    selected = model_summary[0]
    selected_key = selected["model"]
    selected_spec = next(spec for spec in model_specs if spec["key"] == selected_key)
    final_pipeline = best_pipelines[selected_key]
    print(
        f"Selected {selected['display_name']} by highest mean CV F1 "
        f"({selected['mean_f1']:.6f}); refitting once on all v2 training rows.",
        flush=True,
    )
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        final_pipeline.fit(X_train, y_train)
    final_fit_seconds = time.perf_counter() - started
    for warning in caught:
        warning_row = {
            "model": selected_key,
            "phase": "full_training_refit",
            "category": warning.category.__name__,
            "message": str(warning.message),
            "filename": warning.filename,
            "lineno": warning.lineno,
        }
        warnings_log.append(warning_row)
        warnings.showwarning(
            warning.message,
            warning.category,
            warning.filename,
            warning.lineno,
        )

    # The test partition is first supplied to a fitted estimator after model
    # selection and the one full-training refit.
    test_positions = v2_configuration["test_positions"]
    X_test = v2_configuration["model_features"].iloc[test_positions].reset_index(drop=True)
    y_test = v2_configuration["test_frame"]["y"].to_numpy(dtype=np.int64)
    if len(X_test) != len(y_test) or X_test.columns.tolist() != FEATURE_COLUMNS:
        raise RuntimeError("Validated v2 test rows have an invalid feature/label mapping")
    y_pred = final_pipeline.predict(X_test)
    if hasattr(final_pipeline, "predict_proba"):
        y_score = final_pipeline.predict_proba(X_test)[:, 1]
        score_method = "predict_proba"
    elif hasattr(final_pipeline, "decision_function"):
        y_score = final_pipeline.decision_function(X_test)
        score_method = "decision_function"
    else:
        raise TypeError("Selected estimator supports neither probabilities nor decision scores")
    test_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
        "average_precision": float(average_precision_score(y_test, y_score)),
        "scoring_method": score_method,
        "test_rows": int(len(y_test)),
    }
    test_confusion = confusion_matrix(y_test, y_pred, labels=[0, 1])
    test_classification_report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["no", "yes"],
        output_dict=True,
        zero_division=0,
    )
    fpr, tpr, _ = roc_curve(y_test, y_score)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_score)
    roc_auc_value = test_metrics["roc_auc"]
    average_precision_value = test_metrics["average_precision"]

    source_hash_after = sha256_file(SOURCE_PATH)
    if source_hash_after != v2_configuration["manifest"]["source_sha256"]:
        raise RuntimeError("Raw dataset hash changed during the v2 run")

    # Save only after the complete CV selection and single test evaluation.
    V2_MODEL_DIR.mkdir(parents=True)
    V2_MODEL_REPORT_DIR.mkdir(parents=True)
    V2_EVALUATION_REPORT_DIR.mkdir(parents=True)
    model_path = V2_MODEL_DIR / "selected_model.joblib"
    joblib.dump(final_pipeline, model_path)

    loaded_model = joblib.load(model_path)
    sample = X_train.iloc[[0]].copy()
    if sample.columns.tolist() != FEATURE_COLUMNS:
        raise RuntimeError("Model smoke-test input feature order is invalid")
    smoke_prediction = int(loaded_model.predict(sample)[0])
    if smoke_prediction not in (0, 1):
        raise RuntimeError("Saved model returned an invalid class on valid input")

    pd.DataFrame(cv_result_rows).to_csv(
        V2_MODEL_REPORT_DIR / "cv_results.csv", index=False
    )
    pd.DataFrame(fold_metric_rows).to_csv(
        V2_MODEL_REPORT_DIR / "fold_level_metrics.csv", index=False
    )
    pd.DataFrame(model_summary).to_csv(
        V2_MODEL_REPORT_DIR / "model_comparison_summary.csv", index=False
    )
    (V2_MODEL_REPORT_DIR / "best_hyperparameters.json").write_text(
        json.dumps(best_hyperparameters, indent=2, default=str), encoding="utf-8"
    )
    (V2_EVALUATION_REPORT_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    (V2_EVALUATION_REPORT_DIR / "classification_report.json").write_text(
        json.dumps(test_classification_report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        test_confusion,
        index=["actual_no", "actual_yes"],
        columns=["predicted_no", "predicted_yes"],
    ).to_csv(V2_EVALUATION_REPORT_DIR / "confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"{selected['display_name']} (AUC={roc_auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="v2 Test ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(V2_EVALUATION_REPORT_DIR / "roc_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall_curve, precision_curve, label=f"Average precision={average_precision_value:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="v2 Test Precision-Recall curve")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(V2_EVALUATION_REPORT_DIR / "precision_recall_curve.png", dpi=160)
    plt.close(fig)

    timestamp = datetime.now(timezone.utc).isoformat()
    warning_counts: dict[str, dict[str, int]] = {}
    for warning_row in warnings_log:
        model_counts = warning_counts.setdefault(warning_row["model"], {})
        model_counts[warning_row["category"]] = model_counts.get(warning_row["category"], 0) + 1
    run_configuration = {
        "experiment": "duplicate_safe_v2",
        "execution_timestamp_utc": timestamp,
        "source_path": str(SOURCE_PATH),
        "source_sha256_before_and_after": source_hash_after,
        "split_manifest_path": str(V2_SPLIT_DIR / "manifest.json"),
        "split_manifest_sha256": sha256_file(V2_SPLIT_DIR / "manifest.json"),
        "train_indices_path": str(V2_TRAIN_INDEX_PATH),
        "test_indices_path": str(V2_TEST_INDEX_PATH),
        "cv_folds_path": str(V2_CV_FOLD_PATH),
        "cv_folds_sha256": sha256_file(V2_CV_FOLD_PATH),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "training_class_distribution": class_counts(y_train),
        "test_class_distribution": class_counts(y_test),
        "model_features": FEATURE_COLUMNS,
        "excluded_features": ["duration", "y", "duplicate_group_id"],
        "cv_fold_assignments_shared_by_models": list(MODEL_KEYS),
        "cv_metric_scoring": ["f1", "precision", "recall", "accuracy"],
        "cv_refit": False,
        "cv_parameters": v2_configuration["manifest"]["cv_parameters"],
        "model_configurations": [
            {
                "model": spec["key"],
                "estimator_parameters": spec["estimator"].get_params(deep=False),
                "parameter_grid": spec["param_grid"],
                "scale_numeric": spec["scale_numeric"],
                "dense_output": spec.get("dense_output", False),
            }
            for spec in model_specs
        ],
        "final_selected_model_refit_on_full_training_data": True,
        "test_evaluations": 1,
        "random_state": RANDOM_STATE,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "selected_model": selected_key,
        "selected_best_parameters": best_hyperparameters[selected_key]["best_parameters"],
        "selected_model_final_fit_seconds": final_fit_seconds,
        "test_metric_score_method": score_method,
        "warnings_by_model_and_category": warning_counts,
        "warnings": warnings_log,
        "run_started_at_utc": run_started_at,
        "run_finished_at_utc": timestamp,
        "total_run_duration_seconds": time.perf_counter() - run_started_clock,
        "validation_smoke_prediction_on_training_sample": smoke_prediction,
    }
    (V2_MODEL_REPORT_DIR / "training_configuration.json").write_text(
        json.dumps(run_configuration, indent=2, default=str), encoding="utf-8"
    )

    pd.DataFrame(
        [{"actual_index": y, "predicted_index": yhat} for y, yhat in zip(y_test, y_pred)]
    ).to_csv(V2_EVALUATION_REPORT_DIR / "test_predictions.csv", index=False)
    (V2_MODEL_REPORT_DIR / "warnings.json").write_text(
        json.dumps(warnings_log, indent=2), encoding="utf-8"
    )
    (V2_MODEL_REPORT_DIR / "training_report.md").write_text(
        "\n".join(
            [
                "# duplicate_safe_v2 Six-Model Training",
                "",
                f"Selected model: **{selected['display_name']}**.",
                f"Selection used highest mean CV F1 ({selected['mean_f1']:.6f}); tie breaks were recall, precision, lower F1 standard deviation, warning count, then a fixed complexity ordering.",
                "The v2 test set was not used for model selection. Accuracy is not sufficient by itself because the target is imbalanced; precision, recall, F1, and ranking metrics are also reported.",
                "",
                "## Cross-validation comparison",
                "",
                "| Model | Mean F1 | SD F1 | Mean precision | Mean recall | Mean accuracy | CV seconds | Warnings |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
                *[
                    f"| {row['display_name']} | {row['mean_f1']:.6f} | {row['std_f1']:.6f} | {row['mean_precision']:.6f} | {row['mean_recall']:.6f} | {row['mean_accuracy']:.6f} | {row['training_duration_seconds']:.2f} | {row['convergence_warning_count']} |"
                    for row in model_summary
                ],
                "",
                "## One-time v2 test evaluation",
                "",
                f"- Accuracy: {test_metrics['accuracy']:.6f}",
                f"- Precision: {test_metrics['precision']:.6f}",
                f"- Recall: {test_metrics['recall']:.6f}",
                f"- F1: {test_metrics['f1_score']:.6f}",
                f"- ROC-AUC: {test_metrics['roc_auc']:.6f}",
                f"- Average Precision: {test_metrics['average_precision']:.6f}",
                f"- Scoring method: `{score_method}`",
                f"- Confusion matrix: `[[{test_confusion[0, 0]}, {test_confusion[0, 1]}], [{test_confusion[1, 0]}, {test_confusion[1, 1]}]]` (actual rows: no, yes; predicted columns: no, yes)",
                "",
                f"MLP convergence warnings during CV/refit: {warning_counts.get('mlp', {}).get('ConvergenceWarning', 0)}. Warnings were re-emitted and are saved in `warnings.json`.",
                "",
                f"Saved final model: `{model_path.relative_to(PROJECT_ROOT).as_posix()}`. Reload and valid 20-feature input smoke prediction passed.",
                f"Raw dataset SHA-256 before/after: `{source_hash_after}`.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Selected model: {selected['display_name']}")
    print(f"One-time v2 test metrics: {test_metrics}")
    print(f"Final model: {model_path}")
    print(f"Training outputs: {V2_MODEL_REPORT_DIR}")
    print(f"Evaluation outputs: {V2_EVALUATION_REPORT_DIR}")


def legacy_main(v2_configuration: dict[str, Any] | None = None) -> None:
    is_v2 = v2_configuration is not None
    model_dir = V2_MODEL_DIR if is_v2 else MODEL_DIR
    report_dir = V2_MODEL_REPORT_DIR if is_v2 else REPORT_DIR
    source_hash_before = sha256_file(SOURCE_PATH)
    if source_hash_before != EXPECTED_SOURCE_HASH:
        raise RuntimeError(
            "Source CSV checksum does not match the recorded original checksum"
        )

    if is_v2:
        train_indices = list(map(int, v2_configuration["train_positions"]))
        split_train_labels = v2_configuration["training_labels"]
        test_indices = list(map(int, v2_configuration["test_positions"]))
    else:
        train_indices, split_train_labels = read_split_file(TRAIN_INDEX_PATH)
        test_indices = read_test_indices_only(TEST_INDEX_PATH)
    training_set = set(train_indices)
    test_set = set(test_indices)
    if training_set & test_set:
        raise ValueError("Training and test indices overlap")
    if not is_v2 and (len(train_indices) != 28_832 or len(test_indices) != 12_356):
        raise ValueError("Section E split sizes do not match the recorded split")
    expected_source_rows = (
        int(v2_configuration["manifest"]["source_rows"])
        if is_v2
        else 41_188
    )
    if training_set | test_set != set(range(expected_source_rows)):
        raise ValueError("Section E indices do not cover the original dataset")

    raw_training_rows: dict[int, dict[str, Any]] = {}
    source_row_count = 0
    with SOURCE_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        source_fields = reader.fieldnames
        if source_fields is None or "y" not in source_fields:
            raise ValueError("Source CSV must have a y target column")
        if "duration" not in source_fields:
            raise ValueError("Source CSV no longer contains the expected duration field")
        required_fields = set(FEATURE_COLUMNS) - {"previously_contacted"}
        if not required_fields.issubset(source_fields):
            raise ValueError("Source CSV is missing required model features")

        for index, row in enumerate(reader):
            source_row_count += 1
            if index not in training_set:
                continue

            source_target = row["y"]
            if source_target not in TARGET_MAP:
                raise ValueError(f"Unexpected training target: {source_target}")
            if TARGET_MAP[source_target] != split_train_labels[index]:
                raise ValueError(f"Training target does not match split index {index}")

            prepared: dict[str, Any] = {}
            for feature in NUMERIC_FEATURES:
                raw_value = row[feature]
                if raw_value == "":
                    prepared[feature] = np.nan
                    continue
                numeric_value = float(raw_value)
                if not np.isfinite(numeric_value):
                    raise ValueError(
                        f"Non-finite training value in {feature}, row {index}"
                    )
                if feature == "pdays" and numeric_value == 999:
                    numeric_value = 0.0
                prepared[feature] = numeric_value

            raw_pdays = row["pdays"]
            prepared["previously_contacted"] = (
                np.nan
                if raw_pdays == ""
                else int(float(raw_pdays) != 999)
            )
            for feature in CATEGORICAL_FEATURES:
                prepared[feature] = (
                    np.nan if row[feature] == "" else row[feature]
                )
            raw_training_rows[index] = prepared

    if source_row_count != expected_source_rows or set(raw_training_rows) != training_set:
        raise ValueError("Source scan did not collect every training row")

    if not is_v2:
        validate_section_e_folds(
            SECTION_E_FOLDS_PATH,
            training_set,
            test_set,
            split_train_labels,
        )

    ordered_training_indices = sorted(train_indices)
    X_train = pd.DataFrame(
        [raw_training_rows[index] for index in ordered_training_indices],
        columns=FEATURE_COLUMNS,
    )
    y_train = np.asarray(
        [split_train_labels[index] for index in ordered_training_indices],
        dtype=np.int64,
    )
    if "duration" in X_train.columns or "y" in X_train.columns:
        raise ValueError("Leakage or target column found in training features")
    if len(X_train) != len(y_train) or len(X_train) != len(train_indices):
        raise ValueError("Training features and labels have inconsistent lengths")

    if is_v2:
        if not X_train.astype(object).equals(
            v2_configuration["X_train"].astype(object)
        ) or not np.array_equal(y_train, v2_configuration["y_train"]):
            raise ValueError("Training rows differ from validated v2 source positions")
        cv_audit = v2_configuration["cv_folds"]
    else:
        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        # Keep the historical baseline's StratifiedKFold workflow independent.
        cv_audit = list(cv.split(X_train, y_train))
        for training_positions, validation_positions in cv_audit:
            if set(training_positions) & set(validation_positions):
                raise ValueError("Overlap between a CV training and validation fold")
            validation_indices = {
                ordered_training_indices[position] for position in validation_positions
            }
            if not validation_indices.issubset(training_set) or validation_indices & test_set:
                raise ValueError("CV validation fold contains a non-training index")
        saved_validation_positions: list[set[int]] = []
        with SECTION_E_FOLDS_PATH.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fold_original_indices: dict[int, set[int]] = {}
            for row in reader:
                fold_original_indices.setdefault(int(row["fold"]), set()).add(
                    int(row["original_index"])
                )
        if set(fold_original_indices) != {1, 2, 3, 4, 5}:
            raise ValueError("Saved fold numbering does not match the five CV folds")
        for fold_number in sorted(fold_original_indices):
            saved_validation_positions.append(
                {
                    ordered_training_indices.index(original_index)
                    for original_index in fold_original_indices[fold_number]
                }
            )
        audit_validation_positions = [
            set(map(int, validation_positions))
            for _, validation_positions in cv_audit
        ]
        if saved_validation_positions != audit_validation_positions:
            raise ValueError(
                "Saved Section E fold assignments do not match the GridSearchCV folds"
            )

    model_specs = [
        {
            "key": "svm",
            "display_name": "Support Vector Machine (LinearSVC)",
            "estimator": LinearSVC(
                class_weight="balanced",
                dual="auto",
                max_iter=10_000,
                random_state=RANDOM_STATE,
            ),
            "scale_numeric": True,
            "param_grid": {"classifier__C": [0.1, 1.0, 10.0]},
        },
        {
            "key": "decision_tree",
            "display_name": "Decision Tree",
            "estimator": DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "scale_numeric": False,
            "param_grid": {
                "classifier__criterion": ["gini", "entropy"],
                "classifier__max_depth": [None, 12],
                "classifier__min_samples_split": [2, 10],
                "classifier__min_samples_leaf": [1, 5],
            },
        },
        {
            "key": "knn",
            "display_name": "K-Nearest Neighbors",
            "estimator": KNeighborsClassifier(
                algorithm="brute",
                n_jobs=1,
            ),
            "scale_numeric": True,
            "param_grid": {
                "classifier__n_neighbors": [5, 15],
                "classifier__weights": ["uniform", "distance"],
                "classifier__p": [1, 2],
            },
        },
        {
            "key": "naive_bayes",
            "display_name": "Gaussian Naive Bayes",
            "estimator": GaussianNB(),
            "scale_numeric": True,
            "dense_output": True,
            "param_grid": {
                "classifier__var_smoothing": [1e-11, 1e-9, 1e-7],
            },
        },
        {
            "key": "mlp",
            "display_name": "Multi-Layer Perceptron (MLP)",
            "estimator": MLPClassifier(
                solver="adam",
                max_iter=300,
                random_state=RANDOM_STATE,
            ),
            "scale_numeric": True,
            "dense_output": True,
            "param_grid": {
                "classifier__hidden_layer_sizes": [(50,), (50, 25)],
                "classifier__alpha": [1e-4, 1e-3],
            },
        },
        {
            "key": "random_forest",
            "display_name": "Random Forest",
            "estimator": RandomForestClassifier(
                class_weight="balanced",
                n_jobs=1,
                random_state=RANDOM_STATE,
            ),
            "scale_numeric": False,
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 12],
                "classifier__min_samples_split": [2, 5],
                "classifier__min_samples_leaf": [1, 5],
                "classifier__max_features": ["sqrt"],
            },
        },
    ]

    if is_v2:
        train_and_evaluate_v2(model_specs, v2_configuration)
        return

    if tuple(spec["key"] for spec in model_specs) != MODEL_KEYS:
        raise RuntimeError("Model specification order differs from the six-model contract")
    cv_by_model = shared_cv_for_models(cv_audit)
    if any(cv_by_model[spec["key"]] is not cv_audit for spec in model_specs):
        raise RuntimeError("Model configurations do not share identical CV folds")
    for output_directory in (model_dir, report_dir):
        if output_directory.exists() and any(output_directory.iterdir()):
            raise FileExistsError(
                f"Six-model output directory is not empty: {output_directory}"
            )
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    completed: list[dict[str, Any]] = []
    for spec in model_specs:
        start = time.perf_counter()
        pipeline = make_pipeline(
            spec["estimator"],
            spec["scale_numeric"],
            spec.get("dense_output", False),
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["param_grid"],
            scoring="f1",
            cv=cv_by_model[spec["key"]],
            refit=True,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
            pre_dispatch=1,
        )
        print(f"Starting {spec['display_name']} tuning...", flush=True)
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        completed.append(
            {
                **spec,
                "search": search,
                "elapsed_seconds": elapsed,
            }
        )
        print(
            "{} best CV F1={:.6f}; params={}".format(
                spec["display_name"],
                search.best_score_,
                format_params(search.best_params_),
            ),
            flush=True,
        )

    model_paths: list[Path] = []
    for result in completed:
        model_path = model_dir / f"{result['key']}_model.joblib"
        joblib.dump(result["search"].best_estimator_, model_path)
        model_paths.append(model_path)

    model_comparison_path = report_dir / "model_comparison_cv.csv"
    with model_comparison_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "best_cv_f1",
                "cv_std_f1",
                "best_parameters",
                "scoring",
                "cv_folds",
                "training_records",
                "elapsed_seconds",
            ]
        )
        for result in completed:
            search = result["search"]
            writer.writerow(
                [
                    result["display_name"],
                    f"{search.best_score_:.8f}",
                    f"{search.cv_results_['std_test_score'][search.best_index_]:.8f}",
                    format_params(search.best_params_),
                    "f1",
                    5,
                    len(X_train),
                    f"{result['elapsed_seconds']:.2f}",
                ]
            )

    hyperparameter_path = report_dir / "hyperparameter_results.csv"
    with hyperparameter_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "parameters",
                "mean_cv_f1",
                "std_cv_f1",
                "rank_cv_f1",
                "best_candidate",
            ]
        )
        for result in completed:
            search = result["search"]
            results = search.cv_results_
            for candidate_index, params in enumerate(results["params"]):
                writer.writerow(
                    [
                        result["display_name"],
                        format_params(params),
                        f"{results['mean_test_score'][candidate_index]:.8f}",
                        f"{results['std_test_score'][candidate_index]:.8f}",
                        int(results["rank_test_score"][candidate_index]),
                        candidate_index == search.best_index_,
                    ]
                )

    source_hash_after = sha256_file(SOURCE_PATH)
    if source_hash_after != source_hash_before:
        raise RuntimeError("Original source CSV changed during model training")
    if source_hash_after != EXPECTED_SOURCE_HASH:
        raise RuntimeError("Original source CSV hash no longer matches recorded value")

    # Loading and checking the saved pipelines uses training data only.
    for model_path, result in zip(model_paths, completed):
        loaded = joblib.load(model_path)
        if not isinstance(loaded, Pipeline):
            raise TypeError(f"Saved model is not a Pipeline: {model_path}")
        if not {"preprocessor", "classifier"}.issubset(loaded.named_steps):
            raise ValueError(f"Saved pipeline is incomplete: {model_path}")
        preprocessor = loaded.named_steps["preprocessor"]
        selected_columns = {
            column
            for _, _, columns in preprocessor.transformers
            for column in columns
        }
        if "duration" in selected_columns:
            raise ValueError(f"Saved model includes duration: {model_path}")
        if result["search"].best_score_ < 0 or result["search"].best_score_ > 1:
            raise ValueError("Invalid F1 score returned by GridSearchCV")

    split_description = (
        "duplicate_safe_v2 group-aware split and materialized StratifiedGroupKFold folds"
        if is_v2
        else "existing Section E split and historical StratifiedKFold workflow"
    )
    report_lines = [
        "# Section F: Model Training and Hyperparameter Tuning",
        "",
        "**Scope:** Six binary classifiers were tuned using training data only. No held-out test features or labels were used for preprocessing, tuning, model selection, or evaluation.",
        "",
        "## Data and leakage controls",
        "",
        f"- Source: `data/raw/01_original_dataset.csv` ({source_row_count:,} records).",
        f"- Split configuration: {split_description}; {len(train_indices):,} training rows and {len(test_indices):,} held-out test rows; indices and labels were checked against the source.",
        "- Original indices were used to select training rows. The test index file was read only for its index column to verify disjointness; test labels and features were not loaded.",
        (
            "- Model tuning uses the exact five materialized `duplicate_safe_v2` fold pairs loaded from `reports/splitting/duplicate_safe_v2/grid_search_cv_splits.json`."
            if is_v2
            else "- The Section E fold assignment file was validated as training-only. Model tuning uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` as required."
        ),
        "- `duration` was excluded because it is observed only after the call and would cause target leakage.",
        "- `pdays=999` was recoded to 0 and `previously_contacted` was created as 0 for sentinel rows and 1 otherwise. Categorical `unknown` values were retained.",
        "- Numerical median imputation, categorical most-frequent imputation, scaling when used, and one-hot encoding are all inside each model's `Pipeline` and `ColumnTransformer`. Thus each CV fold fits its transformations on its own training fold only.",
        "- `OneHotEncoder(handle_unknown='ignore')` handles categories absent from an individual training fold without treating `unknown` as missing.",
        "- `GridSearchCV` uses `scoring='f1'` and `refit=True`; after tuning, each best pipeline is refitted on all training rows and saved.",
        "",
        "## Results",
        "",
        "| Model | Best parameters | Mean 5-fold CV F1 | CV F1 standard deviation |",
        "|---|---|---:|---:|",
    ]
    for result in completed:
        search = result["search"]
        report_lines.append(
            "| {} | `{}` | {:.6f} | {:.6f} |".format(
                result["display_name"],
                format_params(search.best_params_),
                search.best_score_,
                search.cv_results_["std_test_score"][search.best_index_],
            )
        )

    report_lines += [
        "",
        "The scores above are cross-validation results on the training portion only. They are not test-set results and are not an unbiased final estimate of generalization performance.",
        "",
        "## Algorithms, search grids, and model considerations",
        "",
        "### Support Vector Machine (LinearSVC)",
        "",
        "- **How it works:** Finds a linear decision boundary with a wide margin between classes.",
        "- **Why suitable:** It is effective for high-dimensional sparse one-hot features and supports class weighting for the minority positive class.",
        "- **Grid:** `C` in `[0.1, 1.0, 10.0]`; `class_weight='balanced'` and `max_iter=10000` were fixed.",
        "- **Best result:** `{}` with CV F1 `{:.6f}`.".format(
            format_params(next(r for r in completed if r["key"] == "svm")["search"].best_params_),
            next(r for r in completed if r["key"] == "svm")["search"].best_score_,
        ),
        "- **Advantages / limitations:** Fast for this sparse feature space and handles many features well; this implementation is linear and may not capture nonlinear boundaries.",
        "",
        "### Decision Tree",
        "",
        "- **How it works:** Repeatedly splits on features to form decision rules.",
        "- **Why suitable:** It can capture nonlinear patterns and feature interactions without requiring numeric feature scaling.",
        "- **Grid:** `max_depth` in `[None, 12]`; `min_samples_split` in `[2, 10]`; `min_samples_leaf` in `[1, 5]`; `criterion` in `['gini', 'entropy']`; `class_weight='balanced'`.",
        "- **Best result:** `{}` with CV F1 `{:.6f}`.".format(
            format_params(next(r for r in completed if r["key"] == "decision_tree")["search"].best_params_),
            next(r for r in completed if r["key"] == "decision_tree")["search"].best_score_,
        ),
        "- **Advantages / limitations:** Easy to explain and captures nonlinear rules; a single tree can be unstable and can overfit, so depth and leaf-size limits were tested.",
        "",
        "### K-Nearest Neighbors",
        "",
        "- **How it works:** Predicts from the labels of nearby training examples.",
        "- **Why suitable:** It provides a useful local-pattern baseline for numeric and one-hot features.",
        "- **Grid:** `n_neighbors` in `[5, 15]`; `weights` in `['uniform', 'distance']`; `p` in `[1, 2]` (Manhattan and Euclidean distance). Numeric features are standardized.",
        "- **Best result:** `{}` with CV F1 `{:.6f}`.".format(
            format_params(next(r for r in completed if r["key"] == "knn")["search"].best_params_),
            next(r for r in completed if r["key"] == "knn")["search"].best_score_,
        ),
        "- **Advantages / limitations:** Simple and flexible with little fitting-time assumption; prediction can be expensive, and distance-based results can be affected by high dimensionality and class imbalance.",
        "",
        "### Gaussian Naive Bayes",
        "",
        "- **How it works:** Applies Bayes' rule with a Gaussian distribution for each feature within each class and assumes conditional feature independence.",
        "- **Why suitable:** It is a fast probabilistic baseline for a binary classification task.",
        "- **Grid:** `var_smoothing` in `[1e-11, 1e-9, 1e-7]`. Numeric values are standardized; one-hot features are kept binary and transformed to dense output for `GaussianNB` compatibility.",
        "- **Best result:** `{}` with CV F1 `{:.6f}`.".format(
            format_params(next(r for r in completed if r["key"] == "naive_bayes")["search"].best_params_),
            next(r for r in completed if r["key"] == "naive_bayes")["search"].best_score_),
        "- **Advantages / limitations:** Very fast and compact; the independence and Gaussian assumptions may not match correlated economic variables or binary one-hot features.",
        "",
        "### Multi-Layer Perceptron (MLP)",
        "",
        "- **How it works:** Learns nonlinear feature representations through one or more hidden layers.",
        "- **Why suitable:** The scaled numerical inputs and dense one-hot representation allow the MLP to model nonlinear interactions.",
        "- **Grid:** `hidden_layer_sizes` in `[(50,), (50, 25)]`; `alpha` in `[1e-4, 1e-3]`; `solver='adam'`, `max_iter=300`, and `random_state=42` are fixed.",
        "- **Dense preprocessing:** Categorical one-hot output is dense for MLP compatibility; numerical features are standardized.",
        "- **Class balancing:** `MLPClassifier` does not support `class_weight`, so no class balancing parameter is added. It is applied consistently with its fixed estimator configuration.",
        "- **Convergence:** The MLP search emitted `ConvergenceWarning` at the configured 300-iteration limit; interpret its CV score with this limitation.",
        "- **Advantages / limitations:** Can capture nonlinear patterns, but convergence and runtime depend on architecture and scaling.",
        "",
        "### Random Forest",
        "",
        "- **How it works:** Aggregates predictions from many randomized decision trees.",
        "- **Why suitable:** It can model nonlinear relationships and feature interactions while using the existing categorical encoding.",
        "- **Grid:** `n_estimators` in `[100, 200]`; `max_depth` in `[None, 12]`; `min_samples_split` in `[2, 5]`; `min_samples_leaf` in `[1, 5]`; `max_features='sqrt'`; `class_weight='balanced'` and `n_jobs=1` are fixed.",
        "- **Advantages / limitations:** More robust than a single tree and provides nonlinear ensemble predictions, with larger grids requiring more memory and runtime.",
        "",
        "## Why F1 is used",
        "",
        "The target is imbalanced (about 88.73% `no` and 11.27% `yes`). Accuracy alone can look high for a model that mostly predicts `no` while missing many subscribers. F1 combines precision and recall for the positive `yes` class, so it is used as the hyperparameter-selection score. No accuracy or other held-out test metrics were calculated in this section.",
        "",
        "## Final test-set boundary",
        "",
        "The test set was not used for fitting, cross-validation, tuning, or model selection. It must remain untouched until all choices are fixed. Any later final evaluation should apply transformations learned from training data only; the globally scaled Section D demonstration dataset and its parameters were not used here.",
        "",
        "## Saved artifacts and verification",
        "",
    ]
    for model_path in model_paths:
        report_lines.append(
            f"- `{model_path.relative_to(PROJECT_ROOT).as_posix()}`: "
            "complete preprocessing-plus-classifier pipeline."
        )
    report_lines += [
        "- `reports/model_training/six_model_run/model_comparison_cv.csv`: best CV F1 and parameters for each model.",
        "- `reports/model_training/six_model_run/hyperparameter_results.csv`: CV F1 for every searched parameter candidate.",
        f"- Source SHA-256 before and after training: `{source_hash_before}`.",
        "- All six saved objects were reloaded and checked as pipelines; no pipeline includes `duration`.",
        "",
    ]
    (report_dir / "model_training_report.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    for result in completed:
        search = result["search"]
        print(
            "Completed {}: best CV F1={:.6f}, best_params={}".format(
                result["display_name"],
                search.best_score_,
                format_params(search.best_params_),
            ),
            flush=True,
        )
    print(f"Training records: {len(X_train):,}; held-out test records untouched.")
    print(f"Source SHA-256 unchanged: {source_hash_after}")
    print(f"Report directory: {report_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        choices=["v2", "legacy"],
        default="v2",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Load and validate split/CV artifacts without fitting or evaluating models",
    )
    args = parser.parse_args()

    if args.validate_only:
        if args.experiment == "v2":
            validate_v2_configuration()
            return
        raise RuntimeError(
            "Legacy validation is separate; use --experiment v2 --validate-only"
        )

    if args.experiment == "v2":
        v2_configuration = validate_v2_configuration()
        legacy_main(v2_configuration=v2_configuration)
        return

    legacy_main()


if __name__ == "__main__":
    main()
