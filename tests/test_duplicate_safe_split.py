from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "01_original_dataset.csv"
V1_SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "duplicate_safe_v1"
V1_REPORT_DIR = PROJECT_ROOT / "reports" / "splitting" / "duplicate_safe_v1"
V2_SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "duplicate_safe_v2"
V2_REPORT_DIR = PROJECT_ROOT / "reports" / "splitting" / "duplicate_safe_v2"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATOR = load_module(
    "duplicate_safe_v2_generator",
    PROJECT_ROOT / "ml" / "splitting" / "create_duplicate_safe_split_v2.py",
)
TRAINER = load_module(
    "duplicate_safe_v2_trainer",
    PROJECT_ROOT / "ml" / "training" / "train_models.py",
)


def load_v2_artifacts():
    raw = pd.read_csv(SOURCE_PATH)
    train = pd.read_csv(V2_SPLIT_DIR / "train_indices.csv")
    test = pd.read_csv(V2_SPLIT_DIR / "test_indices.csv")
    folds = pd.read_csv(V2_REPORT_DIR / "cross_validation_folds.csv")
    split_manifest = json.loads(
        (V2_SPLIT_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    cv_manifest = json.loads(
        (V2_REPORT_DIR / "grid_search_cv_splits.json").read_text(encoding="utf-8")
    )
    return raw, train, test, folds, split_manifest, cv_manifest


def test_model_input_definition_and_verified_mixed_target_statistics():
    raw, train, test, folds, manifest, _ = load_v2_artifacts()
    features = GENERATOR.build_model_feature_frame(raw)
    group_ids, conflicts = GENERATOR.detect_conflicting_target_groups(raw, features)

    assert list(features.columns) == GENERATOR.MODEL_FEATURE_COLUMNS
    assert not {"duration", "y", "duplicate_group_id", "group_id"}.intersection(features.columns)
    assert len(conflicts) == 237
    assert sum(len(group["original_positions"]) for group in conflicts) == 542
    assert sum(
        int((raw.iloc[group["original_positions"]]["y"] == "yes").sum())
        for group in conflicts
    ) == 251
    assert sum(
        int((raw.iloc[group["original_positions"]]["y"] == "no").sum())
        for group in conflicts
    ) == 291
    assert manifest["duplicate_analysis"]["mixed_target_groups_retained"] is True
    assert len(train) + len(test) == len(raw)
    assert len(folds) == len(train)
    assert group_ids.max() + 1 == features.groupby(
        GENERATOR.MODEL_FEATURE_COLUMNS, sort=False, dropna=False
    ).ngroups


def test_train_test_partition_preserves_rows_labels_and_duplicate_groups():
    raw, train, test, _, manifest, _ = load_v2_artifacts()
    all_positions = set(range(len(raw)))
    train_positions = train.original_index.to_numpy(dtype=int)
    test_positions = test.original_index.to_numpy(dtype=int)
    features = GENERATOR.build_model_feature_frame(raw)
    groups, _ = GENERATOR.detect_conflicting_target_groups(raw, features)

    assert set(train_positions).isdisjoint(test_positions)
    assert set(train_positions) | set(test_positions) == all_positions
    assert len(train_positions) + len(test_positions) == len(raw)
    assert np.array_equal(train.y.to_numpy(), raw.y.map({"no": 0, "yes": 1}).to_numpy()[train_positions])
    assert np.array_equal(test.y.to_numpy(), raw.y.map({"no": 0, "yes": 1}).to_numpy()[test_positions])
    assert np.array_equal(train.duplicate_group_id.to_numpy(), groups[train_positions])
    assert np.array_equal(test.duplicate_group_id.to_numpy(), groups[test_positions])
    assert set(train.duplicate_group_id).isdisjoint(test.duplicate_group_id)
    assert manifest["train_test_parameters"] == {
        "n_splits": 3,
        "test_fold_number": 1,
        "test_fraction_target": "approximately one third",
        "selection_rationale": (
            "Reserve one of three group-stratified folds for held-out testing; "
            "group constraints make the realized ratio approximate."
        ),
        "shuffle": True,
        "random_state": 42,
    }


def test_materialized_cv_has_valid_local_global_mapping_and_group_isolation():
    raw, train, _, fold_rows, manifest, cv_manifest = load_v2_artifacts()
    train_global = train.original_index.to_numpy(dtype=int)
    train_y = train.y.to_numpy(dtype=int)
    train_groups = train.duplicate_group_id.to_numpy(dtype=int)
    expected_local = set(range(len(train)))
    validation_seen = []
    group_fold = {}

    assert cv_manifest["method"] == "StratifiedGroupKFold"
    assert cv_manifest["n_splits"] == 5
    assert cv_manifest["shuffle"] is True
    assert cv_manifest["random_state"] == 42
    assert len(cv_manifest["folds"]) == 5
    assert set(fold_rows.fold) == {1, 2, 3, 4, 5}
    assert fold_rows.original_index.is_unique

    for fold_number, entry in enumerate(cv_manifest["folds"], start=1):
        local_train = np.asarray(entry["training_local_positions"], dtype=int)
        local_valid = np.asarray(entry["validation_local_positions"], dtype=int)
        global_train = np.asarray(entry["training_original_indices"], dtype=int)
        global_valid = np.asarray(entry["validation_original_indices"], dtype=int)

        assert entry["fold"] == fold_number
        assert set(local_train).isdisjoint(local_valid)
        assert set(local_train) | set(local_valid) == expected_local
        assert all(0 <= value < len(train) for value in local_train)
        assert all(0 <= value < len(train) for value in local_valid)
        assert np.array_equal(train_global[local_train], global_train)
        assert np.array_equal(train_global[local_valid], global_valid)
        assert set(train_groups[local_train]).isdisjoint(train_groups[local_valid])
        validation_seen.extend(local_valid.tolist())
        for group in np.unique(train_groups[local_valid]):
            group_fold.setdefault(int(group), set()).add(fold_number)

    assert sorted(validation_seen) == list(range(len(train)))
    assert all(len(fold_ids) == 1 for fold_ids in group_fold.values())
    assert set(fold_rows.original_index) == set(train_global)
    assert set(fold_rows.local_training_position) == expected_local
    assert manifest["validation"]["every_row_exactly_once"] is True
    assert manifest["validation"]["no_duplicate_group_cross_cv"] is True


def test_saved_split_and_cv_are_reproducible_with_seed_42():
    raw, train, test, _, _, cv_manifest = load_v2_artifacts()
    features = GENERATOR.build_model_feature_frame(raw)
    groups, _ = GENERATOR.detect_conflicting_target_groups(raw, features)
    y = raw.y.map({"no": 0, "yes": 1}).to_numpy(dtype=int)
    train_expected, test_expected = next(
        StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(
            features, y, groups=groups
        )
    )
    assert set(train_expected) == set(train.original_index)
    assert set(test_expected) == set(test.original_index)

    train_positions = np.sort(train.original_index.to_numpy(dtype=int))
    local_y = y[train_positions]
    local_groups = groups[train_positions]
    reproduced = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
            features.iloc[train_positions].reset_index(drop=True),
            local_y,
            groups=local_groups,
        )
    )
    for expected, recorded in zip(reproduced, cv_manifest["folds"]):
        assert np.array_equal(expected[0], recorded["training_local_positions"])
        assert np.array_equal(expected[1], recorded["validation_local_positions"])


def test_all_six_model_configurations_share_the_same_fold_object():
    _, _, _, _, _, cv_manifest = load_v2_artifacts()
    cv_folds = [
        (
            np.asarray(entry["training_local_positions"], dtype=np.int64),
            np.asarray(entry["validation_local_positions"], dtype=np.int64),
        )
        for entry in cv_manifest["folds"]
    ]
    model_cv = TRAINER.shared_cv_for_models(cv_folds)

    assert tuple(model_cv) == (
        "svm", "decision_tree", "knn", "naive_bayes", "mlp", "random_forest"
    )
    assert all(folds is cv_folds for folds in model_cv.values())


def test_validation_only_loads_v2_rows_and_folds_without_training():
    config = TRAINER.validate_v2_configuration()

    assert config["X_train"].columns.tolist() == TRAINER.FEATURE_COLUMNS
    assert "duration" not in config["X_train"].columns
    assert "y" not in config["X_train"].columns
    assert "duplicate_group_id" not in config["X_train"].columns
    assert config["X_train"].index.equals(pd.RangeIndex(len(config["X_train"])))
    assert len(config["cv_folds"]) == 5
    assert config["manifest"]["source_rows"] == 41_188


def test_six_model_cv_outputs_and_selected_model_smoke_prediction():
    raw, train, _, _, _, _ = load_v2_artifacts()
    cv_results = pd.read_csv(
        PROJECT_ROOT / "reports" / "model_training" / "duplicate_safe_v2" / "cv_results.csv"
    )
    fold_metrics = pd.read_csv(
        PROJECT_ROOT / "reports" / "model_training" / "duplicate_safe_v2" / "fold_level_metrics.csv"
    )
    comparison = pd.read_csv(
        PROJECT_ROOT / "reports" / "model_training" / "duplicate_safe_v2" / "model_comparison_summary.csv"
    )
    configuration = json.loads(
        (PROJECT_ROOT / "reports" / "model_training" / "duplicate_safe_v2" / "training_configuration.json").read_text(encoding="utf-8")
    )
    metrics = json.loads(
        (PROJECT_ROOT / "reports" / "model_evaluation" / "duplicate_safe_v2" / "test_metrics.json").read_text(encoding="utf-8")
    )
    warning_records = json.loads(
        (PROJECT_ROOT / "reports" / "model_training" / "duplicate_safe_v2" / "warnings.json").read_text(encoding="utf-8")
    )

    expected_models = set(TRAINER.MODEL_KEYS)
    assert set(cv_results.model) == expected_models
    assert set(comparison.model) == expected_models
    assert fold_metrics.groupby("model").size().to_dict() == {key: 5 for key in expected_models}
    assert configuration["test_evaluations"] == 1
    assert configuration["selected_model"] == "random_forest"
    assert metrics["test_rows"] == 13_729
    assert sum(
        row["category"] == "ConvergenceWarning" and row["model"] == "mlp"
        for row in warning_records
    ) == 16

    model = joblib.load(
        PROJECT_ROOT / "ml" / "saved_models" / "duplicate_safe_v2" / "selected_model.joblib"
    )
    features = GENERATOR.build_model_feature_frame(raw)
    original_position = int(train.original_index.iloc[0])
    valid_input = features.iloc[[original_position]].reset_index(drop=True)
    assert valid_input.columns.tolist() == TRAINER.FEATURE_COLUMNS
    assert "duration" not in valid_input.columns
    assert "y" not in valid_input.columns
    prediction = model.predict(valid_input)
    assert len(prediction) == 1
    assert int(prediction[0]) in (0, 1)

