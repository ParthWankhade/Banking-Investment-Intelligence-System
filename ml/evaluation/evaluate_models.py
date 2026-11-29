"""Evaluate the isolated six-model run on the fixed Section E test split."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from ml.training.train_models import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_MAP,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "01_original_dataset.csv"
TRAIN_INDEX_PATH = PROJECT_ROOT / "data" / "splits" / "train_indices.csv"
TEST_INDEX_PATH = PROJECT_ROOT / "data" / "splits" / "test_indices.csv"
SPLIT_REPORT_PATH = (
    PROJECT_ROOT / "reports" / "splitting" / "train_test_distribution.csv"
)
MODEL_DIRECTORY = PROJECT_ROOT / "ml" / "saved_models" / "six_model_run"
OUTPUT_DIRECTORY = PROJECT_ROOT / "reports" / "model_evaluation" / "six_model_run"

EXPECTED_SOURCE_HASH = (
    "5797716d254c8259177486baf6b0695df48c2fa8e33bda4c40c2fbf5cf34e475"
)
EXPECTED_SOURCE_ROWS = 41_188
EXPECTED_TRAIN_ROWS = 28_832
EXPECTED_TEST_ROWS = 12_356
EXPECTED_TEST_COUNTS = {"no": 10_964, "yes": 1_392}
CLASS_NAMES = {0: "no", 1: "yes"}
MODEL_SPECS = (
    ("svm", "svm_model.joblib", "Linear SVM"),
    ("decision_tree", "decision_tree_model.joblib", "Decision Tree"),
    ("knn", "knn_model.joblib", "K-Nearest Neighbors"),
    ("naive_bayes", "naive_bayes_model.joblib", "Gaussian Naive Bayes"),
    ("mlp", "mlp_model.joblib", "Multi-Layer Perceptron (MLP)"),
    ("random_forest", "random_forest_model.joblib", "Random Forest"),
)
METRIC_FIELDS = (
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "average_precision",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_index_column(path: Path) -> list[int]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, None)
        if headers is None or "original_index" not in headers:
            raise ValueError(f"Missing original_index column in {path}")
        index_position = headers.index("original_index")
        return [int(row[index_position]) for row in reader]


def count_source_records_and_get_fields(path: Path) -> tuple[int, list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, None)
        if headers is None:
            raise ValueError(f"Original dataset has no header: {path}")
        return sum(1 for _ in reader), headers


def validate_index_structure(
    source_count: int,
    train_indices: list[int],
    test_indices: list[int],
) -> tuple[set[int], set[int]]:
    train_set = set(train_indices)
    test_set = set(test_indices)
    if len(train_indices) != EXPECTED_TRAIN_ROWS:
        raise ValueError(f"Expected {EXPECTED_TRAIN_ROWS} training indices")
    if len(test_indices) != EXPECTED_TEST_ROWS:
        raise ValueError(f"Expected {EXPECTED_TEST_ROWS} test indices")
    if len(train_set) != len(train_indices) or len(test_set) != len(test_indices):
        raise ValueError("Duplicate original indices found in a split file")
    if train_set & test_set:
        raise ValueError("Training and test indices overlap")
    if source_count != EXPECTED_SOURCE_ROWS:
        raise ValueError(f"Expected {EXPECTED_SOURCE_ROWS} source records")
    if train_set | test_set != set(range(source_count)):
        raise ValueError("Split indices do not cover the original dataset")
    return train_set, test_set


def validate_model_pipeline(model: Pipeline, model_name: str) -> None:
    if not isinstance(model, Pipeline):
        raise TypeError(f"{model_name} is not a scikit-learn Pipeline")
    if not {"preprocessor", "classifier"}.issubset(model.named_steps):
        raise ValueError(f"{model_name} is missing pipeline steps")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    selected_columns: list[str] = []
    for _, _, columns in preprocessor.transformers_:
        if isinstance(columns, str):
            selected_columns.append(columns)
        else:
            selected_columns.extend(list(columns))

    if "duration" in selected_columns:
        raise ValueError(f"{model_name} includes duration in its input features")
    if selected_columns != FEATURE_COLUMNS:
        raise ValueError(
            f"{model_name} input feature order differs from the training pipeline"
        )
    if set(classifier.classes_) != {0, 1}:
        raise ValueError(f"{model_name} does not expose both target classes")


def load_test_split_labels(expected_indices: set[int]) -> dict[int, int]:
    with TEST_INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected_fields = {"original_index", "y"}
        if reader.fieldnames is None or not expected_fields.issubset(reader.fieldnames):
            raise ValueError("Test index file must contain original_index and y")
        labels = {
            int(row["original_index"]): int(row["y"])
            for row in reader
        }
    if set(labels) != expected_indices:
        raise ValueError("Test labels do not match the test index set")
    if not set(labels.values()).issubset({0, 1}):
        raise ValueError("Unexpected target label in test index file")
    return labels


def prepare_model_row(source_row: dict[str, str], row_index: int) -> dict[str, Any]:
    prepared: dict[str, Any] = {}
    for feature in NUMERIC_FEATURES:
        raw_value = source_row[feature]
        if raw_value == "":
            prepared[feature] = np.nan
            continue
        numeric_value = float(raw_value)
        if not np.isfinite(numeric_value):
            raise ValueError(f"Non-finite {feature} value at source row {row_index}")
        if feature == "pdays" and numeric_value == 999:
            numeric_value = 0.0
        prepared[feature] = numeric_value

    raw_pdays = source_row["pdays"]
    prepared["previously_contacted"] = (
        np.nan if raw_pdays == "" else int(float(raw_pdays) != 999)
    )
    for feature in CATEGORICAL_FEATURES:
        prepared[feature] = np.nan if source_row[feature] == "" else source_row[feature]
    return prepared


def load_test_data(
    test_indices: set[int],
    split_labels: dict[int, int],
    source_fields: list[str],
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    required_source_fields = (
        set(FEATURE_COLUMNS)
        - {"previously_contacted"}
    ) | {"y", "duration"}
    if not required_source_fields.issubset(source_fields):
        raise ValueError("Original dataset is missing required source columns")

    rows_by_index: dict[int, dict[str, Any]] = {}
    labels_by_index: dict[int, int] = {}
    with SOURCE_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        for row_index, source_row in enumerate(csv.DictReader(stream)):
            if row_index not in test_indices:
                continue
            target = source_row["y"]
            if target not in TARGET_MAP:
                raise ValueError(f"Unexpected test target at row {row_index}: {target}")
            target_value = TARGET_MAP[target]
            if split_labels[row_index] != target_value:
                raise ValueError(f"Test target does not match split index {row_index}")
            rows_by_index[row_index] = prepare_model_row(source_row, row_index)
            labels_by_index[row_index] = target_value

    ordered_indices = sorted(test_indices)
    if set(rows_by_index) != test_indices:
        raise ValueError("Not every test index matched a source CSV record")
    if set(labels_by_index) != test_indices:
        raise ValueError("Not every test index has a source target label")

    test_features = pd.DataFrame(
        [rows_by_index[index] for index in ordered_indices],
        columns=FEATURE_COLUMNS,
    )
    if "duration" in test_features.columns or "y" in test_features.columns:
        raise ValueError("Leakage or target column found in test model inputs")
    test_labels = np.asarray(
        [labels_by_index[index] for index in ordered_indices],
        dtype=np.int64,
    )
    return test_features, test_labels, ordered_indices


def validate_test_distribution(y_test: np.ndarray) -> dict[str, int]:
    counts = {
        CLASS_NAMES[label]: int(np.count_nonzero(y_test == label))
        for label in (0, 1)
    }
    if len(y_test) != EXPECTED_TEST_ROWS:
        raise ValueError(f"Expected {EXPECTED_TEST_ROWS} test records")
    if counts != EXPECTED_TEST_COUNTS:
        raise ValueError(f"Unexpected test target distribution: {counts}")

    with SPLIT_REPORT_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        report = list(csv.DictReader(stream))
    report_counts = {
        row["target_label"]: int(row["records"])
        for row in report
        if row["split"] == "test" and row["target_label"] in CLASS_NAMES.values()
    }
    if report_counts != EXPECTED_TEST_COUNTS or counts != report_counts:
        raise ValueError(
            f"Test target distribution does not match Section E report: {counts}"
        )
    return counts


def positive_class_scores(
    model: Pipeline,
    features: pd.DataFrame,
) -> tuple[np.ndarray, str]:
    classifier = model.named_steps["classifier"]
    classes = np.asarray(classifier.classes_)
    positive_positions = np.flatnonzero(classes == 1)
    if len(positive_positions) != 1:
        raise ValueError("Could not locate positive class 1 in the fitted classifier")
    positive_position = int(positive_positions[0])

    if hasattr(classifier, "predict_proba"):
        scores = model.predict_proba(features)[:, positive_position]
        method = "predict_proba"
    elif hasattr(classifier, "decision_function"):
        raw_scores = np.asarray(model.decision_function(features))
        if raw_scores.ndim == 1:
            scores = raw_scores if positive_position == 1 else -raw_scores
        else:
            scores = raw_scores[:, positive_position]
        method = "decision_function"
    else:
        raise ValueError(
            f"{type(classifier).__name__} supports neither predict_proba "
            "nor decision_function"
        )

    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(features) or not np.isfinite(scores).all():
        raise ValueError("Model produced invalid positive-class scores")
    return scores, method


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix(
    model_name: str,
    matrix: np.ndarray,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["no", "yes"],
        yticklabels=["no", "yes"],
        xlabel="Predicted label",
        ylabel="Actual label",
        title=f"{model_name} - Confusion Matrix",
    )
    threshold = matrix.max() / 2
    for row_index in range(2):
        for column_index in range(2):
            axis.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row_index, column_index] > threshold else "#102a43",
                fontsize=12,
                fontweight="bold",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_comparison_curves(
    evaluated: list[dict[str, Any]],
    output_directory: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    for item in evaluated:
        false_positive_rate, true_positive_rate, _ = roc_curve(
            item["y_true"],
            item["scores"],
            pos_label=1,
        )
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            linewidth=2,
            label=f"{item['model']} (AUC={item['roc_auc']:.3f})",
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Chance")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC Curves - Held-out Test Set",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="lower right")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_directory / "roc_curve_comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 6))
    for item in evaluated:
        precision, recall, _ = precision_recall_curve(
            item["y_true"],
            item["scores"],
            pos_label=1,
        )
        axis.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{item['model']} (AP={item['average_precision']:.3f})",
        )
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-Recall Curves - Held-out Test Set",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="upper right")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_directory / "precision_recall_comparison.png", dpi=180)
    plt.close(figure)


def save_metric_comparison_chart(
    metric_rows: list[dict[str, Any]],
    output_directory: Path,
) -> None:
    metrics = (
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-score"),
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "Average precision"),
    )
    model_names = [row["model"] for row in metric_rows]
    values = np.asarray(
        [[float(row[key]) for key, _ in metrics] for row in metric_rows]
    )
    figure, axis = plt.subplots(figsize=(11, 6))
    bar_width = 0.19
    positions = np.arange(len(metrics))
    colors = ["#287d8e", "#2a9d8f", "#e76f51", "#457b9d"]
    for model_index, model_name in enumerate(model_names):
        axis.bar(
            positions + (model_index - (len(model_names) - 1) / 2) * bar_width,
            values[model_index],
            width=bar_width,
            label=model_name,
            color=colors[model_index % len(colors)],
        )
    axis.set(
        xticks=positions,
        xticklabels=[label for _, label in metrics],
        ylim=(0, 1.05),
        ylabel="Score",
        title="Model Metrics - Held-out Test Set",
    )
    axis.legend(loc="lower right")
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(
        output_directory / "model_metrics_comparison.png",
        dpi=180,
    )
    plt.close(figure)


def best_model_names(metric_rows: list[dict[str, Any]], field: str) -> list[str]:
    highest_score = max(float(row[field]) for row in metric_rows)
    return [
        row["model"]
        for row in metric_rows
        if np.isclose(float(row[field]), highest_score, rtol=0, atol=1e-12)
    ]


def write_evaluation_report(
    metric_rows: list[dict[str, Any]],
    class_counts: dict[str, int],
    test_index_hash: str,
    source_hash: str,
    output_path: Path,
) -> None:
    report_lines = [
        "# Section G: Model Evaluation and Comparative Analysis",
        "",
        "**Evaluation set:** the existing held-out test split. No model was retrained,",
        "no hyperparameters or thresholds were tuned, and no preprocessing was fitted",
        "on the test data. Each saved pipeline applied its already-fitted preprocessing.",
        "",
        "**Historical caveat:** This split was already used to evaluate the original",
        "four models. These six-model results are therefore not a fresh independent",
        "test estimate across all models.",
        "",
        "## Test data validation",
        "",
        f"- Test records: {EXPECTED_TEST_ROWS:,}.",
        f"- Target distribution: no = {class_counts['no']:,}; yes = {class_counts['yes']:,}.",
        "- Test indices match the corresponding original CSV rows and Section E labels.",
        "- Training/test indices are disjoint and together cover the original records.",
        "- Model inputs contain the 20 training-script features; `duration` is excluded.",
        "- `pdays=999` is changed to 0 and `previously_contacted` indicates whether",
        "  the customer had been contacted before. Categorical values, including",
        "  `unknown`, are passed through to the fitted pipeline.",
        f"- Test index SHA-256: `{test_index_hash}`.",
        f"- Original CSV SHA-256: `{source_hash}`.",
        "",
        "## Test-set metric comparison",
        "",
        "| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC-AUC | Average precision |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        report_lines.append(
            "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
                row["model"],
                row["accuracy"],
                row["precision"],
                row["recall"],
                row["f1_score"],
                row["roc_auc"],
                row["average_precision"],
            )
        )

    report_lines += ["", "## Best model by metric", ""]
    best_metric_labels = (
        ("f1_score", "F1-score"),
        ("recall", "Recall"),
        ("precision", "Precision"),
        ("roc_auc", "ROC-AUC"),
    )
    for field, label in best_metric_labels:
        leaders = ", ".join(best_model_names(metric_rows, field))
        report_lines.append(f"- **{label}:** {leaders}.")

    report_lines += [
        "",
        "These metric leaders are reported separately; no single overall winner is",
        "selected from one metric alone. Precision describes how many predicted",
        "subscribers actually subscribed, while recall describes how many actual",
        "subscribers were found. With the test set's class imbalance, both are",
        "important: high accuracy can coexist with poor detection of the minority",
        "`yes` class. F1 summarizes the precision/recall trade-off.",
        "",
        "ROC-AUC and average precision use `predict_proba` scores where the classifier",
        "supports them. Linear SVM uses its `decision_function` scores. Class labels",
        "come from each pipeline's default `predict()` decision rule; no threshold",
        "was selected using the test data. Average precision is the summary used for",
        "the precision-recall curves.",
        "",
        "## Classification and confusion matrices",
        "",
        "Confusion matrices use actual labels as rows and predicted labels as columns",
        "in the order `no`, `yes`. Every matrix contains all 12,356 test records.",
        "Per-class, macro-average, and weighted-average classification details are",
        "available in `classification_reports.csv`.",
        "",
        "## Cross-validation versus held-out test results",
        "",
        "These are held-out test-set results and are distinct from the training-set",
        "5-fold cross-validation F1 scores shown in Section F. The test set was not",
        "used during training, hyperparameter tuning, or threshold selection.",
        "",
    ]
    output_path.write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    source_hash_before = sha256_file(SOURCE_PATH)
    if source_hash_before != EXPECTED_SOURCE_HASH:
        raise RuntimeError("Original CSV checksum differs from the expected value")

    train_indices = read_index_column(TRAIN_INDEX_PATH)
    test_indices = read_index_column(TEST_INDEX_PATH)
    source_record_count, source_fields = count_source_records_and_get_fields(
        SOURCE_PATH
    )
    train_set, test_set = validate_index_structure(
        source_record_count,
        train_indices,
        test_indices,
    )

    model_hashes_before = {
        key: sha256_file(MODEL_DIRECTORY / filename)
        for key, filename, _ in MODEL_SPECS
    }
    models: dict[str, Pipeline] = {}
    for key, filename, display_name in MODEL_SPECS:
        model = joblib.load(MODEL_DIRECTORY / filename)
        validate_model_pipeline(model, display_name)
        models[key] = model

    test_split_labels = load_test_split_labels(test_set)
    test_features, y_test, ordered_test_indices = load_test_data(
        test_set,
        test_split_labels,
        source_fields,
    )
    class_counts = validate_test_distribution(y_test)

    if len(train_set) != EXPECTED_TRAIN_ROWS:
        raise ValueError("Training index set has an unexpected size")
    if "duration" in test_features.columns:
        raise ValueError("duration must not be passed to any model")

    test_index_hash = hashlib.sha256(
        ",".join(str(index) for index in ordered_test_indices).encode("ascii")
    ).hexdigest()

    if OUTPUT_DIRECTORY.exists() and any(OUTPUT_DIRECTORY.iterdir()):
        raise FileExistsError(
            f"Six-model evaluation output directory is not empty: {OUTPUT_DIRECTORY}"
        )
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    test_summary_rows = [
        {
            "target_value": target,
            "target_label": label,
            "records": class_counts[label],
            "percentage": f"{class_counts[label] / len(y_test) * 100:.6f}",
        }
        for target, label in ((0, "no"), (1, "yes"))
    ]
    write_csv(
        OUTPUT_DIRECTORY / "test_dataset_summary.csv",
        ["target_value", "target_label", "records", "percentage"],
        test_summary_rows,
    )

    evaluated: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    classification_rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, np.ndarray] = {}

    for key, _, display_name in MODEL_SPECS:
        model = models[key]
        predictions = np.asarray(model.predict(test_features), dtype=np.int64)
        if len(predictions) != EXPECTED_TEST_ROWS:
            raise ValueError(f"{display_name} predicted an unexpected record count")
        scores, score_method = positive_class_scores(model, test_features)

        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        if int(matrix.sum()) != EXPECTED_TEST_ROWS:
            raise ValueError(f"{display_name} confusion matrix has an invalid total")
        confusion_matrices[key] = matrix
        metrics = {
            "model": display_name,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(
                precision_score(y_test, predictions, pos_label=1, zero_division=0)
            ),
            "recall": float(
                recall_score(y_test, predictions, pos_label=1, zero_division=0)
            ),
            "f1_score": float(
                f1_score(y_test, predictions, pos_label=1, zero_division=0)
            ),
            "roc_auc": float(roc_auc_score(y_test, scores)),
            "average_precision": float(average_precision_score(y_test, scores)),
            "score_method": score_method,
            "test_records": EXPECTED_TEST_ROWS,
            "test_index_sha256": test_index_hash,
        }
        metric_rows.append(metrics)
        evaluated.append(
            {
                **metrics,
                "y_true": y_test,
                "scores": scores,
            }
        )

        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["no", "yes"],
            output_dict=True,
            zero_division=0,
        )
        for category in ("no", "yes", "macro avg", "weighted avg"):
            values = report[category]
            classification_rows.append(
                {
                    "model": display_name,
                    "class_or_average": category,
                    "precision": f"{values['precision']:.8f}",
                    "recall": f"{values['recall']:.8f}",
                    "f1_score": f"{values['f1-score']:.8f}",
                    "support": int(values["support"]),
                }
            )
        classification_rows.append(
            {
                "model": display_name,
                "class_or_average": "accuracy",
                "precision": "",
                "recall": "",
                "f1_score": f"{report['accuracy']:.8f}",
                "support": EXPECTED_TEST_ROWS,
            }
        )

        confusion_path = OUTPUT_DIRECTORY / f"{key}_confusion_matrix.csv"
        write_csv(
            confusion_path,
            ["actual_predicted", "no", "yes"],
            [
                {
                    "actual_predicted": "no",
                    "no": int(matrix[0, 0]),
                    "yes": int(matrix[0, 1]),
                },
                {
                    "actual_predicted": "yes",
                    "no": int(matrix[1, 0]),
                    "yes": int(matrix[1, 1]),
                },
            ],
        )
        save_confusion_matrix(
            display_name,
            matrix,
            OUTPUT_DIRECTORY / f"{key}_confusion_matrix.png",
        )

    metric_fields = [
        "model",
        *METRIC_FIELDS,
        "score_method",
        "test_records",
        "test_index_sha256",
    ]
    write_csv(
        OUTPUT_DIRECTORY / "test_metrics_comparison.csv",
        metric_fields,
        [
            {
                **{
                    key: (
                        f"{row[key]:.8f}"
                        if key in METRIC_FIELDS
                        else row[key]
                    )
                    for key in metric_fields
                }
            }
            for row in metric_rows
        ],
    )
    write_csv(
        OUTPUT_DIRECTORY / "classification_reports.csv",
        [
            "model",
            "class_or_average",
            "precision",
            "recall",
            "f1_score",
            "support",
        ],
        classification_rows,
    )
    save_comparison_curves(evaluated, OUTPUT_DIRECTORY)
    save_metric_comparison_chart(metric_rows, OUTPUT_DIRECTORY)
    write_evaluation_report(
        metric_rows,
        class_counts,
        test_index_hash,
        source_hash_before,
        OUTPUT_DIRECTORY / "evaluation_report.md",
    )

    source_hash_after = sha256_file(SOURCE_PATH)
    model_hashes_after = {
        key: sha256_file(MODEL_DIRECTORY / filename)
        for key, filename, _ in MODEL_SPECS
    }
    if source_hash_after != source_hash_before:
        raise RuntimeError("Original CSV changed during model evaluation")
    if model_hashes_after != model_hashes_before:
        raise RuntimeError("A saved model changed during model evaluation")

    for key, filename, display_name in MODEL_SPECS:
        matrix_total = int(confusion_matrices[key].sum())
        result = next(row for row in metric_rows if row["model"] == display_name)
        print(
            "{}: accuracy={:.6f}, precision={:.6f}, recall={:.6f}, "
            "f1={:.6f}, roc_auc={:.6f}, average_precision={:.6f}, "
            "score_source={}, confusion_total={:,}".format(
                display_name,
                result["accuracy"],
                result["precision"],
                result["recall"],
                result["f1_score"],
                result["roc_auc"],
                result["average_precision"],
                result["score_method"],
                matrix_total,
            )
        )
    print(f"Test records: {len(test_features):,}; all models used the same test indices.")
    print(f"Original CSV SHA-256 unchanged: {source_hash_after}")
    print(f"Evaluation outputs: {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
