"""Load and use the selected duplicate-safe v2 Random Forest pipeline."""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import pickle
import unicodedata
import zipfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import streamlit as st


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "saved_models"
    / "duplicate_safe_v2"
    / "selected_model.joblib"
)
TRAINING_CONFIG_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_training"
    / "duplicate_safe_v2"
    / "training_configuration.json"
)
FEATURE_METADATA_PATH = (
    PROJECT_ROOT
    / "reports"
    / "splitting"
    / "duplicate_safe_v2"
    / "manifest.json"
)
MODEL_IDENTIFIER = "duplicate_safe_v2_random_forest"
EXPECTED_MODEL_FEATURES = (
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "previously_contacted",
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
)
DERIVED_INDICATOR = "previously_contacted"
EXTRA_VALUES_KEY = "__unmapped_csv_values__"
EXTRA_VALUES_COLUMN = "unmapped_extra_values"
PREDICTION_COLUMNS = (
    "source_row_number",
    "predicted_class",
    "prediction_label",
    "prediction_status",
    "validation_errors",
)
INTEGER_FIELDS = {"age", "campaign", "pdays", "previous"}
MAX_PREDICTION_BATCH_SIZE = 1000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_ROWS = 10_000
MAX_TECHNICAL_MAGNITUDE = 2**53 - 1
NUMERIC_LIMITS = {
    # Semantic bounds plus a shared technical cap, not business eligibility limits.
    "age": (0, 120),
    "campaign": (1, MAX_TECHNICAL_MAGNITUDE),
    "pdays": (0, 999),
    "previous": (0, MAX_TECHNICAL_MAGNITUDE),
    "emp.var.rate": (-MAX_TECHNICAL_MAGNITUDE, MAX_TECHNICAL_MAGNITUDE),
    "cons.price.idx": (0, MAX_TECHNICAL_MAGNITUDE),
    "cons.conf.idx": (-MAX_TECHNICAL_MAGNITUDE, MAX_TECHNICAL_MAGNITUDE),
    "euribor3m": (-MAX_TECHNICAL_MAGNITUDE, MAX_TECHNICAL_MAGNITUDE),
    "nr.employed": (0, MAX_TECHNICAL_MAGNITUDE),
}


def sanitize_csv_text_cell(value: Any) -> Any:
    """Escape formula-like text for CSV while preserving numeric values."""
    if not isinstance(value, str):
        return value
    first_content = 0
    while first_content < len(value):
        character = value[first_content]
        if character.isspace() or unicodedata.category(character) in {"Cc", "Cf"}:
            first_content += 1
        else:
            break
    if first_content < len(value) and value[first_content] in ("=", "+", "-", "@"):
        try:
            numeric = math.isfinite(float(value.strip()))
        except (OverflowError, ValueError):
            numeric = False
        if not numeric:
            return "'" + value
    return value


def sanitize_csv_rows(
    rows: list[dict[str, Any]],
    input_columns: set[str],
) -> list[dict[str, Any]]:
    """Return sanitized export rows without mutating source records."""
    return [
        {
            column: (
                sanitize_csv_text_cell(value)
                if column in input_columns
                else value
            )
            for column, value in row.items()
        }
        for row in rows
    ]


def get_limited_upload_content(uploaded_file: Any) -> bytes:
    """Check Streamlit's buffered upload size before making a getvalue copy."""
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        raise ValueError("CSV exceeds the 10 MiB upload limit")
    content = uploaded_file.getvalue()
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV exceeds the 10 MiB upload limit")
    return content


@dataclass(frozen=True)
class ModelSchema:
    feature_names: tuple[str, ...]
    numeric_fields: tuple[str, ...]
    binary_fields: tuple[str, ...]
    categorical_fields: tuple[str, ...]
    categories: dict[str, tuple[str, ...]]

    @property
    def required_upload_fields(self) -> tuple[str, ...]:
        return tuple(
            field
            for field in self.feature_names
            if field != DERIVED_INDICATOR
        )


@dataclass(frozen=True)
class PredictionResult:
    predicted_class: int
    predicted_label: str
    probability_class_0: float
    probability_class_1: float
    model_identifier: str


@dataclass
class BulkRecord:
    row_number: int
    original_values: dict[str, str]
    model_values: dict[str, Any] | None
    errors: list[str]
    extra_values: list[str]


@dataclass
class BulkPredictionResult:
    output_columns: list[str]
    output_rows: list[dict[str, str]]
    invalid_rows: list[dict[str, str]]
    predicted_yes: int
    predicted_no: int


def _load_pipeline_artifact(
    model_path: Path,
    training_config_path: Path,
    feature_metadata_path: Path,
) -> Any:
    if not model_path.is_file():
        raise FileNotFoundError("Selected v2 model artifact is unavailable")
    if not training_config_path.is_file() or not feature_metadata_path.is_file():
        raise FileNotFoundError("Selected v2 model metadata is unavailable")

    training_config = json.loads(training_config_path.read_text(encoding="utf-8"))
    feature_metadata = json.loads(feature_metadata_path.read_text(encoding="utf-8"))
    recorded_version = training_config.get("scikit_learn_version")
    if not recorded_version:
        raise ValueError("Training configuration has no scikit-learn version")
    if training_config.get("selected_model") != "random_forest":
        raise ValueError("Training configuration does not select Random Forest")
    if tuple(feature_metadata.get("model_feature_columns", ())) != EXPECTED_MODEL_FEATURES:
        raise ValueError("Feature metadata does not match the required 20-feature schema")

    import sklearn

    if sklearn.__version__ != recorded_version:
        raise ValueError(
            "Runtime scikit-learn version "
            f"{sklearn.__version__} does not match the artifact's recorded version "
            f"{recorded_version}"
        )

    import joblib
    from sklearn.pipeline import Pipeline

    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise ValueError("Selected artifact is not a scikit-learn pipeline")
    if not {"preprocessor", "classifier"}.issubset(model.named_steps):
        raise ValueError("Selected pipeline is missing preprocessing or classifier steps")
    classifier = model.named_steps["classifier"]
    if type(classifier).__name__ != "RandomForestClassifier":
        raise ValueError("Selected pipeline classifier is not RandomForestClassifier")
    if not callable(getattr(model, "predict", None)):
        raise ValueError("Selected pipeline does not expose predict()")
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Selected pipeline does not expose predict_proba()")
    if tuple(int(label) for label in model.classes_) != (0, 1):
        raise ValueError("Selected pipeline classes must be ordered as [0, 1]")

    schema = get_model_schema(model)
    if schema.feature_names != EXPECTED_MODEL_FEATURES:
        raise ValueError("Selected pipeline does not match the required 20-feature schema")
    return model


@st.cache_resource(show_spinner="Loading the selected v2 Random Forest pipeline...")
def _load_saved_pipeline() -> Any:
    return _load_pipeline_artifact(
        MODEL_PATH,
        TRAINING_CONFIG_PATH,
        FEATURE_METADATA_PATH,
    )


def get_model_schema(model: Any) -> ModelSchema:
    feature_names = tuple(str(field) for field in model.feature_names_in_)
    if feature_names != EXPECTED_MODEL_FEATURES:
        raise ValueError("Saved pipeline has an unexpected model input schema")

    preprocessor = model.named_steps["preprocessor"]
    transformers: dict[str, tuple[Any, tuple[str, ...]]] = {}
    ordered_columns: list[str] = []
    for name, transformer, columns in preprocessor.transformers_:
        selected = tuple(str(field) for field in columns)
        if name == "remainder":
            if selected:
                raise ValueError("Saved pipeline has unexpected remainder features")
            continue
        transformers[name] = (transformer, selected)
        ordered_columns.extend(selected)

    if ordered_columns != list(feature_names):
        raise ValueError("Saved pipeline feature selectors do not match its input schema")
    if "duration" in feature_names or "y" in feature_names:
        raise ValueError("Saved pipeline includes a leakage or target field")
    if not {"numeric", "binary", "categorical"}.issubset(transformers):
        raise ValueError("Saved pipeline is missing a required preprocessing branch")

    numeric_fields = transformers["numeric"][1]
    binary_fields = transformers["binary"][1]
    categorical_pipeline, categorical_fields = transformers["categorical"]
    if "pdays" not in numeric_fields or binary_fields != (DERIVED_INDICATOR,):
        raise ValueError("Saved pipeline has an unexpected pdays indicator contract")

    encoder = categorical_pipeline.named_steps.get("onehot")
    if encoder is None or len(encoder.categories_) != len(categorical_fields):
        raise ValueError("Saved pipeline has an invalid categorical encoder")
    if encoder.handle_unknown != "ignore":
        raise ValueError("Saved categorical encoder must ignore unseen categories")
    categories = {
        field: tuple(str(value) for value in options)
        for field, options in zip(categorical_fields, encoder.categories_)
    }

    if tuple(int(label) for label in model.classes_) != (0, 1):
        raise ValueError("Saved pipeline must expose classes [0, 1]")

    return ModelSchema(
        feature_names=feature_names,
        numeric_fields=numeric_fields,
        binary_fields=binary_fields,
        categorical_fields=categorical_fields,
        categories=categories,
    )


def load_model_for_page() -> tuple[Any | None, ModelSchema | None]:
    try:
        model = _load_saved_pipeline()
        return model, get_model_schema(model)
    except FileNotFoundError:
        st.error(
            "The selected v2 Random Forest or its metadata is unavailable. "
            "Restore the expected artifact and metadata before requesting predictions."
        )
    except (
        AttributeError,
        EOFError,
        ImportError,
        KeyError,
        OSError,
        pickle.UnpicklingError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
    ):
        LOGGER.exception("Could not load or validate the selected v2 Random Forest")
        st.error(
            "The selected v2 Random Forest could not be loaded or did not match "
            "its expected schema or runtime version. No fallback model was used."
        )
    return None, None


def validate_model_values(
    values: dict[str, Any],
    schema: ModelSchema,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    prepared: dict[str, Any] = {}

    for field in schema.numeric_fields:
        raw_value = values.get(field)
        if raw_value is None or (
            isinstance(raw_value, str) and not raw_value.strip()
        ):
            errors.append(f"{field} is required")
            continue
        try:
            exact_value = Decimal(str(raw_value).strip())
        except (InvalidOperation, TypeError, ValueError):
            errors.append(f"{field} must be numeric")
            continue
        if not exact_value.is_finite():
            errors.append(f"{field} must be a finite number")
            continue
        if field in INTEGER_FIELDS and exact_value != exact_value.to_integral_value():
            errors.append(f"{field} must be a whole number")
            continue
        try:
            numeric_value = float(exact_value)
        except OverflowError:
            errors.append(f"{field} must be a finite number")
            continue
        if not math.isfinite(numeric_value):
            errors.append(f"{field} must be a finite number")
            continue
        minimum, maximum = NUMERIC_LIMITS.get(
            field,
            (-MAX_TECHNICAL_MAGNITUDE, MAX_TECHNICAL_MAGNITUDE),
        )
        if minimum is not None and exact_value < Decimal(minimum):
            if field == "pdays":
                errors.append("pdays must be between 0 and 999 (999 means no prior contact)")
            else:
                errors.append(f"{field} must be at least {minimum}")
            continue
        if maximum is not None and exact_value > Decimal(maximum):
            if field == "pdays":
                errors.append("pdays must be between 0 and 999 (999 means no prior contact)")
            elif field == "age":
                errors.append("age must be between 0 and 120")
            else:
                errors.append(
                    f"{field} exceeds the technical input magnitude limit "
                    f"({MAX_TECHNICAL_MAGNITUDE:,})"
                )
            continue
        prepared[field] = (
            int(exact_value)
            if field in INTEGER_FIELDS
            else numeric_value
        )

    for field in schema.categorical_fields:
        raw_value = values.get(field)
        if raw_value is None or not isinstance(raw_value, str):
            errors.append(f"{field} is required")
            continue
        category = raw_value.strip()
        if not category:
            errors.append(f"{field} is required")
            continue
        # OneHotEncoder(handle_unknown="ignore") handles valid unseen categories.
        prepared[field] = category

    if "pdays" in prepared:
        prepared[DERIVED_INDICATOR] = int(prepared["pdays"] != 999)
        if prepared["pdays"] == 999:
            prepared["pdays"] = 0

    if errors:
        return None, errors

    missing_model_fields = [
        field for field in schema.feature_names if field not in prepared
    ]
    if missing_model_fields:
        return None, [
            "The saved model schema contains unsupported required fields: "
            + ", ".join(missing_model_fields)
        ]
    return {field: prepared[field] for field in schema.feature_names}, []


def predict_model_results(
    model: Any,
    model_rows: list[dict[str, Any]],
    schema: ModelSchema,
) -> list[PredictionResult]:
    """Return classes and class-ordered model probability estimates in batches."""
    if not model_rows:
        return []

    import pandas as pd

    classes = tuple(int(label) for label in model.classes_)
    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError("The saved pipeline must expose classes 0 and 1")
    results: list[PredictionResult] = []
    for start in range(0, len(model_rows), MAX_PREDICTION_BATCH_SIZE):
        batch_rows = model_rows[start : start + MAX_PREDICTION_BATCH_SIZE]
        frame = pd.DataFrame(batch_rows, columns=schema.feature_names)
        if tuple(frame.columns) != schema.feature_names:
            raise ValueError("Prediction input columns do not match the saved pipeline")
        predictions = model.predict(frame)
        probabilities = model.predict_proba(frame)
        if len(predictions) != len(batch_rows) or probabilities.shape != (
            len(batch_rows),
            len(classes),
        ):
            raise ValueError("The saved pipeline returned incomplete prediction results")

        for predicted_value, probability_row in zip(predictions, probabilities):
            predicted_class = int(predicted_value)
            if predicted_class not in classes:
                raise ValueError("The saved pipeline returned an unexpected class")
            probability_by_class = {
                class_label: float(probability_row[index])
                for index, class_label in enumerate(classes)
            }
            probability_0 = probability_by_class[0]
            probability_1 = probability_by_class[1]
            if (
                not math.isfinite(probability_0)
                or not math.isfinite(probability_1)
                or not 0 <= probability_0 <= 1
                or not 0 <= probability_1 <= 1
                or not math.isclose(
                    probability_0 + probability_1,
                    1.0,
                    rel_tol=1e-6,
                    abs_tol=1e-6,
                )
            ):
                raise ValueError("The saved pipeline returned invalid probability estimates")
            results.append(
                PredictionResult(
                    predicted_class=predicted_class,
                    predicted_label="yes" if predicted_class == 1 else "no",
                    probability_class_0=probability_0,
                    probability_class_1=probability_1,
                    model_identifier=MODEL_IDENTIFIER,
                )
            )
    return results


def predict_model_rows(
    model: Any,
    model_rows: list[dict[str, Any]],
    schema: ModelSchema,
) -> list[int]:
    """Backward-compatible class-only wrapper used by the existing pages."""
    return [
        result.predicted_class
        for result in predict_model_results(model, model_rows, schema)
    ]


def _parse_bulk_records(
    content: bytes,
    schema: ModelSchema,
) -> tuple[list[str], list[BulkRecord]]:
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV exceeds the 10 MiB upload limit")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must use UTF-8 or UTF-8 with a BOM") from exc

    reader = csv.DictReader(
        io.StringIO(decoded, newline=""),
        restkey=EXTRA_VALUES_KEY,
        restval=None,
        strict=True,
    )
    headers = reader.fieldnames
    if not headers:
        raise ValueError("CSV must include a header row and at least one data row")
    if any(not header or not header.strip() for header in headers):
        raise ValueError("CSV contains a blank column name")
    duplicates = sorted({header for header in headers if headers.count(header) > 1})
    if duplicates:
        raise ValueError("CSV contains duplicate columns: " + ", ".join(duplicates))
    reserved = set(headers) & (
        set(PREDICTION_COLUMNS) | {EXTRA_VALUES_COLUMN, EXTRA_VALUES_KEY}
    )
    if reserved:
        raise ValueError(
            "Rename output-reserved columns before uploading: "
            + ", ".join(sorted(reserved))
        )

    missing_columns = [
        field for field in schema.required_upload_fields if field not in headers
    ]
    if missing_columns:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(missing_columns)
        )

    records: list[BulkRecord] = []
    has_extra_values = False
    try:
        for row_number, row in enumerate(reader, start=1):
            if row_number > MAX_UPLOAD_ROWS:
                raise ValueError("CSV exceeds the 10,000 data-row limit")
            if row is None:
                continue
            extra_values = row.pop(EXTRA_VALUES_KEY, None) or []
            if extra_values:
                has_extra_values = True
            short_fields = [field for field in headers if row.get(field) is None]
            original_values = {
                field: "" if row.get(field) is None else str(row[field])
                for field in headers
            }
            model_values, errors = validate_model_values(original_values, schema)
            if short_fields:
                errors.insert(
                    0,
                    "row has fewer cells than its header for: "
                    + ", ".join(short_fields),
                )
                model_values = None
            if extra_values:
                errors.insert(
                    0,
                    f"row has {len(extra_values)} extra cell(s) beyond its header",
                )
                model_values = None
            records.append(
                BulkRecord(
                    row_number=row_number,
                    original_values=original_values,
                    model_values=model_values,
                    errors=errors,
                    extra_values=[str(value) for value in extra_values],
                )
            )
    except csv.Error as exc:
        raise ValueError(
            f"CSV structure is malformed near physical line {reader.line_num}"
        ) from exc

    if not records:
        raise ValueError("CSV contains no data rows")
    if has_extra_values and EXTRA_VALUES_COLUMN in headers:
        raise ValueError(
            f"Rename the input column `{EXTRA_VALUES_COLUMN}` to preserve extra cells"
        )
    return list(headers), records


def predict_bulk_csv(
    content: bytes,
    model: Any,
    schema: ModelSchema,
) -> BulkPredictionResult:
    headers, records = _parse_bulk_records(content, schema)
    valid_records = [record for record in records if record.model_values is not None]
    model_rows = [
        record.model_values
        for record in valid_records
        if record.model_values is not None
    ]
    predictions = predict_model_results(model, model_rows, schema)
    if len(predictions) != len(valid_records):
        raise RuntimeError("The saved pipeline returned an incomplete prediction batch")

    output_columns = list(headers)
    if any(record.extra_values for record in records):
        output_columns.append(EXTRA_VALUES_COLUMN)
    output_columns.extend(PREDICTION_COLUMNS)
    output_rows: list[dict[str, str]] = []
    invalid_rows: list[dict[str, str]] = []
    yes_count = 0
    no_count = 0
    predictions_by_row = {
        record.row_number: prediction
        for record, prediction in zip(valid_records, predictions)
    }

    for record in records:
        prediction = predictions_by_row.get(record.row_number)
        output_row = dict(record.original_values)
        if EXTRA_VALUES_COLUMN in output_columns:
            output_row[EXTRA_VALUES_COLUMN] = json.dumps(
                record.extra_values,
                ensure_ascii=False,
            )
        output_row["source_row_number"] = str(record.row_number)
        output_row["predicted_class"] = ""
        output_row["prediction_label"] = ""
        output_row["validation_errors"] = "; ".join(record.errors)
        if record.errors or prediction is None:
            output_row["prediction_status"] = "Invalid"
            invalid_rows.append(
                {
                    "source_row_number": str(record.row_number),
                    "validation_errors": output_row["validation_errors"],
                }
            )
        else:
            yes_count += int(prediction.predicted_class == 1)
            no_count += int(prediction.predicted_class == 0)
            output_row["predicted_class"] = prediction.predicted_label
            output_row["prediction_label"] = (
                "Likely to Subscribe (yes)"
                if prediction.predicted_class == 1
                else "Unlikely to Subscribe (no)"
            )
            output_row["prediction_status"] = "Predicted"
        output_rows.append(output_row)

    if len(output_rows) != len(records):
        raise RuntimeError("Bulk prediction did not preserve every input row")
    return BulkPredictionResult(
        output_columns=output_columns,
        output_rows=output_rows,
        invalid_rows=invalid_rows,
        predicted_yes=yes_count,
        predicted_no=no_count,
    )
