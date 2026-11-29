from __future__ import annotations

import csv
import io
import json
import math
import tempfile
import unittest
import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from utils import prediction


def valid_values(**overrides):
    values = {
        "age": 42,
        "campaign": 1,
        "pdays": 999,
        "previous": 0,
        "emp.var.rate": -1.8,
        "cons.price.idx": 92.893,
        "cons.conf.idx": -46.2,
        "euribor3m": 1.313,
        "nr.employed": 5099.1,
        "job": "admin.",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "nov",
        "day_of_week": "mon",
        "poutcome": "nonexistent",
    }
    values.update(overrides)
    return values


class PredictionBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = prediction._load_pipeline_artifact(
            prediction.MODEL_PATH,
            prediction.TRAINING_CONFIG_PATH,
            prediction.FEATURE_METADATA_PATH,
        )
        cls.schema = prediction.get_model_schema(cls.model)

    @classmethod
    def tearDownClass(cls):
        prediction._load_saved_pipeline.clear()

    def test_selected_artifact_and_exact_schema(self):
        model, schema = self.model, self.schema
        self.assertEqual(type(model.named_steps["classifier"]).__name__, "RandomForestClassifier")
        self.assertEqual(tuple(model.classes_), (0, 1))
        self.assertTrue(callable(model.predict))
        self.assertTrue(callable(model.predict_proba))
        self.assertEqual(schema.feature_names, prediction.EXPECTED_MODEL_FEATURES)
        self.assertEqual(len(schema.feature_names), 20)
        self.assertEqual(len(schema.required_upload_fields), 19)
        self.assertNotIn("duration", schema.feature_names)
        self.assertNotIn("y", schema.feature_names)

    def test_cached_loader_returns_the_selected_pipeline(self):
        prediction._load_saved_pipeline.clear()
        first = prediction._load_saved_pipeline()
        second = prediction._load_saved_pipeline()
        self.assertIs(first, second)
        self.assertEqual(
            type(first.named_steps["classifier"]).__name__,
            "RandomForestClassifier",
        )

    def test_pdays_normalization_and_derived_indicator(self):
        for pdays, normalized_pdays, contacted in [(999, 0, 0), (5, 5, 1), (0, 0, 1)]:
            with self.subTest(pdays=pdays):
                prepared, errors = prediction.validate_model_values(
                    valid_values(pdays=pdays), self.schema
                )
                self.assertEqual(errors, [])
                self.assertEqual(prepared["pdays"], normalized_pdays)
                self.assertEqual(prepared["previously_contacted"], contacted)

    def test_unknown_category_is_trimmed_and_accepted(self):
        prepared, errors = prediction.validate_model_values(
            valid_values(job="  category_not_seen_at_training  "), self.schema
        )
        self.assertEqual(errors, [])
        self.assertEqual(prepared["job"], "category_not_seen_at_training")
        self.assertNotIn(prepared["job"], self.schema.categories["job"])

    def test_extreme_finite_values_are_rejected_by_field_guardrails(self):
        for field in (
            "age", "campaign", "pdays", "previous", "emp.var.rate",
            "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
        ):
            with self.subTest(field=field):
                prepared, errors = prediction.validate_model_values(
                    valid_values(**{field: "1e308"}), self.schema
                )
                self.assertIsNone(prepared)
                self.assertTrue(any(field in error for error in errors))

    def test_empty_categories_and_invalid_numeric_values_are_rejected(self):
        invalid_cases = [
            ("job", "   ", "job is required"),
            ("age", "not-a-number", "age must be numeric"),
            ("age", "NaN", "age must be a finite number"),
            ("euribor3m", "inf", "euribor3m must be a finite number"),
            ("euribor3m", "-inf", "euribor3m must be a finite number"),
            ("campaign", 0, "campaign must be at least 1"),
            ("campaign", "9007199254740990.5", "campaign must be a whole number"),
            ("previous", -1, "previous must be at least 0"),
            ("cons.price.idx", -1, "cons.price.idx must be at least 0"),
            ("pdays", 1000, "pdays must be between 0 and 999"),
        ]
        for field, value, expected_error in invalid_cases:
            with self.subTest(field=field, value=value):
                prepared, errors = prediction.validate_model_values(
                    valid_values(**{field: value}), self.schema
                )
                self.assertIsNone(prepared)
                self.assertTrue(any(expected_error in error for error in errors))

    def test_finite_negative_euribor_is_accepted(self):
        prepared, errors = prediction.validate_model_values(
            valid_values(euribor3m=-0.25), self.schema
        )
        self.assertEqual(errors, [])
        self.assertEqual(prepared["euribor3m"], -0.25)

    def test_individual_prediction_returns_probability_estimates(self):
        prepared, errors = prediction.validate_model_values(
            valid_values(), self.schema
        )
        self.assertEqual(errors, [])
        result = prediction.predict_model_results(self.model, [prepared], self.schema)[0]
        self.assertIn(result.predicted_class, (0, 1))
        self.assertEqual(
            result.predicted_label,
            "yes" if result.predicted_class == 1 else "no",
        )
        self.assertTrue(0 <= result.probability_class_0 <= 1)
        self.assertTrue(0 <= result.probability_class_1 <= 1)
        self.assertTrue(
            math.isclose(
                result.probability_class_0 + result.probability_class_1,
                1.0,
                abs_tol=1e-6,
            )
        )
        self.assertEqual(result.model_identifier, "duplicate_safe_v2_random_forest")
        self.assertEqual(
            prediction.predict_model_rows(self.model, [prepared], self.schema),
            [result.predicted_class],
        )

    def test_probability_mapping_uses_actual_class_order(self):
        schema = self.schema

        class ReversedClassModel:
            classes_ = np.array([1, 0])

            def predict(self, frame):
                return np.array([1] * len(frame))

            def predict_proba(self, frame):
                return np.tile(np.array([[0.8, 0.2]]), (len(frame), 1))

        prepared, errors = prediction.validate_model_values(valid_values(), schema)
        self.assertEqual(errors, [])
        result = prediction.predict_model_results(
            ReversedClassModel(), [prepared], schema
        )[0]
        self.assertAlmostEqual(result.probability_class_1, 0.8)
        self.assertAlmostEqual(result.probability_class_0, 0.2)

    def test_bulk_prediction_preserves_extra_fields_and_invalid_rows(self):
        schema = self.schema
        fields = [
            *schema.required_upload_fields,
            "previously_contacted",
            "duration",
            "y",
            "extra_note",
        ]
        good = valid_values(job=" unseen-category ")
        good.update(
            previously_contacted="1",
            duration="123",
            y="yes",
            extra_note="preserved",
        )
        bad = valid_values(age="bad")
        bad.update(
            previously_contacted="0",
            duration="456",
            y="no",
            extra_note="also-preserved",
        )
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows([good, bad])

        result = prediction.predict_bulk_csv(
            buffer.getvalue().encode("utf-8"), self.model, schema
        )
        self.assertEqual(result.predicted_yes + result.predicted_no, 1)
        self.assertEqual(len(result.invalid_rows), 1)
        self.assertEqual(result.output_rows[0]["prediction_status"], "Predicted")
        self.assertEqual(result.output_rows[0]["duration"], "123")
        self.assertEqual(result.output_rows[0]["y"], "yes")
        self.assertEqual(result.output_rows[0]["previously_contacted"], "1")
        self.assertEqual(result.output_rows[0]["extra_note"], "preserved")
        self.assertEqual(result.output_rows[1]["prediction_status"], "Invalid")
        self.assertEqual(result.output_rows[1]["predicted_class"], "")

    def test_bulk_multiple_valid_rows_match_individual_predictions(self):
        fields = list(self.schema.required_upload_fields)
        source_rows = [valid_values(age=31, campaign=1), valid_values(age=58, campaign=3)]
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(source_rows)

        bulk = prediction.predict_bulk_csv(buffer.getvalue().encode("utf-8"), self.model, self.schema)
        expected = []
        for values in source_rows:
            prepared, errors = prediction.validate_model_values(values, self.schema)
            self.assertEqual(errors, [])
            expected.append(prediction.predict_model_results(self.model, [prepared], self.schema)[0].predicted_class)
        actual = [1 if row["predicted_class"] == "yes" else 0 for row in bulk.output_rows]
        self.assertEqual(actual, expected)
        self.assertEqual(bulk.predicted_yes + bulk.predicted_no, 2)
        self.assertEqual(len(bulk.output_rows), 2)

    def test_bulk_missing_columns_empty_file_and_header_only_csv_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            prediction.predict_bulk_csv(b"age\n45\n", self.model, self.schema)
        with self.assertRaisesRegex(ValueError, "header row"):
            prediction.predict_bulk_csv(b"", self.model, self.schema)
        header_only = ",".join(self.schema.required_upload_fields).encode("utf-8")
        with self.assertRaisesRegex(ValueError, "no data rows"):
            prediction.predict_bulk_csv(header_only, self.model, self.schema)

    def test_bulk_limits_and_csv_formula_sanitization(self):
        with self.assertRaisesRegex(ValueError, "10 MiB"):
            prediction.predict_bulk_csv(
                b"x" * (prediction.MAX_UPLOAD_BYTES + 1), self.model, self.schema
            )

        headers = list(self.schema.required_upload_fields)
        row = valid_values()
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=headers)
        writer.writeheader()
        for _ in range(prediction.MAX_UPLOAD_ROWS + 1):
            writer.writerow(row)
        with self.assertRaisesRegex(ValueError, "10,000 data-row"):
            prediction.predict_bulk_csv(
                buffer.getvalue().encode("utf-8"), self.model, self.schema
            )

        fields = [*self.schema.required_upload_fields, "padding"]
        base = io.StringIO(newline="")
        writer = csv.DictWriter(base, fieldnames=fields)
        writer.writeheader()
        for _ in range(100):
            writer.writerow({**valid_values(), "padding": ""})
        padding = prediction.MAX_UPLOAD_BYTES - len(base.getvalue().encode("utf-8"))
        exact_limit = io.StringIO(newline="")
        writer = csv.DictWriter(exact_limit, fieldnames=fields)
        writer.writeheader()
        per_row, remainder = divmod(padding, 100)
        for index in range(100):
            writer.writerow({
                **valid_values(),
                "padding": "x" * (per_row + (1 if index < remainder else 0)),
            })
        exact_content = exact_limit.getvalue().encode("utf-8")
        self.assertEqual(len(exact_content), prediction.MAX_UPLOAD_BYTES)
        _, exact_records = prediction._parse_bulk_records(exact_content, self.schema)
        self.assertEqual(len(exact_records), 100)

        class UploadStub:
            def __init__(self, size, content):
                self.size = size
                self.content = content
                self.getvalue_called = False

            def getvalue(self):
                self.getvalue_called = True
                return self.content

        too_large = UploadStub(prediction.MAX_UPLOAD_BYTES + 1, b"must not be read")
        with self.assertRaisesRegex(ValueError, "10 MiB"):
            prediction.get_limited_upload_content(too_large)
        self.assertFalse(too_large.getvalue_called)
        at_limit = UploadStub(len(exact_content), exact_content)
        self.assertEqual(prediction.get_limited_upload_content(at_limit), exact_content)
        self.assertTrue(at_limit.getvalue_called)

        row_buffer = io.StringIO(newline="")
        row_writer = csv.DictWriter(row_buffer, fieldnames=self.schema.required_upload_fields)
        row_writer.writeheader()
        for _ in range(prediction.MAX_UPLOAD_ROWS):
            row_writer.writerow(valid_values())
        _, max_records = prediction._parse_bulk_records(
            row_buffer.getvalue().encode("utf-8"), self.schema
        )
        self.assertEqual(len(max_records), prediction.MAX_UPLOAD_ROWS)

    def test_csv_sanitization_handles_prefixes_and_preserves_typed_values(self):
        formula_values = (
            "=1+1",
            "+SUM(A1:A2)",
            "-CMD(...) ",
            "@SUM(A1:A2)",
            "  =1+1",
            "\t=1+1",
            "\n=1+1",
            "\r=1+1",
            "\x00=1+1",
        )
        for value in formula_values:
            with self.subTest(value=repr(value)):
                self.assertEqual(
                    prediction.sanitize_csv_text_cell(value),
                    "'" + value,
                )
        self.assertEqual(prediction.sanitize_csv_text_cell("-12.5"), "-12.5")
        self.assertEqual(prediction.sanitize_csv_text_cell("ordinary text"), "ordinary text")

        frame = pd.DataFrame({
            "amount": [-12.5],
            "count": [7],
            "customer_note": ["\t=1+1"],
            "prediction_label": ["Likely to Subscribe (yes)"],
            "predicted_class": ["yes"],
        })
        source_rows = frame.to_dict(orient="records")
        source_copy = copy.deepcopy(source_rows)
        output_rows = prediction.sanitize_csv_rows(
            source_rows,
            {"amount", "count", "customer_note"},
        )
        self.assertEqual(source_rows, source_copy)
        self.assertEqual(output_rows[0]["amount"], -12.5)
        self.assertIsInstance(output_rows[0]["amount"], float)
        self.assertEqual(output_rows[0]["count"], 7)
        self.assertIsInstance(output_rows[0]["count"], int)
        self.assertEqual(output_rows[0]["customer_note"], "'\t=1+1")
        self.assertEqual(output_rows[0]["prediction_label"], "Likely to Subscribe (yes)")
        self.assertEqual(output_rows[0]["predicted_class"], "yes")

        csv_buffer = io.StringIO(newline="")
        writer = csv.DictWriter(csv_buffer, fieldnames=frame.columns)
        writer.writeheader()
        writer.writerows(output_rows)
        exported = next(csv.DictReader(io.StringIO(csv_buffer.getvalue(), newline="")))
        self.assertEqual(exported["customer_note"], "'\t=1+1")
        self.assertEqual(exported["amount"], "-12.5")
        self.assertEqual(exported["count"], "7")
        self.assertEqual(exported["prediction_label"], "Likely to Subscribe (yes)")
        self.assertEqual(exported["predicted_class"], "yes")

    def test_missing_and_invalid_artifact_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            config_path = temp / "training_configuration.json"
            feature_path = temp / "manifest.json"
            config_path.write_text(
                json.dumps(
                    {
                        "scikit_learn_version": "1.9.1",
                        "selected_model": "random_forest",
                    }
                ),
                encoding="utf-8",
            )
            feature_path.write_text(
                json.dumps(
                    {"model_feature_columns": list(prediction.EXPECTED_MODEL_FEATURES)}
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(FileNotFoundError, "artifact is unavailable"):
                prediction._load_pipeline_artifact(
                    temp / "missing.joblib", config_path, feature_path
                )

            invalid_artifact = temp / "invalid.joblib"
            invalid_artifact.write_text("not a serialized model", encoding="utf-8")
            with self.assertRaises(KeyError):
                prediction._load_pipeline_artifact(
                    invalid_artifact, config_path, feature_path
                )

    def test_load_error_is_visible_and_does_not_fall_back(self):
        messages = []

        def fail_load():
            raise FileNotFoundError("missing v2 artifact")

        with patch.object(prediction, "_load_saved_pipeline", fail_load), patch.object(
            prediction.st, "error", messages.append
        ):
            model, schema = prediction.load_model_for_page()
        self.assertIsNone(model)
        self.assertIsNone(schema)
        self.assertTrue(messages)
        self.assertIn("selected v2 Random Forest", messages[0])

    def test_runtime_version_mismatch_is_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            artifact = temp / "present.joblib"
            artifact.write_text("should not be loaded", encoding="utf-8")
            config = temp / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "scikit_learn_version": "0.0.0",
                        "selected_model": "random_forest",
                    }
                ),
                encoding="utf-8",
            )
            metadata = temp / "manifest.json"
            metadata.write_text(
                json.dumps(
                    {"model_feature_columns": list(prediction.EXPECTED_MODEL_FEATURES)}
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                prediction._load_pipeline_artifact(artifact, config, metadata)


if __name__ == "__main__":
    unittest.main()
