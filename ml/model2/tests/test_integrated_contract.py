"""Integrated Model 2 form validation, artifact, and cache checks."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from utils import integrated_pages as pages


class IntegratedModel2ContractTests(unittest.TestCase):
    def setUp(self):
        self.values = {feature: 4 for feature in pages.M2_FEATURES}
        pages._load_m2.clear()

    def tearDown(self):
        pages._load_m2.clear()

    def test_valid_prediction_is_from_saved_pipeline_and_finite(self):
        score = pages._predict_m2(self.values)
        self.assertTrue(np.isfinite(score))

    def test_missing_nonfinite_and_out_of_range_inputs_are_rejected_before_load(self):
        with patch.object(pages, "_get_m2", side_effect=AssertionError("must not load model")):
            missing = dict(self.values)
            missing[pages.M2_FEATURES[0]] = None
            with self.assertRaisesRegex(ValueError, "required responses"):
                pages._predict_m2(missing)
            for value in (0, 8, np.nan, np.inf, 4.5, "invalid"):
                invalid = dict(self.values)
                invalid[pages.M2_FEATURES[0]] = value
                with self.subTest(value=value), self.assertRaises(ValueError):
                    pages._predict_m2(invalid)

    def test_nonfinite_estimator_output_is_rejected(self):
        class NonFiniteModel:
            def predict(self, frame):
                return np.array([np.nan])

        with patch.object(pages, "_get_m2", return_value=(NonFiniteModel(), {})):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                pages._predict_m2(self.values)

    def test_missing_artifact_or_metadata_is_actionable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "ml/model2/artifacts"
            artifacts.mkdir(parents=True)
            with patch.object(pages, "PROJECT_ROOT", root):
                with self.assertRaisesRegex(FileNotFoundError, "intention_pipeline.joblib"):
                    pages._get_m2()
                shutil.copyfile(
                    Path(__file__).resolve().parents[1] / "artifacts/model_metadata.json",
                    artifacts / "model_metadata.json",
                )
                with self.assertRaisesRegex(FileNotFoundError, "intention_pipeline.joblib"):
                    pages._get_m2()
                (artifacts / "model_metadata.json").unlink()
                (artifacts / "intention_pipeline.joblib").write_bytes(b"present")
                with self.assertRaisesRegex(FileNotFoundError, "model_metadata.json"):
                    pages._get_m2()

    def test_metadata_content_change_invalidates_cached_pipeline(self):
        source = Path(__file__).resolve().parents[1] / "artifacts"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "ml/model2/artifacts"
            artifacts.mkdir(parents=True)
            shutil.copyfile(source / "intention_pipeline.joblib", artifacts / "intention_pipeline.joblib")
            metadata_path = artifacts / "model_metadata.json"
            shutil.copyfile(source / "model_metadata.json", metadata_path)
            with patch.object(pages, "PROJECT_ROOT", root):
                model, _ = pages._get_m2()
                self.assertEqual(type(model.named_steps["model"]).__name__, "Lasso")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata["model_name"] = "Ridge"
                metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "metadata"):
                    pages._get_m2()


if __name__ == "__main__":
    unittest.main()
