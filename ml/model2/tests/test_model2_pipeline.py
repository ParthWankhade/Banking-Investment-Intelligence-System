"""Model 2 artifact contract checks; kept separate from Model 1 tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "ml/model2/artifacts"
METADATA = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
FEATURES = METADATA["features"]
PIPELINE = joblib.load(ARTIFACTS / "intention_pipeline.joblib")


def sample(rows: int = 1) -> pd.DataFrame:
    return pd.DataFrame(np.full((rows, len(FEATURES)), 5, dtype=np.int64), columns=FEATURES)


class Model2PipelineTests(unittest.TestCase):
    def test_saved_pipeline_contains_preprocessor_and_lasso(self):
        self.assertEqual(METADATA["model_name"], "Lasso")
        self.assertEqual(list(PIPELINE.named_steps), ["imputer", "scale", "model"])
        self.assertEqual(PIPELINE.feature_names_in_.tolist(), FEATURES)
        self.assertEqual(type(PIPELINE.named_steps["model"]).__name__, "Lasso")

    def test_single_and_batch_predictions_are_finite_and_scale_reasonable(self):
        extremes = pd.DataFrame(
            [np.ones(len(FEATURES), dtype=np.int64), np.full(len(FEATURES), 7, dtype=np.int64)],
            columns=FEATURES,
        )
        for data in (sample(1), sample(4), sample(2).assign(**{FEATURES[0]: [1, 7]}), extremes):
            output = PIPELINE.predict(data)
            self.assertEqual(len(output), len(data))
            self.assertTrue(np.isfinite(output).all())
            self.assertTrue(((output >= 1) & (output <= 7)).all())

    def test_wrong_feature_order_is_rejected(self):
        data = sample(1)[list(reversed(FEATURES))]
        with self.assertRaises(ValueError):
            PIPELINE.predict(data)

    def test_missing_feature_column_is_rejected(self):
        data = sample(1).drop(columns=[FEATURES[0]])
        with self.assertRaises(ValueError):
            PIPELINE.predict(data)

    def test_invalid_text_input_is_rejected(self):
        data = sample(1).astype(object)
        data.loc[0, FEATURES[0]] = "not-a-number"
        with self.assertRaises((ValueError, TypeError)):
            PIPELINE.predict(data)

    def test_missing_cell_uses_documented_imputer_and_returns_finite_value(self):
        data = sample(1).astype(float)
        data.loc[0, FEATURES[0]] = np.nan
        output = PIPELINE.predict(data)
        self.assertTrue(np.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
