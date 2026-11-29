"""Cached dashboard artifact reads must reflect changed on-disk contents."""

import tempfile
import unittest
import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch

from utils import dashboard
from utils import integrated_pages

PREPROCESSING_SPEC = importlib.util.spec_from_file_location(
    "preprocessing_page_for_cache_test",
    Path(__file__).resolve().parents[1] / "pages/3_Preprocessing.py",
)
PREPROCESSING_PAGE = importlib.util.module_from_spec(PREPROCESSING_SPEC)
PREPROCESSING_SPEC.loader.exec_module(PREPROCESSING_PAGE)


class DashboardCacheFreshnessTests(unittest.TestCase):
    def test_cached_file_readers_invalidate_when_contents_change(self):
        for cached_reader in (dashboard._read_csv, dashboard._read_text, dashboard._read_json, dashboard._read_image):
            cached_reader.clear()
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with patch.object(dashboard, "PROJECT_ROOT", root):
                    (root / "table.csv").write_text("value\n111\n", encoding="utf-8")
                    first = dashboard.load_csv("table.csv", "test CSV")
                    (root / "table.csv").write_text("value\n222\n", encoding="utf-8")
                    second = dashboard.load_csv("table.csv", "test CSV")
                    self.assertEqual(first.rows[0]["value"], "111")
                    self.assertEqual(second.rows[0]["value"], "222")

                    text_path = root / "note.txt"
                    text_path.write_text("alpha", encoding="utf-8")
                    first_text = dashboard._read_text("note.txt", dashboard._artifact_digest("note.txt"))
                    text_path.write_text("bravo", encoding="utf-8")
                    second_text = dashboard._read_text("note.txt", dashboard._artifact_digest("note.txt"))
                    self.assertEqual((first_text, second_text), ("alpha", "bravo"))

                    json_path = root / "state.json"
                    json_path.write_text('{"v":1}', encoding="utf-8")
                    first_json = dashboard._read_json("state.json", dashboard._artifact_digest("state.json"))
                    json_path.write_text('{"v":2}', encoding="utf-8")
                    second_json = dashboard._read_json("state.json", dashboard._artifact_digest("state.json"))
                    self.assertEqual((first_json["v"], second_json["v"]), (1, 2))

                    image_path = root / "chart.png"
                    image_path.write_bytes(b"first image")
                    first_image = dashboard._read_image("chart.png", dashboard._artifact_digest("chart.png"))
                    image_path.write_bytes(b"other image")
                    second_image = dashboard._read_image("chart.png", dashboard._artifact_digest("chart.png"))
                    self.assertEqual((first_image, second_image), (b"first image", b"other image"))

                    preview_path = root / "preview.csv"
                    preview_path.write_text("value\n111\n", encoding="utf-8")
                    with patch.object(PREPROCESSING_PAGE, "PROJECT_ROOT", root):
                        first_preview = PREPROCESSING_PAGE._read_dataset_preview(
                            "preview.csv", hashlib.sha256(preview_path.read_bytes()).hexdigest(), limit=2
                        )
                        preview_path.write_text("value\n222\n", encoding="utf-8")
                        second_preview = PREPROCESSING_PAGE._read_dataset_preview(
                            "preview.csv", hashlib.sha256(preview_path.read_bytes()).hexdigest(), limit=2
                        )
                    self.assertEqual(first_preview["rows"][0]["value"], "111")
                    self.assertEqual(second_preview["rows"][0]["value"], "222")
        finally:
            for cached_reader in (dashboard._read_csv, dashboard._read_text, dashboard._read_json, dashboard._read_image):
                cached_reader.clear()
            PREPROCESSING_PAGE._read_dataset_preview.clear()

    def test_model1_cached_resource_is_invalidated_when_artifact_signature_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "selected.joblib"
            config = root / "training.json"
            features = root / "features.json"
            model.write_bytes(b"original")
            config.write_text("{}", encoding="utf-8")
            features.write_text("{}", encoding="utf-8")
            old_signature = integrated_pages._M1_CACHE_SIGNATURE
            try:
                integrated_pages._M1_CACHE_SIGNATURE = None
                with (
                    patch.object(integrated_pages.prediction_service, "MODEL_PATH", model),
                    patch.object(integrated_pages.prediction_service, "TRAINING_CONFIG_PATH", config),
                    patch.object(integrated_pages.prediction_service, "FEATURE_METADATA_PATH", features),
                    patch.object(integrated_pages, "PROJECT_ROOT", root),
                    patch.object(integrated_pages.prediction_service._load_saved_pipeline, "clear") as clear_cache,
                ):
                    self.assertTrue(integrated_pages.ensure_model1_cache_current())
                    self.assertEqual(clear_cache.call_count, 1)
                    integrated_pages.ensure_model1_cache_current()
                    self.assertEqual(clear_cache.call_count, 1)
                    model.write_bytes(b"replacement with a different length")
                    self.assertTrue(integrated_pages.ensure_model1_cache_current())
                    self.assertEqual(clear_cache.call_count, 2)
                    messages = []
                    features.unlink()
                    with patch.object(integrated_pages.st, "error", messages.append):
                        self.assertFalse(integrated_pages.ensure_model1_cache_current())
                    self.assertTrue(messages)
                    self.assertIn("features.json", messages[0])
                    self.assertEqual(clear_cache.call_count, 3)
            finally:
                integrated_pages._M1_CACHE_SIGNATURE = old_signature


if __name__ == "__main__":
    unittest.main()
