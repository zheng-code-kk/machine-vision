"""Tests for exporting and evaluating annotated candidate images."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from core.project_paths import MODEL_PATH, ROOT_DIR
from evaluation.evaluate_val import evaluate_5_groups
from preprocessing.prepare_candidates import load_preferences, prepare_candidates


class PreferencesTest(unittest.TestCase):
    def test_testa_exports_the_gt_photo_under_the_same_rules_as_other_candidates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "testA"
            group = source / "A01"
            group.mkdir(parents=True)
            Image.new("RGB", (320, 200), (110, 110, 110)).save(group / "GT.jpg")
            Image.new("RGB", (350, 350), (200, 200, 200)).save(group / "01.png")

            output = root / "prepared"
            prepare_candidates(source, None, output)
            names = list((output / "groups" / "A01").glob("img_*.jpg"))
            self.assertEqual(len(names), 2)
            winner = load_preferences(output / "preferences.csv")["A01"]
            for path in names:
                with Image.open(path) as image:
                    self.assertLess(abs(image.width * image.height - 192**2), 200)
                    self.assertEqual(image.getpixel((0, 0))[0], 110 if path.name == winner else 200)

    def test_export_excludes_legacy_copy_and_preserves_the_selected_original(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "originals"
            group = source / "A01"
            group.mkdir(parents=True)
            for filename, level in [("01.png", 30), ("02.png", 220), ("GT.JPG", 100)]:
                Image.new("RGB", (16, 16), (level, level, level)).save(group / filename)
            preferences = root / "original-preferences.csv"
            preferences.write_text("group_id,preferred_image\nA01,02.png\n")

            output = root / "prepared"
            prepare_candidates(source, preferences, output)
            candidates = output / "groups" / "A01"
            self.assertEqual(len(list(candidates.iterdir())), 2)
            winner = load_preferences(output / "preferences.csv")["A01"]
            with Image.open(candidates / winner) as image:
                self.assertEqual(image.getpixel((0, 0)), (220, 220, 220))

            preferences.write_text("group_id,preferred_image\nA01,GT.JPG\n")
            with self.assertRaisesRegex(ValueError, "选中图.*不在候选图"):
                prepare_candidates(source, preferences, root / "another-output" / "prepared")
            self.assertFalse((root / "another-output").exists())

    def test_validation_uses_scene_adaptive_unless_model_is_explicit(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            group = data / "val_groups" / "A01"
            group.mkdir(parents=True)
            candidate = group / "img_0001.jpg"
            candidate.touch()
            model = data / "rank_model.pkl"
            model.touch()
            (data / "split_manifest.csv").write_text("group_id,split\nA01,val\n")
            prepared = data / "prepared"
            prepared.mkdir()
            (prepared / "preferences.csv").write_text("group_id,preferred_image\nA01,img_0001.jpg\n")

            result = {"raw_scores": [{"image_name": candidate.name}]}
            output = StringIO()
            with patch("evaluation.metrics.run_pipeline", return_value=result) as run, redirect_stdout(output):
                evaluate_5_groups(data)
            self.assertEqual(MODEL_PATH, ROOT_DIR / "models" / "scene_adaptive.pkl")
            run.assert_called_once_with(str(group), model_path=MODEL_PATH, prepared=True, llava_model=None)
            with patch("evaluation.metrics.run_pipeline", return_value=result) as run, redirect_stdout(output):
                evaluate_5_groups(data, model_path=model)
            run.assert_called_once_with(str(group), model_path=model, prepared=True, llava_model=None)
            self.assertIn("Top-1准确率：1/1", output.getvalue())

            (group / "GT.jpg").touch()
            with patch("evaluation.metrics.run_pipeline") as run:
                with self.assertRaisesRegex(ValueError, "旧GT副本"):
                    evaluate_5_groups(data)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
