"""检查分数和选片理由是否对应同一张照片。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from PIL import Image

from core import pipeline
from core.explanation import generate_explanation
from core.ranker import SCENES


class PipelineAlignmentTest(unittest.TestCase):
    def test_mixed_extensions_keep_scores_and_explanations_on_the_right_image(self):
        expected = {"a.JPG": 9.0, "b.jpeg": 1.0, "c.jpg": 3.0, "d.png": 2.0}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root / "photos"
            group.mkdir()
            for idx, name in enumerate(expected):
                Image.new("RGB", (24, 24), (40 + idx * 30, 70, 100)).save(group / name)
            checkpoint = root / "rank_model.pkl"
            checkpoint.touch()

            probs = np.zeros(len(SCENES))
            probs[SCENES.index("建筑")] = 1
            classifier = Mock()
            classifier.image_probs.side_effect = lambda paths: np.tile(probs, (len(paths), 1))

            def predict(feats, scene, model):
                self.assertEqual(scene["建筑"], 1)
                return feats["image_name"].map(expected).to_numpy()

            with patch.object(pipeline, "get_models", return_value=(classifier, object())), patch.object(
                pipeline, "predict_scores", side_effect=predict
            ), patch.object(pipeline, "add_explanation") as explain:
                result = pipeline.run_pipeline(group, checkpoint)
                explain.assert_not_called()

            self.assertEqual(
                {Path(item["image_path"]).name: item["score"] for item in result["raw_scores"]},
                expected,
            )
            self.assertEqual(Path(result["best_image"]).name, "a.JPG")
            self.assertEqual([Path(p).name for p in result["top3"]], ["a.JPG", "c.jpg", "d.png"])
            self.assertEqual(result["scene"], "建筑")
            self.assertIn("推荐保留a.JPG", result["explanation"])
            self.assertEqual(
                {Path(p).name for p in classifier.image_probs.call_args.args[0]}, set(expected)
            )

    def test_explanation_matches_full_filenames(self):
        feats = pd.DataFrame({
            "image_name": ["2.jpg", "12.jpg"],
            "sharpness": [1.0, 3.0],
            "exposure": [0.5, 0.5],
            "center_saliency": [0.5, 0.5],
            "colorfulness": [0.5, 0.5],
        })
        ranked = [{"image_path": "/photos/12.jpg", "score": 9.0},
                  {"image_path": "/photos/2.jpg", "score": 1.0}]
        reason = generate_explanation("建筑", ranked, ranked[0]["image_path"], feats_df=feats)
        self.assertIn("与2.jpg相比，这张照片全图清晰度更高", reason)

    def test_legacy_explanation_only_describes_measured_differences(self):
        ranked = [{"image_name": "a.jpg"}, {"image_name": "b.jpg"}]
        feats = pd.DataFrame({"image_name": ["b.jpg", "a.jpg"], "exposure": [0.4, 0.7]})
        reason = generate_explanation("人像", ranked, "a.jpg", feats)
        self.assertIn("平均亮度更高", reason)
        self.assertNotIn("面部", reason)
        self.assertNotIn("过曝", reason)

    def test_legacy_explanation_skips_missing_or_ambiguous_rows(self):
        ranked = [{"image_name": "a.jpg"}, {"image_name": "b.jpg"}]
        for names in (["a.jpg"], ["a.jpg", "a.jpg", "b.jpg"]):
            feats = pd.DataFrame({"image_name": names, "sharpness": range(len(names))})
            self.assertEqual(generate_explanation("未知", ranked, "a.jpg", feats), "推荐保留a.jpg。")

    def test_folder_mismatch_is_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root / "photos"
            group.mkdir()
            Image.new("RGB", (24, 24)).save(group / "root.jpg")
            (group / "empty-subfolder").mkdir()
            checkpoint = root / "rank_model.pkl"
            checkpoint.touch()
            classifier = Mock()
            classifier.image_probs.return_value = np.ones((1, len(SCENES))) / len(SCENES)

            with patch.object(pipeline, "get_models", return_value=(classifier, object())), patch.object(
                pipeline, "predict_scores"
            ) as predict:
                with self.assertRaisesRegex(ValueError, "特征表与磁盘图片不一致"):
                    pipeline.run_pipeline(group, checkpoint, llava_model=None)
                predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
