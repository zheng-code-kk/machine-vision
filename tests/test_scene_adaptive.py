"""验证自适应权重、评分依据与LLaVA解释之间的边界。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.clip_ranker import PRESETS, adaptive_weights, score_images
from core.llava_explainer import LLAVA_MODEL, explain_selection
from core.pipeline import _ranking_evidence, add_explanation
from core.project_paths import MODEL_PATH
from core.ranker import SCENES, SceneConditionalRanker


class SceneAdaptiveTest(unittest.TestCase):
    def test_default_checkpoint_and_mixed_scenes(self):
        model = SceneConditionalRanker.load(MODEL_PATH)
        self.assertEqual(model.ranking_input, "clip_scene_adaptive")
        self.assertEqual(model.scene_presets, PRESETS)
        for i, scene in enumerate(SCENES):
            np.testing.assert_allclose(adaptive_weights(np.eye(len(SCENES))[i]), PRESETS[scene])
        np.testing.assert_allclose(adaptive_weights([0.2, 0.8, 0, 0, 0]), [0.48, 0.31, 0.21])
        for bad in ([1], [0] * 5, [np.nan] * 5, [1.2, -0.2, 0, 0, 0]):
            with self.assertRaises(ValueError):
                adaptive_weights(bad)

    def test_sequential_groups_change_winner_without_mutating_weights(self):
        def predict(embeddings, scene):
            return embeddings[:, 0]

        model = SimpleNamespace(predict_scores=predict, scene_presets=PRESETS.copy(),
                                full_frame_ranker=SimpleNamespace(predict_scores=predict))
        views = np.array([[[1.], [-1.]], [[-1.], [1.]]])
        for i in [0, 1, 0]:
            details = {}
            with patch("core.clip_ranker._full_image_sharpness", side_effect=[0., 1.]), patch(
                "core.clip_ranker.subject_motion_blur", side_effect=[0.5, None]
            ), patch("core.clip_ranker.tilt_penalty", return_value=0.):
                scores, _, _ = score_images([None, None], views, model, ranking_input="clip_scene_adaptive",
                                            scene_probs=np.eye(5)[i], score_details=details)
            self.assertEqual(scores.argmax(), i)
            np.testing.assert_allclose(sum(details["contributions"].values()), scores)
            self.assertEqual(model.scene_presets, PRESETS)
            self.assertFalse(hasattr(model, "view_weights"))

    def test_evidence_uses_relative_advantage_not_largest_absolute_score(self):
        rows = [{"score": 1.3, "contributions": {"center": 1., "sharpness": .3}},
                {"score": 1.1, "contributions": {"center": .99, "sharpness": .11}}]
        self.assertIn("全图清晰度", _ranking_evidence(rows))
        self.assertIn("只有一张", _ranking_evidence(rows[:1]))
        self.assertIn("相同", _ranking_evidence([rows[0], rows[0]]))

    def test_evidence_explains_tradeoff_and_small_gaps(self):
        rows = [
            {"image_name": "a.jpg", "score": .8, "contributions": {"center": .5, "full_frame": .3, "sharpness": 0.}},
            {"image_name": "b.jpg", "score": .6, "contributions": {"center": .2, "full_frame": .2, "sharpness": .2}},
        ]
        reason = _ranking_evidence(rows)
        self.assertIn("b.jpg", reason)
        self.assertIn("0.20分", reason)
        self.assertIn("中心裁剪", reason)
        self.assertIn("0.30分", reason)
        self.assertIn("全图清晰度更高", reason)
        rows[1].update(score=.799, contributions={"center": .399, "full_frame": .2, "sharpness": .2})
        self.assertIn("非常接近", _ranking_evidence(rows))

    def test_llava_reuses_two_sentences_until_photo_or_focus_changes(self):
        reply = "白帆与蓝色海面形成对比。视线自然落在帆船上。"
        with tempfile.TemporaryDirectory() as folder, patch("core.llava_explainer._load_model") as load:
            path = Path(folder) / "boat.png"
            Image.new("RGB", (12, 12)).save(path)
            processor, model = load.processor, load.model
            load.return_value = (processor, model)
            model.device.type = "mps"
            processor.return_value.to.return_value = {"input_ids": np.zeros((1, 1))}
            processor.decode.return_value = reply
            model.generate.return_value = np.zeros((1, 3))
            for other in ["b.jpg", "c.jpg"]:
                result = explain_selection(path, f"第二名{other}。\n主要优势是中心裁剪评分。")
                self.assertEqual(result["reason"], reply)
            model.generate.assert_called_once()
            self.assertEqual(model.generate.call_args.kwargs["cache_implementation"], "static")
            explain_selection(path, "主要优势是完整画幅评分。")
            self.assertEqual(model.generate.call_count, 2)
            Image.new("RGB", (80, 80), "blue").save(path)
            explain_selection(path, "主要优势是完整画幅评分。")
            self.assertEqual(model.generate.call_count, 3)

    def test_llava_only_sees_winner_and_cannot_rerank(self):
        base = {"best_image": "a.jpg", "top3": ["a.jpg", "b.jpg"], "raw_scores": [1., .5],
                "ranking_evidence": "优势来自完整画幅。", "explanation": "评分依据"}
        for reply, status in [("帆船的白帆在蓝色海面上很突出。其余内容", "generated"),
                              ("白帆与海面色彩对比明显，可能在私人俱乐部拍摄。", "generated"),
                              ("改选第二张。", "fallback"), ("2: 更好。", "fallback"),
                              ("这段文字尚未结束", "fallback"), ("", "fallback"),
                              (OSError(), "fallback"), (RuntimeError(), "fallback")]:
            with self.subTest(reply=reply), patch("core.llava_explainer._describe") as describe:
                if isinstance(reply, Exception):
                    describe.side_effect = reply
                else:
                    describe.return_value = reply
                result = add_explanation(base)
                describe.assert_called_once_with("a.jpg", base["ranking_evidence"], LLAVA_MODEL, True)
                self.assertEqual(result["llava"]["status"], status)
                for field in ("best_image", "top3", "raw_scores"):
                    self.assertEqual(result[field], base[field])
                self.assertIn("评分依据", result["explanation"])
                self.assertNotIn("其余内容", result["explanation"])
                self.assertNotIn("改选", result["explanation"])
                self.assertNotIn("私人俱乐部", result["explanation"])
                self.assertNotIn("llava", base)
