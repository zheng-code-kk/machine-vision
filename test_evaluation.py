"""检查统一评测、场景开关与历史数据入口。"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from eval_testA import evaluate_testA
from evaluate_val import evaluate_5_groups
from features import find_gt, image_groups
from pipeline import run_pipeline
from project_paths import MODEL_PATH, TESTA_DIR
from ranker import SceneConditionalRanker
from scene_classifier import list_groups


class EvaluationTests(unittest.TestCase):
    def test_global_and_reused_scene_control_the_actual_score(self):
        model = SceneConditionalRanker.load(MODEL_PATH)
        clf = Mock()
        views = np.zeros((2, 2, 512))
        views[0, 0] = model.w_global
        views[1, 1] = model.full_frame_ranker.w_global
        encoded = Mock()
        encoded.cpu.return_value.numpy.return_value = views
        with tempfile.TemporaryDirectory() as tmp, patch(
            "pipeline.get_models", return_value=(clf, model)
        ), patch("clip_ranker.encode_candidates", return_value=encoded):
            for name in ("gt.JPEG", "other.png"):
                Image.new("RGB", (32, 32), "gray").save(Path(tmp) / name)
            fixed = run_pipeline(tmp, scene_override={}, llava_model=None)
            water = run_pipeline(tmp, scene_override={"水面": .9}, llava_model=None)
            self.assertEqual(fixed["scene_probs"], {})
            self.assertEqual(tuple(fixed["view_weights"].values()), (.55, .25, .2))
            self.assertEqual(tuple(water["view_weights"].values()), (.45, .35, .2))
            self.assertNotEqual(water["raw_scores"][0]["score"], fixed["raw_scores"][0]["score"])
            self.assertNotIn("subject_completeness", fixed["raw_scores"][0])
            self.assertNotIn("subject_sharpness_used", fixed["raw_scores"][0])
            clf.probabilities_from_embeddings.assert_not_called()

    def test_one_folder_and_parent_use_same_gt_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "group"
            folder.mkdir()
            for name in ("gt.JPEG", "other.png"):
                (folder / name).touch()
            self.assertEqual(find_gt(next(image_groups(tmp))[1]), ["gt.JPEG"])
            self.assertEqual(list_groups(tmp, True), list_groups(str(folder), True))
            self.assertEqual(list_groups(tmp, True), [("group", ["other.png"])])
            result = {"raw_scores": [{"image_name": "gt.JPEG", "score": 1.0}],
                      "scene": "未知", "scene_probs": {}}
            with patch("eval_testA.run_pipeline", return_value=result) as run, contextlib.redirect_stdout(io.StringIO()):
                rows, _ = evaluate_testA(image_dir=tmp, method="global", summary_only=True)
                self.assertEqual(run.call_args.kwargs["scene_override"], {})
                self.assertEqual(rows.iloc[0]["gt_rank"], 1)
                evaluate_testA(image_dir=tmp, labels={"group": {"人像": .8}})
                self.assertEqual(run.call_args.kwargs["scene_override"], {"人像": .8})
                (folder / "GT.png").touch()
                with self.assertRaisesRegex(ValueError, "多个GT"):
                    evaluate_testA(image_dir=tmp)

    def test_five_group_manifest_points_to_originals(self):
        def choose(group, **kwargs):
            gt = str(Path(group) / "GT.jpg")
            return {"best_image": gt, "top3": [gt]}

        with patch("evaluate_val.run_pipeline", side_effect=choose) as run, contextlib.redirect_stdout(io.StringIO()):
            evaluate_5_groups()
        dirs = {Path(call.args[0]) for call in run.call_args_list}
        self.assertEqual(dirs, {TESTA_DIR / g for g in ("A04", "A11", "A17", "A18", "A20")})

    def test_global_head_does_not_train_unused_scene_parameters(self):
        data = np.array([[1., 2.], [3., 0.]])
        model = SceneConditionalRanker(epochs=3).fit(data, None, [0], [1])
        self.assertIsNone(model.w_scene)
        np.testing.assert_allclose(model.predict_scores(data, None), model.predict_scores(data, "人像"))
        self.assertEqual(model.effective_weights().shape, (5, 2))
