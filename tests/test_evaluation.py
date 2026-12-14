"""检查统一评测、场景开关与历史数据入口。"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from core.pipeline import run_pipeline
from core.project_paths import MODEL_PATH, MODELS_DIR, TESTA_DIR
from core.ranker import SceneConditionalRanker
from core.scene_classifier import list_groups
from evaluation.eval_testA import _load_labels, evaluate_testA
from evaluation.evaluate_val import evaluate_5_groups
from evaluation.metrics import evaluate_group, topk_hits
from features.image_features import find_gt, image_groups
from preprocessing.prepare_candidates import preferred_candidate


class EvaluationTests(unittest.TestCase):
    def test_bundled_models_load_after_package_move(self):
        for filename, mode in (
            ("legacy.pkl", None),
            ("dual_view.pkl", "clip_dual_view"),
            ("motion_tilt.pkl", "clip_motion_tilt"),
            ("scene_adaptive.pkl", "clip_scene_adaptive"),
        ):
            with self.subTest(filename=filename):
                model = SceneConditionalRanker.load(MODELS_DIR / filename)
                self.assertEqual(getattr(model, "ranking_input", None), mode)
                if mode in ("clip_dual_view", "clip_scene_adaptive"):
                    self.assertIsInstance(model.full_frame_ranker, SceneConditionalRanker)

    def test_shared_evaluation_checks_rank_and_missing_gt(self):
        result = {"raw_scores": [{"image_name": name} for name in ("a", "b", "c", "d")]}
        with patch("evaluation.metrics.run_pipeline", return_value=result):
            ranks = [evaluate_group(TESTA_DIR, name, MODEL_PATH, False)[1] for name in ("a", "c", "d")]
            self.assertEqual(ranks, [1, 3, 4])
            self.assertEqual(topk_hits(ranks), {1: 1, 3: 2})
            self.assertIsNone(evaluate_group(TESTA_DIR, None, MODEL_PATH, False)[1])
            with self.assertRaisesRegex(ValueError, "GT未参与排序"):
                evaluate_group(TESTA_DIR, "missing", MODEL_PATH, False)

    def test_eval_auto_global_and_saved_labels_use_the_reported_weights(self):
        encoded = Mock()
        encoded.cpu.return_value.numpy.return_value = np.zeros((2, 2, 512))
        with tempfile.TemporaryDirectory() as tmp, patch(
            "core.pipeline.get_classifier"
        ), patch("core.clip_ranker.encode_candidates", return_value=encoded), patch(
            "core.clip_ranker.group_scene_probs", return_value=np.array([.25, .75, 0., 0., 0.])
        ) as classify, contextlib.redirect_stdout(io.StringIO()):
            for name in ("gT.JpEg", "other.png"):
                Image.new("RGB", (32, 32), "gray").save(Path(tmp) / name)
            auto, labels = evaluate_testA(image_dir=tmp)
            path = Path(tmp) / "labels.csv"
            labels.to_csv(path, index=False)
            fixed, _ = evaluate_testA(image_dir=tmp, method="global")
            replay, _ = evaluate_testA(image_dir=tmp, labels=_load_labels(path))
            with self.assertRaisesRegex(ValueError, "不可同时使用"):
                evaluate_testA(image_dir=tmp, method="global", labels=_load_labels(path))
        classify.assert_called_once()
        cols = ["center", "full_frame", "sharpness"]
        np.testing.assert_allclose(fixed[cols], [[.55, .25, .2]])
        np.testing.assert_allclose(auto[cols], [[.4875, .30, .2125]])
        np.testing.assert_allclose(replay[cols], auto[cols])
        self.assertEqual(auto.iloc[0]["gt"], "gT.JpEg")

    def test_only_prediction_allows_missing_ground_truth(self):
        names = ["first.jpg", "second.png"]
        self.assertIsNone(preferred_candidate("A01", names, None, allow_unlabeled=True))
        with self.assertRaisesRegex(ValueError, "缺少GT"):
            preferred_candidate("A01", names, None)
        with self.assertRaisesRegex(ValueError, "清单中缺失"):
            preferred_candidate("A01", names, {}, allow_unlabeled=True)

    def test_global_and_reused_scene_control_the_actual_score(self):
        model = SceneConditionalRanker.load(MODEL_PATH)
        clf = Mock()
        views = np.zeros((2, 2, 512))
        views[0, 0] = model.w_global
        views[1, 1] = model.full_frame_ranker.w_global
        encoded = Mock()
        encoded.cpu.return_value.numpy.return_value = views
        with tempfile.TemporaryDirectory() as tmp, patch(
            "core.pipeline.get_models", return_value=(clf, model)
        ), patch("core.clip_ranker.encode_candidates", return_value=encoded):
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
            with patch("evaluation.metrics.run_pipeline", return_value=result) as run, contextlib.redirect_stdout(io.StringIO()):
                rows, _ = evaluate_testA(image_dir=tmp, method="global", summary_only=True)
                self.assertEqual(run.call_args.kwargs["scene_override"], {})
                self.assertEqual(rows.iloc[0]["gt_rank"], 1)
                evaluate_testA(image_dir=tmp, labels={"group": {"人像": .8}})
                self.assertEqual(run.call_args.kwargs["scene_override"], {"人像": .8})
                (folder / "GT.png").touch()
                with self.assertRaisesRegex(ValueError, "多个GT"):
                    evaluate_testA(image_dir=tmp)

    def test_five_group_manifest_points_to_originals(self):
        result = {"raw_scores": [{"image_name": "GT.jpg"}]}
        with patch("evaluation.metrics.run_pipeline", return_value=result) as run, contextlib.redirect_stdout(io.StringIO()):
            evaluate_5_groups()
        dirs = {Path(call.args[0]) for call in run.call_args_list}
        self.assertEqual(dirs, {TESTA_DIR / g for g in ("A04", "A11", "A17", "A18", "A20")})

    def test_global_head_does_not_train_unused_scene_parameters(self):
        data = np.array([[1., 2.], [3., 0.]])
        model = SceneConditionalRanker(epochs=3).fit(data, None, [0], [1])
        self.assertIsNone(model.w_scene)
        np.testing.assert_allclose(model.predict_scores(data, None), model.predict_scores(data, "人像"))
        self.assertEqual(model.effective_weights().shape, (5, 2))

    def test_load_removes_only_zero_clip_matrices_in_either_view(self):
        model = SceneConditionalRanker.load(MODEL_PATH)
        inputs = np.ones((2, 512))
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "old.pkl"
            for head in (model, model.full_frame_ranker):
                head.w_scene = np.zeros((5, 512))
            model.save(checkpoint)
            loaded = SceneConditionalRanker.load(checkpoint)
            for old, new in ((model, loaded), (model.full_frame_ranker, loaded.full_frame_ranker)):
                self.assertIsNone(new.w_scene)
                np.testing.assert_allclose(old.predict_scores(inputs, "建筑"), new.predict_scores(inputs, "建筑"))
            model.full_frame_ranker.w_scene[0, 0] = .5
            model.save(checkpoint)
            loaded = SceneConditionalRanker.load(checkpoint)
            np.testing.assert_array_equal(loaded.full_frame_ranker.w_scene, model.full_frame_ranker.w_scene)
