"""回归检查候选排序的主体分和回退路径。"""

import unittest
from math import radians, tan
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core import pipeline
from core.clip_ranker import CandidateGroup, cross_validate_groups, score_images
from core.ranker import SCENES
from experiments.ablations import (
    blend_composition,
    blend_scores,
    edge_clutter,
    subject_framing,
    subject_quality,
)
from features.image_features import _gray, _laplacian
from features.image_tilt import estimate_tilt, tilt_penalty
from features.subject_features import subject_motion_blur


class SubjectRankingTest(unittest.TestCase):
    def test_dual_view_fuses_separate_floors_and_applies_penalty_once(self):
        def predict(inputs, scene):
            return inputs[:, 0]

        model = SimpleNamespace(
            predict_scores=predict, two_candidate_score_floors=(2.0, 4.0),
            full_frame_ranker=SimpleNamespace(predict_scores=predict, two_candidate_score_floors=(8.0, 4.0)),
            view_weights=(0.55, 0.25, 0.20),
        )
        embeddings = np.array([[[1.0], [-2.0]], [[-1.0], [2.0]]])
        with patch("core.clip_ranker._full_image_sharpness", side_effect=[6.0, 0.0]), patch(
            "core.clip_ranker.subject_motion_blur", side_effect=[0.8, None]
        ), patch("core.clip_ranker.tilt_penalty", side_effect=[0.5, 0.0]):
            scores, used, _ = score_images([None, None], embeddings, model, ranking_input="clip_dual_view")
        base = 0.55 * 0.5 - 0.25 * 0.25 + 0.20 * 0.75
        np.testing.assert_allclose(scores, [0.95 * base - 0.05, -0.95 * base])
        np.testing.assert_array_equal(used, [True, False])

    def test_full_frame_pipeline_keeps_edges_and_scores_unpadded_images(self):
        classifier = Mock()
        processor = classifier.processor.image_processor
        processor.crop_size = {"height": 224, "width": 224}
        processor.image_mean = (0.5, 0.5, 0.5)
        classifier.encode_images.return_value.cpu.return_value.numpy.return_value = np.zeros((2, 512))
        classifier.probabilities_from_embeddings.return_value = np.ones((2, len(SCENES)))
        model = SimpleNamespace(ranking_input="clip_motion_tilt", full_frame=True, clip_weight=0.8,
                                predict_scores=Mock(return_value=np.array([1.0, 0.0])))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            wide = Image.new("RGB", (224, 112), "white")
            wide.paste("red", (0, 0, 12, 112))
            wide.paste("blue", (212, 0, 224, 112))
            wide.save(folder / "a.png")
            wide.transpose(Image.Transpose.ROTATE_90).save(folder / "b.png")
            checkpoint = folder / "model.pkl"
            checkpoint.touch()
            with patch.object(pipeline, "get_models", return_value=(classifier, model)), patch(
                "core.clip_ranker._full_image_sharpness", side_effect=[0.0, 1.0]
            ) as sharpness, patch("core.clip_ranker.subject_motion_blur", return_value=None), patch(
                "core.clip_ranker.tilt_penalty", return_value=0.0
            ):
                result = pipeline.run_pipeline(folder, checkpoint, prepared=True, llava_model=None)
        wide_input, tall_input = classifier.encode_images.call_args.args[0]
        self.assertEqual(wide_input.size, (224, 224))
        self.assertEqual(wide_input.getpixel((0, 112)), (255, 0, 0))
        self.assertEqual(wide_input.getpixel((223, 112)), (0, 0, 255))
        self.assertEqual(wide_input.getpixel((112, 0)), (128, 128, 128))
        self.assertEqual(tall_input.getpixel((0, 112)), (128, 128, 128))
        self.assertEqual([call.args[0].size for call in sharpness.call_args_list], [(224, 112), (112, 224)])
        np.testing.assert_allclose([row["score"] for row in result["raw_scores"]], [0.6, -0.6])

    def test_leave_one_group_out_excludes_all_images_and_pairs_of_the_held_out_group(self):
        groups = [
            CandidateGroup(f"A{index}", ["low.jpg", "chosen.jpg"], "chosen.jpg", [],
                           np.array([[index, 0], [index, 1]]))
            for index in range(3)
        ]

        def fit(embeddings, win, lose):
            np.testing.assert_array_equal(embeddings[win, 0], embeddings[lose, 0])
            np.testing.assert_array_equal(embeddings[win, 1], [1, 1])
            np.testing.assert_array_equal(embeddings[lose, 1], [0, 0])
            return set(embeddings[:, 0])

        def score(images, embeddings, train_groups, *, ranking_input, penalty_flags):
            held_out = embeddings[0, 0]
            self.assertEqual(train_groups, {0, 1, 2} - {held_out})
            self.assertEqual(ranking_input, "clip")
            return np.array([0.0, 1.0]), None, None

        with patch("core.clip_ranker._fit_clip_ranker", side_effect=fit) as fitted, patch(
            "core.clip_ranker.score_images", side_effect=score
        ):
            results = cross_validate_groups(groups, ranking_input="clip")
        self.assertEqual(fitted.call_count, 3)
        self.assertEqual(results.group_id.tolist(), ["A0", "A1", "A2"])
        self.assertEqual(results.preferred_rank.tolist(), [1, 1, 1])
        self.assertEqual(results.training_groups.tolist(), [2, 2, 2])
        self.assertEqual(results.training_pairs.tolist(), [2, 2, 2])

    def test_fold_floors_use_only_two_candidate_training_groups(self):
        groups = [
            CandidateGroup("A0", ["low.jpg", "chosen.jpg"], "chosen.jpg", [0, 4], np.array([[0, 0], [0, 2]])),
            CandidateGroup("A1", ["low.jpg", "chosen.jpg"], "chosen.jpg", [0, 8], np.array([[1, 0], [1, 6]])),
            CandidateGroup("A2", ["low.jpg", "mid.jpg", "chosen.jpg"], "chosen.jpg", [0, 20, 40],
                           np.array([[2, 0], [2, 20], [2, 40]])),
        ]

        def fit(embeddings, win, lose):
            return SimpleNamespace(predict_scores=lambda inputs, scene: inputs[:, 1])

        def score(images, embeddings, model, *, ranking_input, penalty_flags):
            expected = {0: (3.0, 4.0), 1: (1.0, 2.0), 2: (2.0, 3.0)}
            self.assertEqual(model.two_candidate_score_floors, expected[embeddings[0, 0]])
            return model.predict_scores(embeddings, None), None, None

        with patch("core.clip_ranker._fit_clip_ranker", side_effect=fit), patch(
            "core.clip_ranker._full_image_sharpness", side_effect=float
        ), patch("core.clip_ranker.score_images", side_effect=score):
            results = cross_validate_groups(groups, ranking_input="clip_motion_tilt")
        self.assertEqual(results.preferred_rank.tolist(), [1, 1, 1])

    def test_subject_weight_replaces_only_the_reliable_photos_full_image_weight(self):
        clip = np.array([3.0, 1.0, 2.0])
        full = np.array([1.0, 2.0, 3.0])
        subject = np.array([4.0, 2.0, np.nan])
        completeness = np.array([1.0, 0.6, 1.0])
        scores, used = blend_scores(clip, full, subject, completeness)
        full_z = (full - full.mean()) / full.std()
        clip_z = (clip - clip.mean()) / clip.std()
        expected = 0.475 * clip_z + 0.375 * full_z + 0.10 * np.array([1, -1, full_z[2]])
        expected[1] -= 0.05 * 0.4
        np.testing.assert_allclose(scores, expected, atol=1e-12)
        np.testing.assert_array_equal(used, [True, True, False])

        lone = np.array([4.0, np.nan, np.nan])
        scores, used = blend_scores(clip, full, lone, np.ones(3))
        np.testing.assert_allclose(scores, 0.475 * clip_z + 0.475 * full_z, atol=1e-12)
        self.assertFalse(used.any())

    def test_composition_caps_the_penalty_and_falls_back_for_unclear_groups(self):
        base = np.array([0.8, 0.7, 0.1])
        scores, used = blend_composition(base, [(0.125, 0.025), (0.40, 0.12), None])
        np.testing.assert_allclose(scores, 0.95 * base - [0.025, 0.0, 0.0])
        np.testing.assert_array_equal(used, [True, True, False])

        scores, used = blend_composition(base, [(0.125, 0.025), None, None])
        np.testing.assert_array_equal(scores, base)
        self.assertFalse(used.any())

    def test_subject_framing_uses_bounding_box_and_nearest_normalized_edge(self):
        mask = np.zeros((80, 100), dtype=bool)
        mask[10:50, 5:55] = True
        with patch("experiments.ablations._foreground_mask", return_value=mask):
            self.assertEqual(subject_framing(Image.new("RGB", (100, 80))), (0.25, 0.05))

    def test_edge_clutter_scores_a_border_patch_and_exempts_the_identified_subject(self):
        center = Image.new("RGB", (160, 160), "#eeeeee")
        ImageDraw.Draw(center).rectangle((60, 60, 79, 79), fill="#220a18")
        self.assertEqual(edge_clutter(center), 0.0)

        corner = Image.new("RGB", (160, 160), "#eeeeee")
        ImageDraw.Draw(corner).rectangle((0, 0, 19, 19), fill="#220a18")
        self.assertEqual(edge_clutter(corner), 1.0)

        foreground = np.zeros((160, 160), dtype=bool)
        foreground[:20, :20] = True
        with patch("experiments.ablations._foreground_mask", return_value=foreground):
            self.assertEqual(edge_clutter(corner), 0.0)

    def test_motion_blur_uses_directional_evidence_inside_the_subject(self):
        rng = np.random.default_rng(42)
        sharp = Image.new("L", (180, 180), 128)
        draw = ImageDraw.Draw(sharp)
        for _ in range(64):
            x, y = map(int, rng.integers(12, 169, size=2))
            radius = int(rng.integers(3, 9))
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=int(rng.integers(20, 237)))
        pixels = np.asarray(sharp, dtype=np.float64)
        streaked = np.mean([np.roll(pixels, shift, axis=1) for shift in range(-4, 5)], axis=0)
        motion = Image.fromarray(streaked.astype(np.uint8))
        blurred = sharp.filter(ImageFilter.GaussianBlur(2.5))
        foreground = np.zeros((180, 180), dtype=bool)
        foreground[24:-24, 24:-24] = True
        with patch("features.subject_features._foreground_mask", return_value=foreground):
            self.assertEqual(subject_motion_blur(sharp), 0.0)
            self.assertEqual(subject_motion_blur(blurred), 0.0)
            self.assertGreater(subject_motion_blur(motion), 0.5)
        with patch("features.subject_features._foreground_mask", return_value=None):
            self.assertIsNone(subject_motion_blur(motion))

    def test_motion_score_caps_the_weight_and_preserves_the_baseline_with_no_evidence(self):
        model = SimpleNamespace(predict_scores=Mock(return_value=np.array([1.0, 3.0])))
        images = [Image.new("RGB", (24, 24), "#eeeeee")] * 2
        with patch("experiments.ablations.subject_motion_blur", side_effect=[1.0, None]):
            scores, penalized, _ = score_images(images, None, model, ranking_input="clip_motion_blur")
        np.testing.assert_allclose(scores, [-0.525, 0.475])
        np.testing.assert_array_equal(penalized, [True, False])

        with patch("experiments.ablations.subject_motion_blur", side_effect=[None, 0.0]):
            scores, penalized, _ = score_images(images, None, model, ranking_input="clip_motion_blur")
        np.testing.assert_allclose(scores, [-0.5, 0.5])
        self.assertFalse(penalized.any())

    def test_tilt_requires_a_long_reference_and_detects_a_rotated_line(self):
        def horizon(angle):
            image = Image.new("RGB", (196, 160), "#dde7ed")
            shift = tan(radians(angle)) * 195 / 2
            points = [(0, 80 - shift), (195, 80 + shift), (195, 159), (0, 159)]
            ImageDraw.Draw(image).polygon(points, fill="#334448")
            return image

        uniform = Image.new("RGB", (196, 160), "#eeeeee")
        self.assertIsNone(estimate_tilt(uniform))
        self.assertEqual(tilt_penalty(horizon(0)), 0.0)
        self.assertEqual(tilt_penalty(horizon(2)), 0.0)
        tilted = horizon(7)
        self.assertAlmostEqual(estimate_tilt(tilted), 7.0, delta=1.0)
        self.assertGreater(tilt_penalty(tilted), 0.4)
        self.assertAlmostEqual(estimate_tilt(tilted.transpose(Image.Transpose.TRANSPOSE)), -7.0, delta=1.0)

    def test_tilt_score_caps_the_penalty_and_leaves_neutral_groups_at_50_50(self):
        model = SimpleNamespace(predict_scores=Mock(return_value=np.array([1.0, 3.0])))
        images = [Image.new("RGB", (24, 24), "#eeeeee")] * 2
        with patch("experiments.ablations.tilt_penalty", side_effect=[1.0, 0.0]):
            scores, penalized, _ = score_images(images, None, model, ranking_input="clip_tilt")
        np.testing.assert_allclose(scores, [-0.525, 0.475])
        np.testing.assert_array_equal(penalized, [True, False])
        with patch("experiments.ablations.tilt_penalty", side_effect=[0.0, 0.0]):
            scores, penalized, _ = score_images(images, None, model, ranking_input="clip_tilt")
        np.testing.assert_allclose(scores, [-0.5, 0.5])
        self.assertFalse(penalized.any())

    def test_combined_penalties_have_independent_gates_and_share_the_cap(self):
        clip = np.array([1.0, 2.0, 3.0, 4.0])
        model = SimpleNamespace(predict_scores=Mock(return_value=clip), two_candidate_score_floors=(10.0, 10.0))
        images = [Image.new("RGB", (24, 24), "#eeeeee")] * 4
        flags = {}
        with patch("core.clip_ranker.subject_motion_blur", side_effect=[None, 0.8, 0.8, None]), patch(
            "core.clip_ranker.tilt_penalty", side_effect=[0.6, 0.0, 0.8, 0.0]
        ):
            scores, used, _ = score_images(images, None, model, ranking_input="clip_motion_tilt", penalty_flags=flags)
        base = 0.5 * (clip - clip.mean()) / clip.std()
        np.testing.assert_allclose(scores, 0.95 * base - [0.03, 0.04, 0.05, 0.0])
        np.testing.assert_array_equal(used, [True, True, True, False])
        np.testing.assert_array_equal(flags["motion_blur_penalized"], [False, True, True, False])
        np.testing.assert_array_equal(flags["tilt_penalized"], [True, False, True, False])

        with patch("core.clip_ranker.subject_motion_blur", return_value=None), patch("core.clip_ranker.tilt_penalty", return_value=0.0):
            scores, used, _ = score_images(images, None, model, ranking_input="clip_motion_tilt")
        np.testing.assert_allclose(scores, base)
        self.assertFalse(used.any())

    def test_training_floors_preserve_different_margins_for_two_candidates(self):
        images = [Image.new("RGB", (24, 24), "#eeeeee")] * 2
        model = SimpleNamespace(predict_scores=Mock(return_value=np.array([0.0, 1.0])))
        with patch("core.clip_ranker._full_image_sharpness", side_effect=[0.25, 0.0] * 2), patch(
            "core.clip_ranker.subject_motion_blur", return_value=None
        ), patch("core.clip_ranker.tilt_penalty", return_value=0.0):
            legacy, _, _ = score_images(images, None, model, ranking_input="clip_motion_tilt")
            model.two_candidate_score_floors = (1.0, 1.0)
            calibrated, _, _ = score_images(images, None, model, ranking_input="clip_motion_tilt")

        np.testing.assert_allclose(legacy, [0.0, 0.0])
        np.testing.assert_allclose(calibrated, [-0.1875, 0.1875])

    def test_isolated_subject_passes_and_background_stripe_falls_back(self):
        def quality(image):
            laplacian = _laplacian(_gray(np.asarray(image, dtype=np.float32)))
            return subject_quality(image, laplacian)

        contained = Image.new("RGB", (160, 160), "#eeeeee")
        ImageDraw.Draw(contained).ellipse((40, 32, 120, 128), fill="#3559a0")
        sharpness, completeness = quality(contained)
        self.assertIsNotNone(sharpness)
        self.assertEqual(completeness, 1.0)

        stripe = Image.new("RGB", (160, 160), "#eeeeee")
        ImageDraw.Draw(stripe).rectangle((0, 55, 159, 104), fill="#3559a0")
        self.assertEqual(quality(stripe), (None, None))

    def test_pipeline_reuses_candidate_clip_embeddings_and_returns_original_path(self):
        classifier = Mock()
        embeddings = classifier.encode_images.return_value
        embeddings.cpu.return_value.numpy.return_value = np.ones((2, 512))
        classifier.probabilities_from_embeddings.return_value = np.ones((2, len(SCENES)))
        predict = Mock(return_value=np.array([1.0, 3.0]))
        model = SimpleNamespace(ranking_input="clip", predict_scores=predict)
        with TemporaryDirectory() as tmp:
            group = Path(tmp)
            for name in ("a.JPG", "b.png"):
                Image.new("RGB", (24, 24), "#eeeeee").save(group / name)
            checkpoint = group / "model.pkl"
            checkpoint.touch()
            with patch.object(pipeline, "get_models", return_value=(classifier, model)):
                result = pipeline.run_pipeline(group, checkpoint, llava_model=None)

        classifier.encode_images.assert_called_once()
        classifier.probabilities_from_embeddings.assert_called_once_with(embeddings)
        self.assertEqual(result["best_image"], str(group / "b.png"))
        self.assertFalse(result["raw_scores"][0]["subject_sharpness_used"])
        self.assertNotIn("subject_completeness", result["raw_scores"][0])
        self.assertIn("未评估完整度", result["explanation"])
        np.testing.assert_allclose([row["score"] for row in result["raw_scores"]], [.475, -.475])

    def test_clip_full_model_uses_equal_weights_without_subject_extraction(self):
        classifier = Mock()
        embeddings = classifier.encode_images.return_value
        embeddings.cpu.return_value.numpy.return_value = np.ones((2, 512))
        classifier.probabilities_from_embeddings.return_value = np.ones((2, len(SCENES)))
        model = SimpleNamespace(ranking_input="clip_full", predict_scores=Mock(return_value=np.array([1.0, 3.0])))
        with TemporaryDirectory() as tmp:
            group = Path(tmp)
            for name in ("a.JPG", "b.png"):
                Image.new("RGB", (24, 24), "#eeeeee").save(group / name)
            checkpoint = group / "model.pkl"
            checkpoint.touch()
            with patch.object(pipeline, "get_models", return_value=(classifier, model)), patch(
                "experiments.ablations.subject_quality"
            ) as quality:
                result = pipeline.run_pipeline(group, checkpoint, llava_model=None)
        quality.assert_not_called()
        self.assertEqual([row["score"] for row in result["raw_scores"]], [0.5, -0.5])
        self.assertIn("CLIP选片分和全图清晰度", result["explanation"])
