import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from experiments.llava_reranker import LLAVA_MODEL, rerank_top_three


class LlavaRerankerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)
        self.candidates = []
        for index, color in enumerate(("red", "green", "blue")):
            path = folder / f"original_{index}.jpg"
            Image.new("RGB", (120, 60), color).save(path)
            self.candidates.append(str(path))
        self.result = {"best_image": self.candidates[0], "top3": self.candidates,
                       "raw_scores": [{"score": 1.0}], "explanation": "初排理由"}
        generate_patch = patch("experiments.llava_reranker._generate")
        self.generate = generate_patch.start()
        self.addCleanup(generate_patch.stop)

    def test_valid_choice_maps_to_original_photo_and_preserves_baseline(self):
        self.generate.return_value = "2: 主体完整。"
        result = rerank_top_three(self.result)

        self.assertEqual(result["best_image"], self.candidates[1])
        self.assertEqual(result["top3"], self.candidates)
        self.assertEqual(result["raw_scores"], [{"score": 1.0}])
        self.assertEqual(result["llava"]["baseline_best_image"], self.candidates[0])
        self.assertEqual(result["llava"]["status"], "applied")
        self.assertIn("主体完整", result["explanation"])

        board, prompt, model_name, count = self.generate.call_args.args
        self.assertEqual(model_name, LLAVA_MODEL)
        self.assertEqual(count, 3)
        self.assertNotIn("original_", prompt)
        self.assertEqual(board.size, (672, 672))
        self.assertGreater(board.getpixel((168, 200))[0], 200)
        self.assertGreater(board.getpixel((504, 200))[1], 100)
        self.assertGreater(board.getpixel((168, 536))[2], 200)

    def test_invalid_or_abstaining_reply_keeps_base_pick(self):
        cases = [("4: 越界", "fallback"), ("1: ", "fallback"),
                 ("1: Photo 3 has better framing.", "fallback"),
                 ("1: 主体完整。\n2: 构图自然。", "fallback"), ("0: 难以区分", "abstained")]
        for message, status in cases:
            with self.subTest(message=message):
                self.generate.return_value = message
                result = rerank_top_three(self.result.copy())
                self.assertEqual(result["best_image"], self.candidates[0])
                self.assertEqual(result["llava"]["status"], status)

    def test_local_model_failure_keeps_base_pick(self):
        self.generate.side_effect = OSError("checkpoint missing")
        result = rerank_top_three(self.result)
        self.assertEqual(result["best_image"], self.candidates[0])
        self.assertEqual(result["llava"]["status"], "fallback")

    def test_single_candidate_skips_inference(self):
        self.result["top3"] = self.candidates[:1]
        result = rerank_top_three(self.result)
        self.assertEqual(result["llava"]["status"], "skipped")
        self.generate.assert_not_called()
