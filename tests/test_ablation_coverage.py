"""训练组覆盖率对照，无需下载CLIP权重。"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import ablation_model as ablation


def group(name, size):
    names = [f"{i}.jpg" for i in range(size)]
    return ablation.cr.CandidateGroup(name, names, names[1], [], np.empty((size, 2, 1)))


class CoverageTests(unittest.TestCase):
    def test_fixed_budget_without_replacement(self):
        groups = [group("a", 2), group("b", 6), group("c", 11)]
        all_win, all_lose = ablation.all_pairs(groups)
        for cover in (False, True):
            with self.subTest(cover=cover):
                def sample():
                    return ablation.all_pairs(groups, 0.25, np.random.default_rng(42), cover=cover)

                win, lose = sample()
                self.assertEqual((win, lose), sample())
                self.assertEqual(len(win), 4)
                pairs = set(zip(win, lose))
                self.assertEqual(len(pairs), 4)
                self.assertTrue(pairs.issubset(zip(all_win, all_lose)))
                if cover:
                    self.assertEqual(set(win), {1, 3, 9})

    def test_insufficient_budget_does_not_add_pairs(self):
        groups = [group("a", 3), group("b", 3)]
        with self.assertRaisesRegex(ValueError, "无法覆盖"):
            ablation.all_pairs(groups, 0.25, np.random.default_rng(0), cover=True)

    def test_training_excludes_held_group_before_sampling(self):
        groups = [group("a", 5), group("b", 6), group("c", 10)]
        with patch.object(ablation.cr, "_fit_views") as fit, \
             patch.object(ablation.cr, "score_images", side_effect=lambda images, emb, *a, **k:
                          (np.arange(len(emb)), None, None)):
            folds = list(ablation.pair_folds(groups, 0.25, 0, cover=True))
        self.assertEqual([r["training_pairs"] for r in folds], [4, 3, 2])
        self.assertEqual([r["groups_with_pairs"] for r in folds], [2, 2, 2])
        for row, call in zip(folds, fit.call_args_list):
            self.assertEqual({g.group_id for g in call.args[0]}, {"a", "b", "c"} - {row["held_out"]})

    def test_published_folds_match_summary_and_budgets(self):
        folds = pd.read_csv(ablation.OUT_DIR / "ablation_model_coverage_folds.csv")
        summary = pd.read_csv(ablation.OUT_DIR / "ablation_model_coverage.csv")
        self.assertEqual(len(folds), 300)
        self.assertFalse(folds.duplicated(["sampling", "ratio", "seed", "held_out"]).any())
        paired = folds[folds.ratio == 0.25].pivot(
            index=["seed", "held_out"], columns="sampling", values="training_pairs")
        self.assertEqual(len(paired), 60)
        self.assertTrue(paired.pool.eq(paired.cover).all())
        self.assertTrue(folds.loc[folds.sampling == "cover", "groups_with_pairs"].eq(19).all())
        self.assertTrue(folds.top1_hit.eq(folds.truth_rank == 1).all())
        self.assertTrue(folds.top3_hit.eq(folds.truth_rank <= 3).all())
        pd.testing.assert_frame_equal(ablation.summarize_coverage(folds), summary)
