import unittest
import numpy as np

from fastreid.federated.identity_analysis import sample_pairs, linear_cka, nearest_margin, retrieval_diagnostics


class IdentityAnalysisTest(unittest.TestCase):
    def test_sampled_pairs_match_labels_views_and_are_distinct(self):
        labels = np.array([1, 1, 1, 1, 2, 2, 2, 2])
        views = np.array(['Aerial', 'Aerial', 'Ground', 'Ground'] * 2)
        pairs = sample_pairs(labels, views, 100, seed=42)
        for name, (i, j) in pairs.items():
            self.assertTrue(np.all(i != j))
            self.assertTrue(np.all((labels[i] == labels[j]) == name.endswith('positive')))
            self.assertTrue(np.all((views[i] == views[j]) == name.startswith('same')))

    def test_cka_is_one_for_identical_and_orthogonally_rotated_features(self):
        x = np.random.RandomState(2).normal(size=(20, 4))
        q, _ = np.linalg.qr(np.random.RandomState(3).normal(size=(4, 4)))
        self.assertAlmostEqual(linear_cka(x, x @ q), 1.0, places=6)

    def test_margin_uses_nearest_positive_and_negative(self):
        self.assertAlmostEqual(nearest_margin(np.array([.9, .4, .8]), np.array([True, True, False])), .1)

    def test_retrieval_margin_and_rank_ignore_filtered_candidates(self):
        result = retrieval_diagnostics(np.array([.99, .9, .8, .7]),
                                       np.array([True, True, False, True]),
                                       np.array([False, True, True, True]))
        self.assertAlmostEqual(result['margin'], .1)
        self.assertEqual(result['rank1'], 1.)
        self.assertAlmostEqual(result['mAP'], (1. + 2. / 3.) / 2.)


if __name__ == '__main__':
    unittest.main()
