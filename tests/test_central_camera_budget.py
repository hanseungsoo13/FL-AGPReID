import unittest
from tools.train_centralized import training_steps

class CentralCameraBudgetTest(unittest.TestCase):
    def test_camera_budget_matches_sum_of_local_batches(self):
        items = [('p', 1, cam, view) for cam, view, count in [(0, 'Aerial', 130), (2, 'Ground', 130), (3, 'Ground', 70)] for _ in range(count)]
        self.assertEqual(training_steps(items, {'BATCH_SIZE': 64, 'MATCH_CAMERA_UPDATES': True}), 5)

    def test_original_default_retains_view_budget_validation(self):
        items = [('p', 1, cam, view) for cam, view, count in [(0, 'Aerial', 100), (2, 'Ground', 100)] for _ in range(count)]
        with self.assertRaises(ValueError): training_steps(items, {'BATCH_SIZE': 64})

if __name__ == '__main__': unittest.main()
