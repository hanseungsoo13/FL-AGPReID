import unittest
from tools.eval_fl import model_view_for_data


class ModelSelectionTest(unittest.TestCase):
    def test_default_view_and_fixed_client(self):
        for view in ('Aerial', 'Ground'):
            self.assertEqual(model_view_for_data(view, None), view)
            self.assertEqual(model_view_for_data(view, 'Aerial'), 'Aerial')
            self.assertEqual(model_view_for_data(view, 'Ground'), 'Ground')
