import unittest
from view_trainer import adapt_source

class ViewTrainerTest(unittest.TestCase):
    def test_allow_view_without_changing_schedule(self):
        source = "if s['METHOD'] != 'fedavg' or s.get('CLIENT_SPLIT') != 'camera':\n    pass\nfor round_no in range(start_round, s['ROUNDS']):\n    pass\n"
        result = adapt_source(source)
        self.assertIn("s.get('CLIENT_SPLIT') not in ('camera', 'view')", result)
        self.assertIn("min(s['ROUNDS'], s['STOP_ROUND'])", result)
        self.assertNotIn("s['ROUNDS'] =", result)
    def test_reject_unexpected_source(self):
        with self.assertRaises(ValueError): adapt_source('pass')

if __name__ == '__main__': unittest.main()
