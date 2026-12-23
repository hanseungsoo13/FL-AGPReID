import unittest
from collections import Counter
from mixed_split import mixed_clients

class SplitTest(unittest.TestCase):
    def test_invariants_and_determinism(self):
        items = [(f'{p}_{v}_{i}', p, i, v) for p, na, ng in [(1, 4, 6), (2, 1, 4), (3, 0, 3)] for v, n in [('Aerial', na), ('Ground', ng)] for i in range(n)]
        clients, audit = mixed_clients(items, 42)
        again, _ = mixed_clients(items, 42)
        self.assertEqual(clients, again)
        self.assertCountEqual(clients['Aerial'] + clients['Ground'], items)
        for v in ('Aerial', 'Ground'):
            self.assertEqual(Counter(x[1] for x in clients[v]), Counter(x[1] for x in items if x[3] == v))
        for v in ('Aerial', 'Ground'):
            self.assertEqual({x[3] for x in clients[v] if x[1] == 1}, {'Aerial', 'Ground'})
        self.assertEqual(audit['clients']['Aerial']['mixed_ids'], 1)
        self.assertEqual(audit['clients']['Ground']['mixed_ids'], 1)

if __name__ == '__main__': unittest.main()
