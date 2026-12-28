import tempfile
import unittest
from pathlib import Path
from tools.eval_camera_fl import select_agreid_protocol


class ProtocolSelectionTest(unittest.TestCase):
    def test_selects_exact_paths_in_list_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'AG-ReID.v2'
            root.mkdir()
            q = [(str(root / 'query/a/one.jpg'), 1, 0, 'Aerial'),
                 (str(root / 'query/b/two.jpg'), 2, 0, 'Aerial')]
            g = [(str(root / 'gallery/c/three.jpg'), 1, 3, 'Ground')]
            listing = Path(tmp) / 'exp1_aerial_to_cctv.txt'
            listing.write_text('query/b/two.jpg\ngallery/c/three.jpg\nquery/a/one.jpg\n')
            self.assertEqual(select_agreid_protocol(root, listing, q, g), ([1, 0], [0]))

    def test_missing_protocol_entry_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'AG-ReID.v2'
            root.mkdir()
            listing = Path(tmp) / 'exp1.txt'
            listing.write_text('query/missing.jpg\ngallery/missing.jpg\n')
            with self.assertRaises(ValueError):
                select_agreid_protocol(root, listing, [], [])


if __name__ == '__main__':
    unittest.main()
