import tempfile
import unittest
from pathlib import Path

import torch

from fastreid.federated.snapshots import save_client_epoch, merge_client_epochs


class SnapshotTest(unittest.TestCase):
    def test_each_epoch_contains_both_corresponding_clients(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for epoch in (1, 2):
                for view, offset in [('Aerial', 0), ('Ground', 10)]:
                    save_client_epoch(root, view, epoch, {'value': torch.tensor(epoch + offset)})
            merge_client_epochs(root, {'settings': {'seed': 42}, 'clients': {}}, 2)
            for epoch in (1, 2):
                result = torch.load(str(root / ('epoch_%02d.pth' % epoch)), map_location='cpu')
                self.assertEqual(result['clients']['Aerial']['value'].item(), epoch)
                self.assertEqual(result['clients']['Ground']['value'].item(), epoch + 10)
                self.assertEqual(result['settings']['seed'], 42)


if __name__ == '__main__':
    unittest.main()
