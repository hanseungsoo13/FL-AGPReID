import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from fastreid.data.build import fast_batch_collator
from fastreid.data.common import CommDataset


def to_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)


class CommDatasetTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # (person ID, camera, view); IDs and cameras are deliberately not contiguous.
        labels = [(30, 7, 'Aerial'), (10, 2, 'Ground'), (30, 2, 'Ground')]
        self.items = []
        for value, label in enumerate(labels, start=1):
            path = str(Path(folder.name) / '{}.png'.format(value))
            Image.new('RGB', (8, 16), (value, 0, 0)).save(path)
            self.items.append((path,) + label)

    def load(self, relabel):
        dataset = CommDataset(self.items, to_tensor, relabel=relabel)
        batch = next(iter(DataLoader(dataset, batch_size=3, collate_fn=fast_batch_collator)))
        return dataset, batch

    def test_training_batch_relabels_ids_and_cameras(self):
        dataset, batch = self.load(relabel=True)
        self.assertEqual((dataset.num_classes, dataset.num_cameras), (2, 2))
        self.assertEqual(tuple(batch['images'].shape), (3, 3, 16, 8))
        self.assertEqual(batch['images'][:, 0, 0, 0].tolist(), [1, 2, 3])
        self.assertEqual(batch['targets'].tolist(), [1, 0, 1])
        self.assertEqual(batch['camids'].tolist(), [1, 0, 0])

    def test_evaluation_batch_keeps_original_labels(self):
        _, batch = self.load(relabel=False)
        self.assertEqual(batch['targets'].tolist(), [30, 10, 30])
        self.assertEqual(batch['camids'].tolist(), [7, 2, 2])
        self.assertEqual(batch['viewids'], ['Aerial', 'Ground', 'Ground'])
        self.assertEqual(batch['img_paths'], [item[0] for item in self.items])


if __name__ == '__main__':
    unittest.main()
