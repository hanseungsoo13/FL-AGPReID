import tempfile
import unittest
from pathlib import Path

from fastreid.data.datasets.agreidv2 import AGReIDV2, split_train_ids


class AGReIDV2Test(unittest.TestCase):
    def test_partition_and_protocols(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / 'AG-ReID_v2' / 'AG-ReID.v2'
            def image(split, pid, camera):
                track = f'P{pid:04d}T02220A0'
                path = base / split / track / f'{track}C{camera}F00001.jpg'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            for pid in (1, 2, 3):
                for camera in (0, 2, 3):
                    image('train_all', pid, camera)
            for split in ('query', 'gallery'):
                for camera in (0, 2, 3):
                    image(split, 3, camera)
            extra = base / 'train_all' / 'P0001T02220A0' / 'P0001T02220A0C0F00002Z.jpg'
            extra.touch()
            data = AGReIDV2(root=root, verbose=False)
            self.assertEqual({x[1] for x in data.train}, {1, 2})
            self.assertEqual({x[3] for x in data.train}, {'Aerial', 'Ground'})
            self.assertEqual(len(data.query), 3)
            train, val = split_train_ids(data.train, val_fraction=0.5, seed=42)
            self.assertFalse({x[1] for x in train} & {x[1] for x in val})
            self.assertEqual({x[1] for x in train} | {x[1] for x in val}, {1, 2})

if __name__ == '__main__':
    unittest.main()

class RetrievalTest(unittest.TestCase):
    def test_excludes_duplicate_and_reports_invalid_queries(self):
        import numpy as np
        from fastreid.federated.evaluation import retrieval_metrics
        q = [('same.jpg', 1, 0, 'Aerial'), ('missing.jpg', 4, 0, 'Aerial')]
        g = [('same.jpg', 1, 0, 'Aerial'), ('positive.jpg', 1, 2, 'Ground'), ('negative.jpg', 2, 2, 'Ground')]
        result = retrieval_metrics(np.array([[0., .2, .3], [0., .2, .3]]), q, g)
        self.assertEqual(result['valid_queries'], 1)
        self.assertEqual(result['invalid_queries'], 1)
        self.assertEqual(result['mAP'], 1.)

class AggregationTest(unittest.TestCase):
    def test_weighted_backbone_and_nonfloating_buffers(self):
        import torch
        from fastreid.federated.aggregation import weighted_average
        a = {'x': torch.tensor([1.]), 'n': torch.tensor(3)}
        b = {'x': torch.tensor([5.]), 'n': torch.tensor(3)}
        result = weighted_average([a, b], [1, 3])
        self.assertAlmostEqual(result['x'].item(), 4.)
        self.assertEqual(result['n'].item(), 3)
        self.assertEqual(a['x'].item(), 1.)

class CargoTest(unittest.TestCase):
    def test_camera_and_identity_parsing(self):
        from fastreid.federated.data import cargo_split
        with tempfile.TemporaryDirectory() as root:
            for camera in (1, 5, 6, 13):
                path = Path(root) / ('Cam%d' % camera) / ('Cam%d_day_123_7.jpg' % camera)
                path.parent.mkdir()
                path.touch()
            items = cargo_split(root)
            self.assertEqual({x[1] for x in items}, {123})
            self.assertEqual({x[2] for x in items if x[3] == 'Aerial'}, {0, 4})
            self.assertEqual({x[2] for x in items if x[3] == 'Ground'}, {5, 12})

class FullTrainingSplitTest(unittest.TestCase):
    def test_zero_validation_uses_all_ids(self):
        items = [('a.jpg', 1, 0, 'Aerial'), ('b.jpg', 2, 1, 'Ground')]
        train, validation = split_train_ids(items, val_fraction=0, seed=42, toy_ids=None)
        self.assertEqual(train, items)
        self.assertEqual(validation, [])

class DittoTest(unittest.TestCase):
    def test_backbone_penalty_and_gradient(self):
        import torch
        from fastreid.federated.ditto import backbone_penalty
        model = torch.nn.Linear(2, 1, bias=True)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[2., 4.]])); model.bias.fill_(10.)
        reference = {'weight': torch.tensor([[1., 2.]]), 'bias': torch.tensor([8.])}
        value = backbone_penalty(model, reference)
        self.assertAlmostEqual(value.item(), 4.5)
        value.backward()
        self.assertTrue(torch.equal(model.weight.grad, torch.tensor([[1., 2.]])))
        self.assertEqual(model.bias.grad.item(), 2.)

    def test_personal_budget_is_exact_with_odd_steps(self):
        from fastreid.federated.ditto import round_steps
        self.assertEqual(sum(round_steps(349, 10, i, 20) for i in range(20)), 3490)
        self.assertEqual([round_steps(3, 1, i, 2) for i in range(2)], [1, 2])

    def test_personal_sampler_does_not_change_global_numpy_rng(self):
        import numpy as np
        from fastreid.federated.ditto import PersonalIdentitySampler
        items = [('a', 1, 0, 'Aerial'), ('b', 1, 0, 'Aerial'), ('c', 2, 0, 'Aerial'), ('d', 2, 0, 'Aerial')]
        np.random.seed(17)
        expected = np.random.random(4)
        np.random.seed(17)
        iterator = iter(PersonalIdentitySampler(items, 4, 2, 42))
        [next(iterator) for _ in range(4)]
        np.testing.assert_array_equal(np.random.random(4), expected)

    def test_full_joint_configs_match_baseline_and_budget(self):
        import yaml
        from fastreid.federated.ditto import round_steps
        base = yaml.safe_load(Path('configs/Federated/cargo_full_fedavg_seed42_20261210.yml').read_text())
        for tag, value in [('0p1', .1), ('1p0', 1.), ('2p0', 2.)]:
            config = yaml.safe_load(Path('configs/Federated/cargo_full_ditto_joint_lambda_{}_seed42.yml'.format(tag)).read_text())
            for key in ('DATASET', 'DATA_ROOT', 'VDT_CONFIG', 'PRETRAIN', 'SEED', 'ROUNDS', 'LOCAL_EPOCHS', 'BATCH_SIZE', 'INSTANCES', 'LR', 'VAL_FRACTION', 'TOY_IDS'):
                self.assertEqual(config[key], base[key], key)
            self.assertEqual(config['METHOD'], 'ditto')
            self.assertEqual(config['DITTO_LAMBDA'], value)
            self.assertEqual(config['PERSONAL_EPOCHS'], 10)
            for steps in (349, 454):
                self.assertEqual(sum(round_steps(steps, 10, i, 20) for i in range(20)), steps * 10)
