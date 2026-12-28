import unittest

import torch

from fastreid.config import get_cfg
from fastreid.modeling.backbones import build_backbone


class MyTestCase(unittest.TestCase):
    def check_fusebn(self, depth):
        torch.manual_seed(0)
        cfg = get_cfg()
        cfg.MODEL.BACKBONE.NAME = 'build_repvgg_backbone'
        cfg.MODEL.BACKBONE.DEPTH = depth
        cfg.MODEL.BACKBONE.PRETRAIN = False
        model = build_backbone(cfg)
        # Give each BN non-trivial statistics; the defaults would hide fusion errors.
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.5, 2.0)
                torch.nn.init.uniform_(module.weight, 0.5, 1.5)
                torch.nn.init.uniform_(module.bias, -0.5, 0.5)
        model.double().eval()

        inputs = torch.randn(2, 3, 64, 32, dtype=torch.float64)
        with torch.no_grad():
            expected = model(inputs)
            model.deploy(mode=True)
            fused = model(inputs)

        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()))
        self.assertGreater(expected.abs().max().item(), 0)
        error = (fused - expected).abs().max() / expected.abs().max()
        self.assertLess(error.item(), 1e-6)

    def test_fusebn(self):
        self.check_fusebn('A0')

    def test_fusebn_with_groups(self):
        self.check_fusebn('B1g2')


if __name__ == '__main__':
    unittest.main()
