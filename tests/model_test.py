import unittest

import torch

from fastreid.config import get_cfg
from fastreid.layers import IBN, SELayer
from fastreid.modeling.backbones import build_resnet_backbone


class ResNetBackboneTestCase(unittest.TestCase):
    def build(self, ibn, se):
        cfg = get_cfg()
        cfg.MODEL.BACKBONE.DEPTH = '101x'
        cfg.MODEL.BACKBONE.LAST_STRIDE = 1
        cfg.MODEL.BACKBONE.WITH_IBN = ibn
        cfg.MODEL.BACKBONE.WITH_SE = se
        cfg.MODEL.BACKBONE.PRETRAIN = False
        return build_resnet_backbone(cfg)

    def test_se_resnet101_ibn(self):
        model = self.build(ibn=True, se=True).eval()
        self.assertEqual([len(getattr(model, 'layer%d' % i)) for i in (1, 2, 3, 4)], [3, 4, 23, 3])
        self.assertTrue(any(isinstance(m, IBN) for m in model.modules()))
        self.assertTrue(any(isinstance(m, SELayer) for m in model.modules()))
        with torch.no_grad():
            features = model(torch.randn(2, 3, 64, 32))
        self.assertEqual(tuple(features.shape), (2, 2048, 4, 2))
        self.assertTrue(torch.isfinite(features).all())

    def test_plain_resnet101_has_no_ibn_or_se(self):
        model = self.build(ibn=False, se=False)
        self.assertFalse(any(isinstance(m, (IBN, SELayer)) for m in model.modules()))


if __name__ == '__main__':
    unittest.main()
