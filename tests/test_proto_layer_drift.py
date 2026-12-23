import unittest
import torch
from tools.cargo_proto_layer_drift import feature_drifts

class FeatureDriftTest(unittest.TestCase):
    def test_patch_and_cls_cosine_distance(self):
        a=torch.tensor([[[1.,0.],[1.,0.],[0.,1.]]]);b=torch.tensor([[[0.,1.],[1.,0.],[1.,0.]]])
        cls,patch=feature_drifts(a,b)
        self.assertAlmostEqual(cls.item(),1.);self.assertAlmostEqual(patch.item(),.5)
    def test_identical_is_zero_and_shapes_checked(self):
        x=torch.randn(3,4,5);c,p=feature_drifts(x,x)
        self.assertLess(float(c.abs().max()),1e-6);self.assertLess(float(p.abs().max()),1e-6)
        with self.assertRaises(ValueError):feature_drifts(x,x[:,:3])

if __name__=='__main__':unittest.main()
