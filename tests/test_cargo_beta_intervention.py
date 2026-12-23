import unittest
import torch
from tools.cargo_beta_intervention import intervention

class BetaTest(unittest.TestCase):
    def test_beta_one_preserves_full_including_neutral(self):
        a=torch.tensor([2.,3.,0.,-1.]); b=torch.tensor([1.,-1.,4.,-2.])
        self.assertTrue(torch.allclose(intervention(a,b,.25,.75,1.,'raw',1.), .25*a+.75*b))
    def test_beta_zero_and_control(self):
        a=torch.tensor([2.,3.,0.]);b=torch.tensor([1.,-2.,4.])
        expected=torch.tensor([1.25,0.,3.]);u=intervention(a,b,.25,.75,0.,'raw',1.)
        self.assertTrue(torch.allclose(u,expected))
        self.assertTrue(torch.allclose(intervention(a,b,.25,.75,0.,'norm_matched',2.),expected*2))
        self.assertTrue(torch.allclose(intervention(a,b,.25,.75,0.,'scale_control',2.),(.25*a+.75*b)*2))

if __name__=='__main__': unittest.main()
