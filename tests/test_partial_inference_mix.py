import unittest
import torch
from experiments.partial_fedavg_20261222.evaluate_inference_mixing import build_mixed_states

class InferenceMixTest(unittest.TestCase):
    def test_weighted_mix_endpoints_and_shared_remainder(self):
        g={'blocks.0.w':torch.tensor([99.]),'blocks.6.w':torch.tensor([7.]),'norm.w':torch.tensor([3.])}
        a={'blocks.0.w':torch.tensor([0.]),'blocks.6.w':torch.tensor([11.]),'norm.w':torch.tensor([15.])}
        b={'blocks.0.w':torch.tensor([4.]),'blocks.6.w':torch.tensor([21.]),'norm.w':torch.tensor([25.])}
        for lam,wanta,wantb in [(0.,3.,3.),(.5,1.5,3.5),(1.,0.,4.)]:
            result=build_mixed_states(g,{'Aerial':a,'Ground':b},{'Aerial':1,'Ground':3},{0},lam)
            self.assertEqual(float(result['Aerial']['blocks.0.w']),wanta);self.assertEqual(float(result['Ground']['blocks.0.w']),wantb)
            for v in result:
                self.assertEqual(float(result[v]['blocks.6.w']),7.);self.assertEqual(float(result[v]['norm.w']),3.)
        self.assertEqual(float(g['blocks.0.w']),99.)

if __name__=='__main__':unittest.main()
