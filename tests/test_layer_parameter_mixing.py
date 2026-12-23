import unittest
import torch
from tools.cargo_layer_parameter_mixing import mix_state

class LayerParameterMixingTest(unittest.TestCase):
    def test_selected_blocks_only_and_endpoints(self):
        global_state={'blocks.0.w':torch.tensor([2.]),'blocks.6.w':torch.tensor([3.]),'norm.w':torch.tensor([4.])}
        aerial={k:torch.tensor([10.]) for k in global_state};ground={k:torch.tensor([20.]) for k in global_state}
        for alpha,want in [(1.,10.),(0.,20.),(.25,17.5)]:
            mixed=mix_state(global_state,aerial,ground,{0},alpha)
            self.assertEqual(mixed['blocks.0.w'].item(),want)
            self.assertEqual(mixed['blocks.6.w'].item(),3.)
            self.assertEqual(mixed['norm.w'].item(),4.)
        self.assertEqual(global_state['blocks.0.w'].item(),2.)

if __name__=='__main__':unittest.main()
