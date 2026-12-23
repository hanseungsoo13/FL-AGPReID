import unittest
import torch
from tools.eval_local_aggregation import select_backbone

class SelectBackboneTest(unittest.TestCase):
    def test_selects_local_backbone_without_classifier(self):
        checkpoint={'global_backbone':{'weight':torch.tensor([9.])},'clients':{'Cam0':{'backbone.weight':torch.tensor([2.]),'heads.weight':torch.tensor([4.])}}}
        self.assertEqual(select_backbone(checkpoint, 'Cam0')['weight'].item(),2.)
        self.assertEqual(select_backbone(checkpoint, 'global')['weight'].item(),9.)
        with self.assertRaises(KeyError): select_backbone(checkpoint, 'Cam9')

if __name__=='__main__': unittest.main()
