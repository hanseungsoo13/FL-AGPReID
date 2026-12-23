import unittest
import torch
from fastreid.federated.partial_aggregation import compose_client_backbone, aggregate_shared_backbone

class PartialFedAvgTest(unittest.TestCase):
    def setUp(self):
        self.initial={'blocks.0.w':torch.tensor([1.]),'blocks.5.w':torch.tensor([2.]),'blocks.6.w':torch.tensor([3.]),'blocks.11.w':torch.tensor([4.]),'patch_embed.w':torch.tensor([5.]),'norm.w':torch.tensor([6.])}
        self.local1={k:v+10 for k,v in self.initial.items()};self.local2={k:v+20 for k,v in self.initial.items()};self.local_blocks=set(range(6))
    def test_round_aggregation_and_next_round_initialization(self):
        shared=aggregate_shared_backbone(self.initial,[self.local1,self.local2],[1,3],self.local_blocks)
        for k in ('blocks.0.w','blocks.5.w'):
            torch.testing.assert_allclose(shared[k],self.initial[k])
        for k in ('blocks.6.w','blocks.11.w','patch_embed.w','norm.w'):
            torch.testing.assert_allclose(shared[k],self.initial[k]+17.5)
        for local in (self.local1,self.local2):
            combined=compose_client_backbone(shared,local,self.local_blocks)
            for k in ('blocks.0.w','blocks.5.w'):torch.testing.assert_allclose(combined[k],local[k])
            for k in ('blocks.6.w','blocks.11.w','patch_embed.w','norm.w'):torch.testing.assert_allclose(combined[k],shared[k])
    def test_missing_local_key_fails(self):
        bad=dict(self.local1);del bad['blocks.0.w']
        with self.assertRaises(ValueError):compose_client_backbone(self.initial,bad,self.local_blocks)

if __name__=='__main__': unittest.main()
