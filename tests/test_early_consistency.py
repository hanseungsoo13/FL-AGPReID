import unittest
import torch
from experiments.early_consistency_20261222.train_early_consistency import early_patch_tokens, patch_consistency_loss

class EarlyConsistencyTest(unittest.TestCase):
    def test_teacher_prefix_matches_full_forward_hook(self):
        class MockBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__();self.patch_embed=torch.nn.Identity();self.cls_token=torch.nn.Parameter(torch.zeros(1,1,3));self.pos_embed=torch.nn.Parameter(torch.zeros(1,3,3));self.cam_num=0;self.pos_drop=torch.nn.Identity();self.blocks=torch.nn.ModuleList([torch.nn.Linear(3,3) for _ in range(12)])
            def forward(self,x):
                x=torch.cat((self.cls_token.expand(len(x),-1,-1),self.patch_embed(x)),1)+self.pos_embed;x=self.pos_drop(x)
                for block in self.blocks:x=block(x)
                return x
        b=MockBackbone().eval();x=torch.randn(2,2,3);captured=[];h=b.blocks[5].register_forward_hook(lambda m,i,o:captured.append(o.detach().clone()))
        b(x);h.remove();torch.testing.assert_allclose(early_patch_tokens(b,x,6),captured[0][:,1:])
    def test_loss_patch_only_and_teacher_frozen(self):
        s=torch.tensor([[[1.,0.],[0.,1.]]],requires_grad=True);t=torch.tensor([[[1.,0.],[1.,0.]]],requires_grad=True)
        loss=patch_consistency_loss(s,t);self.assertAlmostEqual(loss.item(),.5,places=6);loss.backward();self.assertTrue(torch.isfinite(s.grad).all());self.assertIsNone(t.grad)
        with self.assertRaises(ValueError):patch_consistency_loss(s,t[:,:1])

if __name__=='__main__':unittest.main()
