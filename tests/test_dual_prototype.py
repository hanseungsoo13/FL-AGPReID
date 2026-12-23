import unittest
import torch
from fastreid.federated.camera_objectives import dual_prototype_loss, prototype_loss, snapshot_view_teachers

class DualPrototypeTest(unittest.TestCase):
    def test_teacher_snapshot_is_previous_round_for_both_clients(self):
        initial={'weight':torch.tensor([0.])}
        states={'Aerial':{'backbone.weight':torch.tensor([1.])},'Ground':{'backbone.weight':torch.tensor([2.])}}
        first=snapshot_view_teachers(states,initial,0)
        self.assertEqual(first['Aerial']['weight'].item(),0.)
        self.assertEqual(first['Ground']['weight'].item(),0.)
        teachers=snapshot_view_teachers(states,initial,1)
        states['Aerial']={'backbone.weight':torch.tensor([9.])}
        self.assertEqual(teachers['Aerial']['weight'].item(),1.)
        self.assertEqual(teachers['Ground']['weight'].item(),2.)

    def test_loss_averages_independent_banks_and_freezes_them(self):
        x=torch.tensor([[1.,0.],[0.,1.]],requires_grad=True)
        p=torch.eye(2,requires_grad=True);q=torch.tensor([[.8,.2],[.1,.9]],requires_grad=True)
        labels=torch.tensor([0,1])
        loss=dual_prototype_loss(x,labels,p,q,.1)
        expected=(prototype_loss(x,labels,p.detach(),.1)+prototype_loss(x,labels,q.detach(),.1))/2
        torch.testing.assert_allclose(loss,expected)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all()); self.assertIsNone(p.grad); self.assertIsNone(q.grad)

if __name__=='__main__': unittest.main()
