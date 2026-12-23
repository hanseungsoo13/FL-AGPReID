import unittest
import torch
from fastreid.federated.view_sam import cross_view_triplet, perturb_parameters, restore_parameters, trajectory_direction

class ViewSAMTest(unittest.TestCase):
    def test_trajectory_uses_previous_minus_current(self):
        now={'x':torch.tensor([3.,4.])}; prev={'x':torch.tensor([1.,1.])}
        torch.testing.assert_allclose(trajectory_direction(prev,now)['x'],torch.tensor([-2.,-3.]))

    def test_perturbation_norm_and_restoration(self):
        p=torch.nn.Parameter(torch.tensor([1.,2.])); original=p.detach().clone()
        saved=perturb_parameters({'x':p},{'x':torch.tensor([3.,4.])},.5)
        self.assertAlmostEqual(float((p-original).norm()),.5,places=6)
        restore_parameters({'x':p},saved)
        torch.testing.assert_allclose(p,original)

    def test_zero_direction_is_noop(self):
        p=torch.nn.Parameter(torch.tensor([1.])); saved=perturb_parameters({'x':p},{'x':torch.zeros(1)},.5)
        self.assertEqual(float(p),1.); restore_parameters({'x':p},saved)

    def test_oracle_triplet_uses_only_cross_view_pairs(self):
        x=torch.tensor([[0.,0.],[1.,0.],[0.2,0.],[2.,0.]],requires_grad=True)
        y=torch.tensor([0,1,0,1]); views=torch.tensor([0,0,1,1])
        loss=cross_view_triplet(x,y,views)
        self.assertTrue(torch.isfinite(loss));loss.backward();self.assertGreater(float(x.grad.norm()),0.)
        with self.assertRaises(ValueError): cross_view_triplet(x,y,torch.zeros(4,dtype=torch.long))

if __name__=='__main__': unittest.main()
