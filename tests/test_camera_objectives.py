import unittest
import torch
from fastreid.federated.camera_objectives import moon_loss, prototype_loss, relaxed_contrastive_loss

class CameraObjectiveTest(unittest.TestCase):
    def test_moon_favors_global(self):
        x = torch.tensor([[1., 0.]], requires_grad=True)
        loss = moon_loss(x, torch.tensor([[1., 0.]]), torch.tensor([[-1., 0.]]), 0.5)
        self.assertLess(loss.item(), 0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_local_prototype_contrast(self):
        x = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        p = torch.eye(2)
        good = prototype_loss(x, torch.tensor([0, 1]), p, 0.1)
        bad = prototype_loss(x, torch.tensor([1, 0]), p, 0.1)
        self.assertLess(good.item(), bad.item())
        good.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_rcl_finite_and_relaxes_close_pairs(self):
        x = torch.tensor([[1., 0.], [1., 0.01], [0., 1.], [0.01, 1.]], requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])
        plain = relaxed_contrastive_loss(x, labels, 0.1, 0.7, 0.)
        relaxed = relaxed_contrastive_loss(x, labels, 0.1, 0.7, 1.)
        self.assertGreater(relaxed.item(), plain.item())
        relaxed.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

if __name__ == '__main__': unittest.main()
