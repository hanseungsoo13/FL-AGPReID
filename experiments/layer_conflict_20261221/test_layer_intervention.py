import unittest
import torch
from layer_intervention import build_intervention, selected_blocks

class InterventionTest(unittest.TestCase):
 def test_selection(self):
  self.assertEqual(selected_blocks('early'),set(range(4)))
  self.assertEqual(selected_blocks('middle'),set(range(4,8)))
  self.assertEqual(selected_blocks('late'),set(range(8,12)))
  self.assertEqual(selected_blocks('all'),set(range(12)))
 def test_norm_and_untouched(self):
  base={'blocks.0.a':torch.tensor([0.,0.]), 'blocks.0.b':torch.tensor([0.]),'blocks.4.a':torch.tensor([0.,0.]),'norm.weight':torch.tensor([5.])}
  a={'blocks.0.a':torch.tensor([2.,1.]),'blocks.0.b':torch.tensor([2.]),'blocks.4.a':torch.tensor([1.,1.]),'norm.weight':torch.tensor([6.])}
  b={'blocks.0.a':torch.tensor([-1.,1.]),'blocks.0.b':torch.tensor([1.]),'blocks.4.a':torch.tensor([1.,2.]),'norm.weight':torch.tensor([8.])}
  post={k:(a[k]+b[k])/2 for k in base}
  new,meta=build_intervention(base,post,a,b,.5,.5,'early')
  self.assertTrue(torch.equal(new['blocks.4.a'],post['blocks.4.a']))
  self.assertTrue(torch.equal(new['norm.weight'],post['norm.weight']))
  before=torch.cat([post['blocks.0.a'],post['blocks.0.b']]).norm()
  after=torch.cat([new['blocks.0.a'],new['blocks.0.b']]).norm()
  self.assertAlmostEqual(before.item(),after.item(),places=6)
  self.assertFalse(torch.allclose(new['blocks.0.a'],post['blocks.0.a']))
  self.assertLess(meta['max_relative_norm_error'],1e-6)
 def test_non_float_untouched(self):
  x={'blocks.0.counter':torch.tensor(3)}
  out,_=build_intervention(x,x,x,x,.5,.5,'all')
  self.assertTrue(torch.equal(out['blocks.0.counter'],x['blocks.0.counter']))

if __name__=='__main__':unittest.main()
