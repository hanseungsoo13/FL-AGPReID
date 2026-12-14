import unittest
import torch
from fastreid.federated.fedsupwa import dps_mask, suppress_update, softmax_weights, batch_map, update_statistics

class FedSupWATest(unittest.TestCase):
    def test_dps_constant_and_per_tensor(self):
        g={'x':torch.tensor([0.,0.,0.]),'constant':torch.tensor([2.,2.]),'integer':torch.tensor(4)}
        local={'x':torch.tensor([0.,1.,2.]),'constant':torch.tensor([3.,3.]),'integer':torch.tensor(5)}
        m=dps_mask(g,local,{'x','constant'})
        self.assertAlmostEqual(m['x'][0].item(),1.)
        self.assertLess(m['x'][2].item(),0.001)
        self.assertTrue(torch.equal(m['constant'],torch.ones(2)))
        self.assertNotIn('integer',m)
        out=suppress_update(g,local,m)
        self.assertAlmostEqual(out['x'][0].item(),0.)
        self.assertAlmostEqual(out['x'][1].item(),0.5,places=3)
        self.assertEqual(out['integer'].item(),5)

    def test_softmax_and_batch_map(self):
        w=softmax_weights([.3,.1])
        self.assertAlmostEqual(sum(w),1.)
        self.assertGreater(w[0],w[1])
        f=torch.tensor([[1.,0.],[.9,.1],[0.,1.],[.1,.9]])
        self.assertAlmostEqual(batch_map(f,torch.tensor([0,0,1,1])),1.)

    def test_delta_statistics(self):
        a={'x':torch.tensor([1.,0.])};b={'x':torch.tensor([0.,2.])};g={'x':torch.zeros(2)}
        result=update_statistics(g,[a,b],{'x'})
        self.assertAlmostEqual(result['norms'][0],1.)
        self.assertAlmostEqual(result['norms'][1],2.)
        self.assertAlmostEqual(result['cosine'],0.)

class FedAvgWeightsTest(unittest.TestCase):
    def test_equal_and_sample_weights(self):
        from fastreid.federated.aggregation import fedavg_weights
        self.assertEqual(fedavg_weights([2, 6], 'equal'), [1.0, 1.0])
        self.assertEqual(fedavg_weights([2, 6], 'samples'), [2, 6])
        with self.assertRaises(ValueError):
            fedavg_weights([2, 6], 'other')

class DPSAnalysisTest(unittest.TestCase):
    def test_masks_and_update_norms_by_block(self):
        from fastreid.federated.fedsupwa import dps_analysis
        g={'blocks.0.x':torch.tensor([0.,0.]), 'other':torch.tensor([0.])}
        raw=[{'blocks.0.x':torch.tensor([3.,4.]),'other':torch.tensor([0.])},
             {'blocks.0.x':torch.tensor([0.,2.]),'other':torch.tensor([0.])}]
        masks=[{'blocks.0.x':torch.tensor([1.,.5]),'other':torch.tensor([1.])},
               {'blocks.0.x':torch.tensor([0.,.5]),'other':torch.tensor([1.])}]
        out=dps_analysis(g,raw,masks,set(g),first_round=False)
        b=out['blocks']['blocks.0']
        self.assertAlmostEqual(b['mask_mae'],.5)
        self.assertAlmostEqual(b['mask_mean']['Aerial'],.75)
        self.assertAlmostEqual(b['update_norm_ratio']['Aerial'],(13.**.5)/5.)
        self.assertAlmostEqual(b['update_norm_ratio']['Ground'],.5)
        self.assertAlmostEqual(b['mask_cosine'],1/(5**.5))
        self.assertAlmostEqual(out['backbone']['mask_mean']['Aerial'],2.5/3.)
    def test_round_one_and_zero_update(self):
        from fastreid.federated.fedsupwa import dps_analysis
        g={'blocks.0.x':torch.zeros(2)}; raw=[g,g]
        out=dps_analysis(g,raw,[{},{}],set(g),first_round=True)
        self.assertIsNone(out['backbone']['mask_cosine'])
        self.assertIsNone(out['backbone']['mask_mae'])
        self.assertEqual(out['backbone']['mask_mean']['Aerial'],1.)
        self.assertIsNone(out['backbone']['update_norm_ratio']['Aerial'])
