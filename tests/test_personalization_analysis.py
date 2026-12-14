import unittest
import numpy as np
import torch
from fastreid.federated.analysis import parameter_drift, query_metrics, transitions


class AnalysisTest(unittest.TestCase):
    def test_layer_drift_uses_concatenated_norm(self):
        global_state={'blocks.0.a':torch.tensor([3.,4.]), 'blocks.0.b':torch.tensor([0.])}
        local_state={'blocks.0.a':torch.tensor([0.,0.]), 'blocks.0.b':torch.tensor([0.])}
        self.assertAlmostEqual(parameter_drift(global_state, local_state)['blocks.0'], 1.)

    def test_masks_and_ties(self):
        q=('same.jpg',1,0,'Aerial')
        gallery=[('same.jpg',1,0,'Aerial'),('other.jpg',1,0,'Aerial'),('p.jpg',1,1,'Aerial'),('n.jpg',2,1,'Aerial')]
        result=query_metrics(q,gallery,np.array([1.,.99,.5,.5]))
        self.assertEqual(result['positives'],1)
        self.assertEqual(result['negatives'],1)
        self.assertEqual(result['tie'],True)
        self.assertAlmostEqual(result['r1_margin'],0.)
        self.assertEqual(result['rank1'], True)  # same numpy argsort rule as existing evaluator

    def test_no_positive_and_transition(self):
        self.assertIsNone(query_metrics(('q',1,0,'Aerial'),[('g',2,1,'Ground')],np.array([.2])))
        self.assertEqual(transitions([True,False,True,False],[True,True,False,False]),{'preserved':1,'improved':1,'degraded':1,'unresolved':1})
