import unittest
import numpy as np
from fastreid.federated.feature_space import select_test_samples, cross_view_metrics

class FeatureSpaceAnalysisTest(unittest.TestCase):
    def test_selection_is_deterministic_balanced_and_deduplicates(self):
        samples=[]
        for pid in (1, 2, 3):
            for view, camera in [('Aerial',0),('Ground',5)]:
                for i in range(3):
                    path='/query/{}_{}_{}.jpg'.format(pid,view,i)
                    samples.append((path,pid,camera,view))
                    samples.append((path.replace('/query/','/gallery/'),pid,camera,view))
        a=select_test_samples(samples,2,2,2,42)
        self.assertEqual(a,select_test_samples(list(reversed(samples)),2,2,2,42))
        self.assertEqual(len(a),8)
        for pid in {x[1] for x in a}:
            self.assertEqual(sum(x[1]==pid and x[3]=='Aerial' for x in a),2)
            self.assertEqual(sum(x[1]==pid and x[3]=='Ground' for x in a),2)
    def test_metrics_in_original_feature_space(self):
        f=np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
        labels=np.array([1,1,2,2]);views=np.array(['Aerial','Ground','Aerial','Ground'])
        x=cross_view_metrics(f,labels,views)
        self.assertAlmostEqual(x['positive_similarity'],1.)
        self.assertAlmostEqual(x['negative_similarity'],0.)
        self.assertAlmostEqual(x['cross_view_margin'],1.)
        self.assertAlmostEqual(x['same_id_centroid_distance'],0.)
        self.assertEqual(x['positive_pairs'],2)
        self.assertEqual(x['negative_pairs'],2)
    def test_missing_cross_view_positive_is_rejected(self):
        with self.assertRaises(ValueError):
            cross_view_metrics(np.eye(2),np.array([1,2]),np.array(['Aerial','Ground']))

class FullFeatureSpaceTest(unittest.TestCase):
    def test_full_metrics_match_brute_force_with_unbalanced_ids(self):
        from fastreid.federated.feature_space import full_cross_view_metrics
        x=np.array([[1.,0.],[.8,.6],[0.,1.],[1.,0.],[0.,1.],[0.,1.]])
        y=np.array([1,1,2,1,2,2]);v=np.array(['Aerial']*3+['Ground']*3)
        got=full_cross_view_metrics(x,y,v)
        expected=cross_view_metrics(x,y,v)
        for key in ('positive_similarity','negative_similarity','cross_view_margin','same_id_centroid_distance','positive_pairs','negative_pairs'):
            self.assertAlmostEqual(got['pair_weighted'][key],expected[key])
        self.assertAlmostEqual(got['identity_weighted']['positive_similarity'],.95)
        self.assertAlmostEqual(got['identity_weighted']['negative_similarity'],.15)
        self.assertEqual(got['identity_weighted']['positive_ids'],2)
        self.assertEqual(got['identity_weighted']['negative_id_pairs'],2)
