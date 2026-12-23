import unittest
import numpy as np
from tools.analyze_camera_bias import summarize_query

class CameraBiasTest(unittest.TestCase):
    def test_exclusions_margins_and_gallery_composition(self):
        query = ('/q/duplicate.jpg', 1, 0, 'Aerial')
        gallery = [('/g/duplicate.jpg',1,0,'Aerial'), ('/g/a.jpg',1,2,'Ground'),
                   ('/g/b.jpg',2,0,'Aerial'), ('/g/c.jpg',3,2,'Ground'),
                   ('/g/d.jpg',1,0,'Aerial'), ('/g/e.jpg',4,3,'Ground')]
        similarities = np.array([1., .8, .9, .7, .95, .6])
        result = summarize_query(query, gallery, similarities)
        self.assertAlmostEqual(result['positive_cross_camera'], .8)
        self.assertAlmostEqual(result['same_camera_negative_margin'], -.1)
        self.assertAlmostEqual(result['cross_camera_negative_margin'], .1)
        self.assertEqual(result['pair_counts']['same_camera_positive'], 1)
        self.assertEqual(result['negative_pool_by_camera'], {'0': 1, '2': 1, '3': 1})
        self.assertEqual(result['top10_negative_by_camera'], {'0': 1, '2': 1, '3': 1})
        self.assertEqual(result['all']['rank1'], 0.)
        self.assertEqual(result['remove_same_camera']['rank1'], 1.)

    def test_missing_cross_positive_is_excluded_from_paired_protocol(self):
        result = summarize_query(('/q/z', 1, 0, 'Aerial'), [('/g/a', 2, 2, 'Ground')], np.array([.5]))
        self.assertIsNone(result['positive_cross_camera'])
        self.assertIsNone(result['all'])
        self.assertIsNone(result['remove_same_camera'])

if __name__ == '__main__': unittest.main()
