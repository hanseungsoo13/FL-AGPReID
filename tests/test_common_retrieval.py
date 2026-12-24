"""The shared evaluator preserves the previous camera/view protocol."""
import numpy as np
from fastreid.federated.evaluation import compute


def test_same_camera_positive_excluded_but_distractor_retained():
    q = [('query.jpg', 1, 0, 'Aerial')]
    g = [('same.jpg', 1, 0, 'Aerial'), ('wrong.jpg', 2, 0, 'Aerial'),
         ('match.jpg', 1, 2, 'Ground')]
    qv = np.array([[1., 0.]], dtype=np.float32)
    gv = np.array([[1., 0.], [.99, .01], [.5, .5]], dtype=np.float32)
    result = compute(q, g, qv, gv, 'agreidv2')
    assert result['overall']['rank1'] == 0.
    assert result['overall']['mAP'] == .5
    assert result['view_protocols']['AG']['rank1'] == 1.
    assert result['camera_pairs']['Cam0-Cam2']['rank1'] == 1.
