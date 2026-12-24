"""Check optimized evaluation against query-wise legacy retrieval metrics."""
import numpy as np
from fastreid.federated.evaluation import retrieval_metrics
from tools.eval_camera_fl_fast import compute


def test_all_view_and_camera_metrics_match_legacy():
    query = [('q0.jpg', 1, 0, 'Aerial'), ('q1.jpg', 2, 2, 'Ground')]
    gallery = [('g0.jpg', 1, 2, 'Ground'), ('g1.jpg', 2, 0, 'Aerial'),
               ('g2.jpg', 9, 0, 'Aerial'), ('g3.jpg', 2, 3, 'Ground'),
               ('g4.jpg', 1, 0, 'Aerial'), ('g5.jpg', 9, 2, 'Ground')]
    q = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    g = np.array([[.9, .1], [.1, .9], [.8, .2], [.2, .8], [.95, .05], [.7, .3]], dtype=np.float32)
    result = compute(query, gallery, q, g, 'agreidv2')
    for key, qview, gview in [('AA','Aerial','Aerial'), ('GG','Ground','Ground'),
                               ('AG','Aerial','Ground'), ('GA','Ground','Aerial')]:
        qi = [i for i, item in enumerate(query) if item[3] == qview]
        gi = [i for i, item in enumerate(gallery) if item[3] == gview]
        reference = retrieval_metrics(1 - q[qi] @ g[gi].T, [query[i] for i in qi], [gallery[i] for i in gi])
        assert result['view_protocols'][key] == reference
    assert result['overall'] == retrieval_metrics(1 - q @ g.T, query, gallery)
    for query_camera in (0, 2):
        for gallery_camera in (0, 2, 3):
            if query_camera == gallery_camera:
                continue
            qi = [i for i, item in enumerate(query) if item[2] == query_camera]
            gi = [i for i, item in enumerate(gallery) if item[2] == gallery_camera]
            reference = retrieval_metrics(1 - q[qi] @ g[gi].T, [query[i] for i in qi], [gallery[i] for i in gi])
            assert result['camera_pairs']['Cam{}-Cam{}'.format(query_camera, gallery_camera)] == reference
