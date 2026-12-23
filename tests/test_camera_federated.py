import unittest
from fastreid.federated.data import camera_clients


class CameraClientsTest(unittest.TestCase):
    def test_groups_by_original_zero_based_camera_id(self):
        data = [('a', 1, 0, 'Aerial'), ('b', 1, 5, 'Ground'), ('c', 2, 0, 'Aerial')]
        groups = camera_clients(data)
        self.assertEqual(list(groups), ['Cam1', 'Cam6'])
        self.assertEqual(groups['Cam1'], [data[0], data[2]])
        self.assertEqual(groups['Cam6'], [data[1]])

    def test_agreid_preserves_native_camera_labels(self):
        data = [('a', 1, 0, 'Aerial'), ('b', 2, 2, 'Ground'), ('c', 3, 3, 'Ground')]
        self.assertEqual(list(camera_clients(data, 'agreidv2')), ['Cam0', 'Cam2', 'Cam3'])

    def test_rejects_empty_data(self):
        with self.assertRaises(ValueError):
            camera_clients([])


if __name__ == '__main__':
    unittest.main()
