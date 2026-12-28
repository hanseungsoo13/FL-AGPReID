import itertools
import unittest
from unittest import mock

from fastreid.data.samplers import InferenceSampler, TrainingSampler

COMM = 'fastreid.data.samplers.data_sampler.comm.'


def take(sampler, count):
    return [int(i) for i in itertools.islice(iter(sampler), count)]


def on_worker(rank, world_size, build):
    with mock.patch(COMM + 'get_rank', return_value=rank), \
            mock.patch(COMM + 'get_world_size', return_value=world_size):
        return build()


class SamplerTestCase(unittest.TestCase):
    def test_training_sampler_streams_full_permutations(self):
        # The stream is infinite, so only a fixed number of indices is read.
        indices = take(TrainingSampler(5, seed=42), 15)
        for start in range(0, 15, 5):
            self.assertEqual(sorted(indices[start:start + 5]), list(range(5)))
        self.assertEqual(indices, take(TrainingSampler(5, seed=42), 15))

    def test_training_sampler_without_shuffle_keeps_order(self):
        self.assertEqual(take(TrainingSampler(3, shuffle=False, seed=0), 7), [0, 1, 2, 0, 1, 2, 0])

    def test_training_sampler_workers_split_one_stream(self):
        full = take(TrainingSampler(5, seed=42), 10)
        for rank in range(2):
            sampler = on_worker(rank, 2, lambda: TrainingSampler(5, seed=42))
            self.assertEqual(take(sampler, 5), full[rank::2])

    def test_inference_sampler_covers_every_index_once(self):
        shards = [list(on_worker(rank, 3, lambda: InferenceSampler(7))) for rank in range(3)]
        self.assertEqual(shards, [[0, 1, 2], [3, 4, 5], [6]])


if __name__ == '__main__':
    unittest.main()
