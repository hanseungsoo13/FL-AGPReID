import unittest

import torch
from torch import nn

from fastreid.config import get_cfg
from fastreid.solver import build_lr_scheduler


def learning_rates(scheduler, optimizer, steps):
    rates = []
    for _ in range(steps):
        rates.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    return rates


class LRSchedulerTestCase(unittest.TestCase):
    def setUp(self):
        self.cfg = get_cfg()
        self.cfg.SOLVER.MAX_EPOCH = 50
        self.cfg.SOLVER.STEPS = [20, 40]
        self.cfg.SOLVER.GAMMA = 0.1
        self.cfg.SOLVER.WARMUP_ITERS = 10
        self.cfg.SOLVER.WARMUP_FACTOR = 0.1
        self.cfg.SOLVER.WARMUP_METHOD = 'linear'

    def build(self):
        optimizer = torch.optim.SGD(nn.Linear(10, 10).parameters(), lr=1.0)
        return build_lr_scheduler(self.cfg, optimizer, iters_per_epoch=10), optimizer

    def test_warmup_rises_linearly_to_base_lr(self):
        schedulers, optimizer = self.build()
        rates = learning_rates(schedulers['warmup_sched'], optimizer, 13)
        for i, rate in enumerate(rates):
            self.assertAlmostEqual(rate, min(1.0, 0.1 + 0.09 * i))

    def test_multistep_decays_at_milestones(self):
        self.cfg.SOLVER.WARMUP_ITERS = 0
        schedulers, optimizer = self.build()
        self.assertNotIn('warmup_sched', schedulers)
        rates = learning_rates(schedulers['lr_sched'], optimizer, 50)
        for epoch, rate in enumerate(rates):
            self.assertAlmostEqual(rate, 1.0 if epoch < 20 else 0.1 if epoch < 40 else 0.01)

    def test_cosine_reaches_minimum_after_warmup_epochs(self):
        self.cfg.SOLVER.SCHED = 'CosineAnnealingLR'
        self.cfg.SOLVER.ETA_MIN_LR = 0.01
        schedulers, optimizer = self.build()
        # Ten warmup iterations take one of the 50 epochs.
        self.assertEqual(schedulers['lr_sched'].T_max, 49)
        optimizer.param_groups[0]['lr'] = 1.0
        rates = learning_rates(schedulers['lr_sched'], optimizer, 50)
        self.assertAlmostEqual(rates[0], 1.0)
        self.assertAlmostEqual(rates[-1], 0.01)
        self.assertEqual(rates, sorted(rates, reverse=True))


if __name__ == '__main__':
    unittest.main()
