import math
import pytest
from fastreid.federated.runner import local_step_count, learning_rate_factor


def test_step_count_uses_dropped_partial_batch():
    assert local_step_count(10, 4, 3) == 6


@pytest.mark.parametrize('step', [0, 1, 2, 5, 9])
def test_schedule_matches_legacy_formula(step):
    total = 10
    warmup = max(1, int(total * .2))
    expected = (0.01 + 0.99 * step / warmup) if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    assert learning_rate_factor(step, total, .2) == expected
