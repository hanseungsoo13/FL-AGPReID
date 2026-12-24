"""Protect distinct legacy policies when reusing aggregation code."""
import pytest
import torch
from fastreid.federated.aggregation import weighted_average, weighted_average_first_buffer


def test_first_buffer_policy_keeps_first_counter_and_dtype():
    states = [{'x': torch.tensor([1.], dtype=torch.float64), 'count': torch.tensor(3)},
              {'x': torch.tensor([5.], dtype=torch.float64), 'count': torch.tensor(5)}]
    result = weighted_average_first_buffer(states, [1, 3])
    assert result['x'].dtype == torch.float64
    assert result['x'].item() == 4.
    assert result['count'].item() == 3


def test_fastreid_policy_rejects_divergent_counters():
    states = [{'count': torch.tensor(3)}, {'count': torch.tensor(5)}]
    with pytest.raises(ValueError, match='Non-floating buffer differs'):
        weighted_average(states, [1, 3])
