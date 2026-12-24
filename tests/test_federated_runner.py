"""Federated rounds and clients are executed sequentially in the supplied order."""
import pytest
from fastreid.federated.runner import run_rounds, run_clients


def test_rounds_and_clients_keep_order_and_stop():
    calls = []
    run_rounds(1, 4, lambda round_no: run_clients(['A', 'G'], lambda name: calls.append((round_no, name))))
    assert calls == [(1, 'A'), (1, 'G'), (2, 'A'), (2, 'G'), (3, 'A'), (3, 'G')]


def test_runner_does_not_swallow_client_failure():
    calls = []
    def client(name):
        calls.append(name)
        if name == 'G':
            raise ValueError('client failure')
    with pytest.raises(ValueError, match='client failure'):
        run_rounds(0, 2, lambda round_no: run_clients(['A', 'G', 'X'], client))
    assert calls == ['A', 'G']
