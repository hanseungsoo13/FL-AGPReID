"""Round and local-step scheduling for federated training."""
import math


def local_step_count(sample_count, batch_size, local_epochs):
    """Return the legacy number of full-batch updates in a local round."""
    return (sample_count // batch_size) * local_epochs


def learning_rate_factor(step, total_steps, warmup_fraction):
    """Return the legacy linear-warmup and cosine learning-rate multiplier."""
    warmup = max(1, int(total_steps * warmup_fraction))
    if step < warmup:
        return 0.01 + 0.99 * step / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))


def run_rounds(start_round, stop_round, run_round):
    """Execute communication rounds in order, propagating failures."""
    for round_number in range(start_round, stop_round):
        run_round(round_number)


def run_clients(clients, run_client):
    """Execute the participating clients in their existing order."""
    for client in clients:
        run_client(client)
