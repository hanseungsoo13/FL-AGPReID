"""Keep optional validation from changing the training random streams."""
import contextlib
import random

import numpy as np
import torch


@contextlib.contextmanager
def preserve_rng():
    py = random.getstate(); np_state = np.random.get_state(); cpu = torch.get_rng_state()
    cuda_device = torch.cuda.current_device() if torch.cuda.is_initialized() else None
    cuda = torch.cuda.get_rng_state(cuda_device) if cuda_device is not None else None
    try:
        yield
    finally:
        random.setstate(py); np.random.set_state(np_state); torch.set_rng_state(cpu)
        if cuda is not None: torch.cuda.set_rng_state(cuda, cuda_device)
