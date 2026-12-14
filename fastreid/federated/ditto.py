"""Ditto's squared L2 proximal objective for the shared backbone."""
import contextlib
import random
import numpy as np
import torch


def backbone_penalty(backbone, reference):
    params = dict(backbone.named_parameters())
    if params.keys() != reference.keys():
        raise ValueError('Reference parameters do not match the backbone')
    return sum((p.float() - reference[name].to(p.device).float()).square().sum()
               for name, p in params.items()) * 0.5


def round_steps(steps_per_epoch, personal_epochs, index, rounds):
    total = steps_per_epoch * personal_epochs
    return total * (index + 1) // rounds - total * index // rounds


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


def reference_parameters(backbone):
    return {name: p.detach().clone() for name, p in backbone.named_parameters()}


def log_penalty(model, loss_reid, penalty, weight, label):
    params = tuple(model.backbone.parameters())
    grads = torch.autograd.grad(loss_reid, params, retain_graph=True, allow_unused=True)
    norm = torch.sqrt(sum(g.detach().float().square().sum() for g in grads if g is not None))
    reg_norm = weight * torch.sqrt(2 * penalty.detach())
    print('{} reid={:.6f} reg={:.6f} weighted_reg={:.6f} reid_grad={:.6f} reg_grad={:.6f}'.format(
        label, loss_reid.item(), penalty.item(), weight * penalty.item(), norm.item(), reg_norm.item()), flush=True)

class PersonalIdentitySampler(torch.utils.data.Sampler):
    """FastReID's naive identity sampling with a private NumPy stream."""
    def __init__(self, items, batch_size, instances, seed):
        self.indices = {}
        for index, item in enumerate(items):
            self.indices.setdefault(item[1], []).append(index)
        self.ids = sorted(self.indices)
        self.per_batch = batch_size // instances
        self.instances = instances
        self.rng = np.random.RandomState(seed)

    def __iter__(self):
        while True:
            available = list(self.ids)
            groups = {}
            while len(available) >= self.per_batch:
                chosen = self.rng.choice(available, self.per_batch, replace=False).tolist()
                for pid in chosen:
                    if pid not in groups:
                        indices = list(self.indices[pid])
                        if len(indices) < self.instances:
                            indices = self.rng.choice(indices, self.instances, replace=True).tolist()
                        self.rng.shuffle(indices)
                        groups[pid] = indices
                    indices = groups[pid]
                    for _ in range(self.instances):
                        yield indices.pop(0)
                    if len(indices) < self.instances:
                        available.remove(pid)
