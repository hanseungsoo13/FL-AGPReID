"""Legacy MEDA logits augmentation and covariance-based client weighting."""
import torch


def augmented_logits(logits, weight, labels, covariance, scale=1.0):
    # Original MEDA code applies 0.5 * (w_j - w_y)^T Cov (w_j - w_y).
    weight = weight.detach()  # Upstream obtains classifier weights from state_dict().
    diff = weight.unsqueeze(0) - weight[labels].unsqueeze(1)
    return logits + 0.5 * scale * torch.einsum('nci,ij,ncj->nc', diff, covariance, diff)


def covariance_max_eigenvalue(centered):
    # The nonzero eigenvalues of X.T @ X and X @ X.T are identical.  The
    # latter is batch-size square and avoids decomposing a singular 512x512
    # covariance matrix for a batch of 32.
    x = centered.detach().to(device='cpu', dtype=torch.float64)
    if x.ndim != 2 or x.shape[0] < 2 or not torch.isfinite(x).all():
        raise ValueError('Invalid or non-finite centered features for covariance')
    gram = x @ x.T / (x.shape[0] - 1)
    if not torch.isfinite(gram).all():
        raise ValueError('Non-finite covariance Gram matrix')
    return max(float(torch.linalg.eigvalsh(gram).max()), 0.)
