"""Save paired client states at each personalization epoch."""
from pathlib import Path

import torch


def save_client_epoch(output, view, epoch, state):
    directory = Path(output) / 'client_epochs'
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({key: value.detach().cpu().clone() for key, value in state.items()},
               str(directory / ('%s_%02d.pth' % (view, epoch))))


def merge_client_epochs(output, source, epochs):
    output = Path(output)
    for epoch in range(1, epochs + 1):
        checkpoint = dict(source)
        checkpoint['clients'] = {
            view: torch.load(str(output / 'client_epochs' / ('%s_%02d.pth' % (view, epoch))), map_location='cpu')
            for view in ('Aerial', 'Ground')
        }
        checkpoint['personalization_epoch'] = epoch
        torch.save(checkpoint, str(output / ('epoch_%02d.pth' % epoch)))
