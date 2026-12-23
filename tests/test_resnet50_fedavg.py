"""Check the standalone ResNet experiment's checkpoint and data compatibility."""
from pathlib import Path
import torch
from fastreid.federated.resnet50_fedavg import Encoder, Images, load_splits, weighted_state


def test_model_matches_existing_checkpoint():
    checkpoint = Path('experiments/agreidv2_resnet50_fedavg_20261223/output/round_0010.pth')
    pretrained = Path('~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth').expanduser()
    if not checkpoint.exists() or not pretrained.exists():
        import pytest
        pytest.skip('Existing experiment artifacts are not available')
    model = Encoder(str(pretrained))
    model.load_state_dict(torch.load(str(checkpoint), map_location='cpu')['model'], strict=True)
    model.eval()
    with torch.no_grad():
        assert tuple(model(torch.zeros(2, 3, 256, 128)).shape) == (2, 512)


def test_camera_split_filters_test_ids_and_weighted_average(tmp_path):
    names = {'train_all': ['P1T1A1C0F1.jpg', 'P2T1A1C2F1.jpg'],
             'query': ['P1T1A1C0F2.jpg'], 'gallery': ['P1T1A1C2F3.jpg']}
    for split, paths in names.items():
        folder = tmp_path / split / 'images'
        folder.mkdir(parents=True)
        for name in paths:
            (folder / name).touch()
    groups, query, gallery = load_splits(str(tmp_path))
    assert list(groups) == [2]
    assert groups[2][0][1] == 2
    assert len(query) == len(gallery) == 1
    assert Images(groups[2], True).labels == {2: 0}
    assert weighted_state([{'x': torch.tensor([1.])}, {'x': torch.tensor([5.])}], [1, 3])['x'].item() == 4.0
