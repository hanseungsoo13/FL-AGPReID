from pathlib import Path

import yaml

from fastreid.federated.resnet50_fedavg import validate_legacy_settings


def test_centralized_config_preserves_original_settings_and_uses_new_output():
    old = yaml.safe_load(Path('configs/Federated/resnet50_methods/agreidv2_centralized.yml').read_text())
    new = yaml.safe_load(Path('configs/Federated/agreidv2_resnet50_centralized/train.yml').read_text())
    validate_legacy_settings(new)
    assert new['OUTPUT'] != old['OUTPUT']
    assert {k: v for k, v in new.items() if k != 'OUTPUT'} == {k: v for k, v in old.items() if k != 'OUTPUT'}
    for epoch in (150, 300):
        evaluation = yaml.safe_load(Path('configs/Federated/agreidv2_resnet50_centralized/eval_{:04}.yml'.format(epoch)).read_text())
        assert evaluation['CHECKPOINT'] == str(Path(new['OUTPUT']) / 'round_{:04}.pth'.format(epoch))
        assert Path(evaluation['OUTPUT']).parent == Path(new['OUTPUT'])
