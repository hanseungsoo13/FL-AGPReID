"""The legacy command delegates to the shared trainer without rewriting source."""
import sys
import yaml
import fastreid.federated.training as trainer
from view_trainer import main


def test_view_entry_uses_shared_trainer(tmp_path, monkeypatch):
    path = tmp_path / 'config.yml'
    settings = {'CLIENT_SPLIT': 'view', 'ROUNDS': 2, 'STOP_ROUND': 1}
    path.write_text(yaml.safe_dump(settings))
    called = []
    monkeypatch.setattr(trainer, 'train', lambda received: called.append(received))
    monkeypatch.setattr(sys, 'argv', ['view_trainer.py', '--config', str(path)])
    main()
    assert called == [settings]
