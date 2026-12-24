#!/usr/bin/env python3
import argparse
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import yaml
from fastreid.federated.training import train
from fastreid.federated.config import validate_fastreid_settings
from fastreid.federated.resnet50_fedavg import validate_legacy_settings
from fastreid.federated.resnet_training import train as train_resnet

def train_from_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError('Expected a mapping of federated settings')
    backend = settings.get('BACKEND', 'fastreid')
    if backend == 'fastreid':
        return train(validate_fastreid_settings(settings))
    if backend == 'torchvision_resnet50':
        validate_legacy_settings(settings)
        return train_resnet(settings)
    raise ValueError('Unsupported BACKEND: {}'.format(backend))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sequential two-client VDT training; all settings are in YAML')
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f: settings = yaml.safe_load(f)
    train_from_settings(settings)
