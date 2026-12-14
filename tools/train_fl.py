#!/usr/bin/env python3
import argparse
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import yaml
from fastreid.federated.training import train

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sequential two-client VDT training; all settings are in YAML')
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f: settings = yaml.safe_load(f)
    train(settings)
