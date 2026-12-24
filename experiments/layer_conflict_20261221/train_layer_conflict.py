#!/usr/bin/env python3
"""Train CARGO view-FedAvg with round-wise, norm-matched block conflict scaling."""
import argparse
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fastreid.federated.conflict_aggregation import conflict_aggregate




def install_trainer(settings):
    from fastreid.federated.training import train
    train(settings)


def main():
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    settings = yaml.safe_load(Path(args.config).read_text())
    if settings.get("METHOD") != "fedavg" or settings.get("CLIENT_SPLIT") != "view":
        raise ValueError("Expected two-view FedAvg settings")
    if settings.get("ROUNDS") != 60 or settings.get("CONFLICT_BETA") != 2:
        raise ValueError("Expected a 60-round beta=2 experiment")
    install_trainer(settings)


if __name__ == "__main__":
    main()
