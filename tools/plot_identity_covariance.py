#!/usr/bin/env python3
"""Plot normalized covariance eigenvalue spectra from identity diagnostics."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with open(args.input) as f:
        result = json.load(f)
    categories = [('same_view_intra', 'Same-view intra-ID'), ('cross_view_intra', 'Cross-view intra-ID'), ('inter_id', 'Inter-ID centroids')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (key, title) in zip(axes, categories):
        for name, stats in result['models'].items():
            spectrum = np.asarray(stats[key]['eigenvalues'])
            ax.plot(np.arange(1, 101), spectrum[:100] / spectrum.sum(), label=name)
        ax.set_yscale('log'); ax.set(title=title, xlabel='Eigenvalue rank', ylabel='Fraction of total variance')
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout(); output = Path(args.output)
    fig.savefig(str(output.with_suffix('.png')), dpi=200)
    fig.savefig(str(output.with_suffix('.pdf')))
    print('Saved:', output, flush=True)


if __name__ == '__main__':
    main()
