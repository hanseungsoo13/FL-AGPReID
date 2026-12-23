#!/usr/bin/env python3
"""Collect finished beta ablations; report missing runs rather than hiding them."""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='logs/cargo_beta_analysis_20261221');args=ap.parse_args()
    root=Path(args.root);rows=[]
    for method in ('baseline','prototype'):
        for rnd in (20,40):
            folder=root/('{}_base{}'.format(method,rnd));basefile=folder/'base.json'
            if not basefile.exists(): print(method,rnd,'base pending');continue
            base=json.loads(basefile.read_text())['retrieval']
            for path in sorted(folder.glob('beta_*.json')):
                d=json.loads(path.read_text());r=d['retrieval']; views=r['view_protocols']; bv=base['view_protocols']
                same=(views['AA']['mAP']+views['GG']['mAP'])/2;cross=(views['AG']['mAP']+views['GA']['mAP'])/2
                bsame=(bv['AA']['mAP']+bv['GG']['mAP'])/2;bcross=(bv['AG']['mAP']+bv['GA']['mAP'])/2
                rows.append([method,rnd,d['beta'],d['mode'],r['overall']['mAP']*100,*[views[k]['mAP']*100 for k in ('AA','GG','AG','GA')],(same-bsame)*100,(cross-bcross)*100])
            print(method,rnd,'completed',len(list(folder.glob('beta_*.json'))),'of 13')
    if rows:
        output=root/'beta_comparison_partial_or_complete.csv'
        with output.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['method','base_round','beta','mode','all_mAP_percent','AA_mAP_percent','GG_mAP_percent','AG_mAP_percent','GA_mAP_percent','same_view_mean_change_pp','cross_view_mean_change_pp']);w.writerows(rows)
        print('Saved',output)

if __name__=='__main__':main()
