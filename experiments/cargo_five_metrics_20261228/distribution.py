import sys,csv,json,itertools
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
OUT=Path('experiments/cargo_five_metrics_20261228');camera_rows=[];summary=[];shared=[];hist=[]
for dataset,root in [('CARGO','/root/dataset/ReID/CARGO'),('AG-ReIDv2','/root/dataset/ReID/AG-ReID_v2/AG-ReID.v2')]:
 tr,q,g=load_data({'DATASET':'cargo' if dataset=='CARGO' else 'agreidv2','DATA_ROOT':root})
 for split,recs in [('train',tr),('test_query_gallery',q+g)]:
  cams=defaultdict(Counter);idcams=defaultdict(set);idviews=defaultdict(set)
  for _,pid,cam,view in recs:cams[cam][pid]+=1;idcams[pid].add(cam);idviews[pid].add(view)
  both=sum(len(v)==2 for v in idviews.values());ns=[len(v) for v in idcams.values()]
  summary.append(dict(dataset=dataset,split=split,images=len(recs),ids=len(idcams),mean_cameras=float(np.mean(ns)),median_cameras=float(np.median(ns)),both_view_ids=both,both_view_pct=100*both/len(ns)))
  for n,num in sorted(Counter(ns).items()):hist.append(dict(dataset=dataset,split=split,cameras=n,ids=num))
  for cam,counts in sorted(cams.items()):camera_rows.append(dict(dataset=dataset,split=split,camera=cam+1 if dataset=='CARGO' else cam,view=('Aerial' if (cam<5 if dataset=='CARGO' else cam==0) else 'Ground'),images=sum(counts.values()),ids=len(counts),median_images_per_id=float(np.median(list(counts.values())))))
  for a,b in itertools.combinations(sorted(cams),2):shared.append(dict(dataset=dataset,split=split,camera_a=a+1 if dataset=='CARGO' else a,camera_b=b+1 if dataset=='CARGO' else b,shared_ids=len(set(cams[a])&set(cams[b]))))
  print('SUMMARY',summary[-1],flush=True)
for name,rows in [('distribution_summary.csv',summary),('camera_counts.csv',camera_rows),('camera_count_histogram.csv',hist),('shared_id_counts.csv',shared)]:
 with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
