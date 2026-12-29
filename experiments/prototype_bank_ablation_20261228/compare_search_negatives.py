import csv,sys
from pathlib import Path
from collections import defaultdict
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
root=Path('experiments/cargo_five_metrics_20261228');out=Path('experiments/prototype_bank_ablation_20261228')
records,_,_=load_data({'DATA_ROOT':'/root/dataset/ReID/AG-ReID_v2/AG-ReID.v2','DATASET':'agreidv2'})
cams=sorted(set(r[2] for r in records));views=np.array([r[3] for r in records]);pids=np.array([int(r[1]) for r in records]);camarr=np.array([r[2] for r in records]); rows=[]
for rnd in (150,300):
 raw=np.load(root/('AGReID_Prototype_%d_train_raw.npy'%rnd));z=F.normalize(torch.tensor(raw,device='cuda'),dim=1)
 for cam in cams:
  qi=np.flatnonzero(camarr==cam);gi=np.flatnonzero(views!=views[qi[0]]);ids=np.unique(pids[qi]);loc={p:i for i,p in enumerate(ids)};labels=torch.tensor([loc[x] for x in pids[qi]],device='cuda');a=z[torch.tensor(qi,device='cuda')];sums=torch.zeros((len(ids),z.shape[1]),device='cuda');sums.index_add_(0,labels,torch.tensor(raw[qi],device='cuda'));counts=torch.bincount(labels,minlength=len(ids));proto=F.normalize(sums/counts[:,None],dim=1);g=z[torch.tensor(gi,device='cuda')];gpids=pids[gi];local_ids=set(ids.tolist()); overlap=outside=n=positive=0; per=[]
  for start in range(0,len(qi),64):
   q=a[start:start+64];y=pids[qi[start:start+64]];sim=q@proto.t();sim[torch.arange(len(q),device='cuda'),labels[start:start+len(q)]]=-float('inf');l=ids[sim.topk(10,dim=1).indices.cpu().numpy()];cross=q@g.T
   for i,pid in enumerate(y): cross[i,torch.tensor(gpids==pid,device='cuda')]=-float('inf')
   # Sort all candidate images: exact distinct-ID top 10, no fixed image cutoff.
   order=torch.argsort(cross,dim=1,descending=True).cpu().numpy()
   for i,order_i in enumerate(order):
    hard=[];seen=set()
    for idx in order_i:
     pid=int(gpids[idx])
     if pid==y[i] or pid in seen: continue
     seen.add(pid);hard.append(pid)
     if len(hard)==10:break
    hit=len(set(hard)&set(l[i].tolist()));outcount=sum(x not in local_ids for x in hard)
    overlap+=hit;outside+=outcount;n+=1;positive+=int(hit>0)
  row={'round':rnd,'camera':int(cam),'query_images':n,'overlap_per10':overlap/n,'overlap_fraction':overlap/(10*n),'cross_top10_outside_local_bank_fraction':outside/(10*n),'queries_with_any_overlap':positive/n};rows.append(row);print(row,flush=True)
with (out/'search_negative_overlap.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
