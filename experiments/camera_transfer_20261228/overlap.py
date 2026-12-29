import sys, os, csv, json, itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
sys.path.insert(0, str(Path.cwd()))
from fastreid.federated.data import load_data
from fastreid.federated.resnet50_fedavg import Encoder
from fastreid.federated.checkpoints import load_checkpoint
from tools.eval_resnet50_fedavg import extract

OUT=Path('experiments/camera_transfer_20261228')
SPECS=[('FedAvg',Path('../../experiments/agreidv2_resnet50_fedavg_camera_triplet_300_seed42/output')),('Prototype',Path('logs/agreidv2_resnet50_camera_prototype_300_seed42')),('FedRCL',Path('logs/agreidv2_resnet50_camera_fedrcl_300_seed42'))]
_, ck=load_checkpoint(SPECS[0][1]/'round_0150.pth',expected='resnet')
train,q,g=load_data({'DATA_ROOT':ck['config']['DATA_ROOT'],'DATASET':'agreidv2'})
# Query and gallery sometimes contain duplicate images; use one copy per basename.
unique={}
for r in q+g: unique.setdefault(os.path.basename(r[0]),r)
splits={'train':train,'test':list(unique.values())}
print('DATA', {k:len(v) for k,v in splits.items()},flush=True)
all_rows=[]
for name,folder in SPECS:
 for rnd in (150,300):
  _,ck=load_checkpoint(folder/('round_%04d.pth'%rnd),expected='resnet')
  model=Encoder(str(Path(ck['config']['PRETRAIN']).expanduser()))
  model.load_state_dict(ck['model']); model.cuda().eval()
  for split,records in splits.items():
   print('EXTRACT',name,rnd,split,flush=True)
   v=extract(model,[x[:3] for x in records],torch.device('cuda:0'),64,4)
   np.save(OUT/('%s_%d_%s_features.npy'%(name,rnd,split)),v)
   by=defaultdict(list)
   for i,r in enumerate(records): by[(r[2],r[1])].append(i)
   cams=sorted(set(r[2] for r in records))
   for c1,c2 in itertools.combinations(cams,2):
    ids=sorted(set(pid for cam,pid in by if cam==c1)&set(pid for cam,pid in by if cam==c2))
    n=len(ids); k=min(10,n-1)
    if k<1: continue
    cent=[]
    for cam in (c1,c2):
     z=np.stack([v[by[(cam,p)]].mean(axis=0) for p in ids]); z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12); cent.append(z)
    rankings=[]
    for z in cent:
     sim=z@z.T; np.fill_diagonal(sim,-np.inf); rankings.append(np.argsort(-sim,axis=1)[:,:k])
    overlaps=np.array([len(set(a)&set(b)) for a,b in zip(*rankings)],dtype=float)
    expected=k*k/(n-1); obs=float(overlaps.mean()); frac=obs/k; baseline=expected/k
    row=dict(model=name,round=rnd,split=split,camera_a=c1,camera_b=c2,shared_ids=n,k=k,mean_overlap=obs,random_overlap=expected,overlap_fraction=frac,random_fraction=baseline,adjusted_fraction=(frac-baseline)/(1-baseline) if baseline<1 else None)
    all_rows.append(row); print('OVERLAP',json.dumps(row),flush=True)
   del v
  del model,ck
  torch.cuda.empty_cache()
with (OUT/'overlap.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
print('OVERLAP_DONE',flush=True)
