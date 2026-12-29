import sys, os, csv, time, itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
from fastreid.federated.resnet50_fedavg import Encoder
from fastreid.federated.checkpoints import load_checkpoint
from tools.eval_resnet50_fedavg import extract
O=Path('experiments/camera_transfer_20261228')
specs=[('FedAvg',Path('../../experiments/agreidv2_resnet50_fedavg_camera_triplet_300_seed42/output')),('Prototype',Path('logs/agreidv2_resnet50_camera_prototype_300_seed42')),('FedRCL',Path('logs/agreidv2_resnet50_camera_fedrcl_300_seed42'))]
_,ck=load_checkpoint(specs[0][1]/'round_0150.pth',expected='resnet')
train,q,g=load_data({'DATA_ROOT':ck['config']['DATA_ROOT'],'DATASET':'agreidv2'})
unique={}
for r in q+g: unique.setdefault(os.path.basename(r[0]),r)
splits={'train':train,'test':list(unique.values())}
by={}
for split,records in splits.items():
 by[split]=defaultdict(list)
 for i,r in enumerate(records): by[split][(r[2],r[1])].append(i)

def ids_for(split,source,target):
 d=by[split]
 return sorted({pid for c,pid in d if c==source}&{pid for c,pid in d if c==target and len(d[(c,pid)])>=2})

def stats(vec,split,cam,ids):
 d=by[split]; sums=np.stack([vec[d[(cam,p)]].sum(axis=0) for p in ids]); ns=np.array([len(d[(cam,p)]) for p in ids],dtype=float)
 means=sums/ns[:,None]; within=(ns*ns-(sums*sums).sum(axis=1))/(ns*(ns-1))
 return means,within

def separation(vec,split,cam,ids):
 m,w=stats(vec,split,cam,ids); return 1-m@m.T-(w[:,None]+w[None,:])/2

def hard_pairs(mat):
 n=len(mat); a=mat.copy(); np.fill_diagonal(a,np.inf); k=min(10,n-1)
 pairs=set()
 for i in range(n):
  for j in np.argpartition(a[i],k-1)[:k]: pairs.add(tuple(sorted((i,int(j)))))
 return np.array(sorted(pairs),dtype=int)

def match_bins(t,u,nt,nu,seed=42):
 lo=max(t.min(),u.min()); hi=min(t.max(),u.max())
 if hi<=lo: raise ValueError('No common baseline difficulty range')
 edges=np.linspace(lo,hi,21); rng=np.random.RandomState(seed); ta=[]; ua=[]
 for b in range(20):
  x=np.flatnonzero((t>=edges[b]) & (t<edges[b+1] if b<19 else t<=edges[b+1])); y=np.flatnonzero((u>=edges[b]) & (u<edges[b+1] if b<19 else u<=edges[b+1])); count=min(len(x),len(y))
  if count:
   ta.extend(rng.choice(x,count,replace=False)); ua.extend(rng.choice(y,count,replace=False))
 return np.array(ta,dtype=int),np.array(ua,dtype=int)

def wait_file(path):
 while not path.is_file():
  if (O/'replay.exit').exists() and (O/'replay.exit').read_text().strip()!='0': raise RuntimeError('Replay failed: '+str(path))
  if (O/'overlap.exit').exists() and (O/'overlap.exit').read_text().strip()!='0': raise RuntimeError('Overlap failed: '+str(path))
  time.sleep(20)

csvpath=O/'transfer.csv'
fields=['model','round','source_camera','target_camera','split','n_ids','matched_pairs','baseline_separation','local_separation','aggregate_separation','delta_local','delta_aggregate','local_positive_fraction','aggregate_positive_fraction']
with csvpath.open('w',newline='') as f: csv.DictWriter(f,fieldnames=fields).writeheader()
for name,folder in specs:
 for rnd in (150,300):
  run=O/('replay_%s_%d'%(name,rnd)); wait_file(run/'aggregated.pth')
  base={}
  for split in splits:
   path=O/('%s_%d_%s_features.npy'%(name,rnd,split)); wait_file(path); base[split]=np.load(path)
  _,ck=load_checkpoint(folder/('round_%04d.pth'%rnd),expected='resnet')
  pretrain=str(Path(ck['config']['PRETRAIN']).expanduser()); del ck
  # Extract and cache all three local models and aggregation once for each split.
  feats={}
  for state in ('local_cam0','local_cam2','local_cam3','aggregated'):
   model=Encoder(pretrain); model.load_state_dict(torch.load(str(run/(state+'.pth')),map_location='cpu')); model.cuda().eval()
   feats[state]={}
   for split,recs in splits.items():
    print('TRANSFER_FEATURES',name,rnd,state,split,flush=True)
    feats[state][split]=extract(model,[r[:3] for r in recs],torch.device('cuda:0'),64,4)
   del model; torch.cuda.empty_cache()
  for source,target in itertools.permutations((0,2,3),2):
   idmap={s:ids_for(s,source,target) for s in splits}
   if min(map(len,idmap.values()))<3: continue
   mats={s:separation(base[s],s,target,idmap[s]) for s in splits}
   pairs={s:hard_pairs(mats[s]) for s in splits}
   vals={s:mats[s][pairs[s][:,0],pairs[s][:,1]] for s in splits}
   selected=dict(zip(('train','test'),match_bins(vals['train'],vals['test'],len(pairs['train']),len(pairs['test']))))
   for split in splits:
    p=pairs[split][selected[split]]; before=vals[split][selected[split]]
    if not len(p): continue
    loc=separation(feats['local_cam%d'%source][split],split,target,idmap[split])[p[:,0],p[:,1]]
    agg=separation(feats['aggregated'][split],split,target,idmap[split])[p[:,0],p[:,1]]
    row=dict(model=name,round=rnd,source_camera=source,target_camera=target,split=split,n_ids=len(idmap[split]),matched_pairs=len(p),baseline_separation=float(before.mean()),local_separation=float(loc.mean()),aggregate_separation=float(agg.mean()),delta_local=float((loc-before).mean()),delta_aggregate=float((agg-before).mean()),local_positive_fraction=float(np.mean(loc>before)),aggregate_positive_fraction=float(np.mean(agg>before)))
    with csvpath.open('a',newline='') as f: csv.DictWriter(f,fieldnames=fields).writerow(row)
    print('TRANSFER_RESULT',row,flush=True)
  print('TRANSFER_DONE',name,rnd,flush=True)
  del feats,base
print('ALL_TRANSFER_DONE',flush=True)
