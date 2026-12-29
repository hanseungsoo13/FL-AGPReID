import os,sys,csv,time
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
full={'train':train,'test':list(unique.values())}
indices={s:[i for i,r in enumerate(recs) if r[2] in (0,2)] for s,recs in full.items()}
records={s:[full[s][i] for i in indices[s]] for s in full}
by={}; ids={}
for s,recs in records.items():
 d=by[s]=defaultdict(list)
 for i,r in enumerate(recs): d[(r[2],r[1])].append(i)
 ids[s]=sorted({pid for cam,pid in d if cam==0 and len(d[(cam,pid)])>=2}&{pid for cam,pid in d if cam==2 and len(d[(cam,pid)])>=2})

def mat(vec,split,cam):
 d=by[split]; keys=ids[split]; sums=np.stack([vec[d[(cam,p)]].sum(0) for p in keys]); n=np.array([len(d[(cam,p)]) for p in keys],float)
 means=sums/n[:,None]; within=(n*n-(sums*sums).sum(1))/(n*(n-1)); return 1-means@means.T-(within[:,None]+within[None,:])/2

def hard(m):
 a=m.copy(); np.fill_diagonal(a,np.inf); k=min(10,len(a)-1); pairs=set()
 for i in range(len(a)):
  for j in np.argpartition(a[i],k-1)[:k]: pairs.add(tuple(sorted((i,int(j)))))
 return np.array(sorted(pairs),int)

def matched(a,b):
 lo=max(a.min(),b.min());hi=min(a.max(),b.max())
 if hi<=lo: raise ValueError('No overlapping difficulty range')
 edges=np.linspace(lo,hi,21);rng=np.random.RandomState(42); aa=[];bb=[]
 for i in range(20):
  x=np.flatnonzero((a>=edges[i])&(a<(edges[i+1]) if i<19 else a<=edges[i+1]));y=np.flatnonzero((b>=edges[i])&(b<(edges[i+1]) if i<19 else b<=edges[i+1]));n=min(len(x),len(y))
  if n: aa.extend(rng.choice(x,n,False));bb.extend(rng.choice(y,n,False))
 return np.array(aa,int),np.array(bb,int)

def wait(path):
 while not path.is_file():
  if (O/'replay.exit').exists() and (O/'replay.exit').read_text().strip()!='0': raise RuntimeError('Replay failed')
  time.sleep(20)

fields=['model','round','split','n_ids','pairs','base_cam0','base_cam2','delta_local0_on_cam2','delta_local2_on_cam0','delta_agg_cam0','delta_agg_cam2','both_local_improved_fraction','both_agg_improved_fraction']
with (O/'paired.csv').open('w',newline='') as f: csv.DictWriter(f,fieldnames=fields).writeheader()
for name,folder in specs:
 for rnd in (150,300):
  run=O/('replay_%s_%d'%(name,rnd));wait(run/'aggregated.pth')
  base={s:np.load(O/('%s_%d_%s_features.npy'%(name,rnd,s)))[indices[s]] for s in records}
  m={s:{c:mat(base[s],s,c) for c in (0,2)} for s in records}
  pairs={s:hard((m[s][0]+m[s][2])/2) for s in records}
  v={s:((m[s][0]+m[s][2])/2)[pairs[s][:,0],pairs[s][:,1]] for s in records}
  selected=dict(zip(('train','test'),matched(v['train'],v['test'])))
  _,ck=load_checkpoint(folder/('round_%04d.pth'%rnd),expected='resnet'); pretrain=str(Path(ck['config']['PRETRAIN']).expanduser()); del ck
  feats={}
  for state in ('local_cam0','local_cam2','aggregated'):
   model=Encoder(pretrain);model.load_state_dict(torch.load(str(run/(state+'.pth')),map_location='cpu'));model.cuda().eval();feats[state]={}
   for s,recs in records.items():
    print('PAIRED_FEATURES',name,rnd,state,s,flush=True)
    feats[state][s]=extract(model,[r[:3] for r in recs],torch.device('cuda:0'),64,4)
   del model;torch.cuda.empty_cache()
  for s in records:
   p=pairs[s][selected[s]];i,j=p[:,0],p[:,1]
   base0=m[s][0][i,j];base2=m[s][2][i,j]
   d02=mat(feats['local_cam0'][s],s,2)[i,j]-base2
   d20=mat(feats['local_cam2'][s],s,0)[i,j]-base0
   a0=mat(feats['aggregated'][s],s,0)[i,j]-base0
   a2=mat(feats['aggregated'][s],s,2)[i,j]-base2
   row=dict(model=name,round=rnd,split=s,n_ids=len(ids[s]),pairs=len(p),base_cam0=float(base0.mean()),base_cam2=float(base2.mean()),delta_local0_on_cam2=float(d02.mean()),delta_local2_on_cam0=float(d20.mean()),delta_agg_cam0=float(a0.mean()),delta_agg_cam2=float(a2.mean()),both_local_improved_fraction=float(np.mean((d02>0)&(d20>0))),both_agg_improved_fraction=float(np.mean((a0>0)&(a2>0))))
   with (O/'paired.csv').open('a',newline='') as f: csv.DictWriter(f,fieldnames=fields).writerow(row)
   print('PAIRED_RESULT',row,flush=True)
  print('PAIRED_DONE',name,rnd,flush=True)
print('ALL_PAIRED_DONE',flush=True)
