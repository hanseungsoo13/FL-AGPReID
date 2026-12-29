import sys,time,csv,json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
O=Path('experiments/cargo_five_metrics_20261228')
train,_,_=load_data({'DATA_ROOT':'/root/dataset/ReID/CARGO','DATASET':'cargo'})
pids=torch.as_tensor([x[1] for x in train],device='cuda:0');cams=torch.as_tensor([x[2] for x in train],device='cuda:0');views=cams<5
models=('Prototype','FedAvg','FedRCL','MOON','Centralized'); fields=['model','round','protocol','mAP_pct','valid_queries','total_queries'];out=O/'train_map.csv'
with out.open('w',newline='') as f:csv.DictWriter(f,fieldnames=fields).writeheader()
def wait(path):
 while not path.is_file():
  if (O/'extract.exit').exists() and (O/'extract.exit').read_text().strip()!='0':raise RuntimeError('Feature extraction failed')
  time.sleep(15)
def metrics(v):
 vec=torch.from_numpy(v).to('cuda:0');allap={k:[] for k in ('ALL','AA','GG','AG','GA')};n=len(train)
 with torch.no_grad():
  for start in range(0,n,64):
   stop=min(n,start+64);p=pids[start:stop,None];c=cams[start:stop,None];qv=views[start:stop,None]
   valid=~((p==pids[None,:]) & (c==cams[None,:]));s=vec[start:stop].mm(vec.t());s.masked_fill_(~valid,-float('inf'));order=torch.argsort(s,dim=1,descending=True)
   sv=valid.gather(1,order);same=(pids[order]==p)&sv;view=views[order];rank=torch.arange(1,n+1,device='cuda:0',dtype=torch.float32)[None,:]
   ap=(same.float().cumsum(1)/rank*same.float()).sum(1)/same.sum(1).clamp(min=1).float();ap[same.sum(1)==0]=float('nan');allap['ALL'].append(ap.cpu().numpy())
   for key,qwant,gwant in [('AA',True,True),('GG',False,False),('AG',True,False),('GA',False,True)]:
    allowed=sv&(view==gwant);hits=same&allowed;ranks=allowed.float().cumsum(1).clamp(min=1);counts=hits.sum(1);ap=(hits.float().cumsum(1)/ranks*hits.float()).sum(1)/counts.clamp(min=1).float();ap[(counts==0)|(qv[:,0]!=qwant)]=float('nan');allap[key].append(ap.cpu().numpy())
   if start%6400==0:print('QUERIES',start,n,flush=True)
 return {k:np.concatenate(v) for k,v in allap.items()}
for name in models:
 for rnd in (150,300):
  path=O/('%s_%d_train.npy'%(name,rnd));wait(path);print('START_MAP',name,rnd,flush=True);v=np.load(path); assert len(v)==len(train)
  result=metrics(v);np.savez_compressed(str(O/('%s_%d_train_AP.npz'%(name,rnd))),**result)
  for key,arr in result.items():
   valid=np.isfinite(arr);row=dict(model=name,round=rnd,protocol=key,mAP_pct=float(arr[valid].mean()*100),valid_queries=int(valid.sum()),total_queries=int(len(arr) if key=='ALL' else sum(x[3]==('Aerial' if key in ('AA','AG') else 'Ground') for x in train)))
   with out.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
   print('MAP',json.dumps(row),flush=True)
  print('DONE_MAP',name,rnd,flush=True)
print('ALL_TRAIN_MAP_DONE',flush=True)
