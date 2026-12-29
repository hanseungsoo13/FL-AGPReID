import sys,csv,os
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
O=Path('experiments/cargo_five_metrics_20261228');A=Path('experiments/camera_transfer_20261228')
_,q,g=load_data({'DATA_ROOT':'/root/dataset/ReID/AG-ReID_v2/AG-ReID.v2','DATASET':'agreidv2'})
unique={}
for r in q+g:
 n=os.path.basename(r[0]);unique.setdefault(n,r)
ix={k:i for i,k in enumerate(unique)};qix=[ix[os.path.basename(r[0])] for r in q];gix=[ix[os.path.basename(r[0])] for r in g]
gp=np.array([r[1] for r in g]);gc=np.array([r[2] for r in g]);gv=np.array([r[3] for r in g]);gn=np.array([os.path.basename(r[0]) for r in g]);gtp=torch.as_tensor(gp,device='cuda:0');gtc=torch.as_tensor(gc,device='cuda:0')
rows=[];sums=[]
for model in ('Prototype','FedAvg','FedRCL'):
 for rnd in (150,300):
  vec=np.load(A/('%s_%d_test_features.npy'%(model,rnd)));Q=torch.from_numpy(vec[qix]).to('cuda:0');G=torch.from_numpy(vec[gix]).to('cuda:0');print('START',model,rnd,flush=True);part=[]
  with torch.no_grad():
   for start in range(0,len(q),64):
    cur=q[start:start+64];pid=torch.as_tensor([r[1] for r in cur],device='cuda:0')[:,None];cam=torch.as_tensor([r[2] for r in cur],device='cuda:0')[:,None];sim=Q[start:start+64].mm(G.t());positive=(pid==gtp[None,:])&(cam!=gtc[None,:]);negative=(pid!=gtp[None,:]);bestpos=sim.masked_fill(~positive,-float('inf')).max(1)[0];bestneg=sim.masked_fill(~negative,-float('inf')).max(1)[0];ahead=(negative&(sim>bestpos[:,None])).cpu().numpy();marg=(bestpos-bestneg).cpu().numpy();valid=positive.any(1).cpu().numpy()
    for j,r in enumerate(cur):
     if not valid[j]:continue
     path,person,camera,view=r;mask=ahead[j];negative_np=(gp!=person)&(gn!=os.path.basename(path));cats={'same_camera':gc==camera,'same_view_other_camera':(gv==view)&(gc!=camera),'other_view':gv!=view};row=dict(dataset='AG-ReIDv2',model=model,round=rnd,query_index=start+j,pid=person,camera=camera,query_view=view,rank_first_positive=1+int(mask.sum()),margin_distance=float(marg[j]),ahead_all_images=int(mask.sum()),ahead_all_unique_ids=int(len(np.unique(gp[mask]))))
     for cat,c in cats.items():
      candidates=negative_np&c;bad=mask&c;row[cat+'_candidates']=int(candidates.sum());row[cat+'_ahead_images']=int(bad.sum());row[cat+'_ahead_unique_ids']=int(len(np.unique(gp[bad])));row[cat+'_ahead_fraction']=float(bad.sum()/candidates.sum()) if candidates.any() else None
     part.append(row)
    if start%2048==0:print('QUERIES',start,len(q),flush=True)
  rows.extend(part)
  for group in ('ALL','Aerial','Ground'):
   selected=[r for r in part if group=='ALL' or r['query_view']==group];s=dict(dataset='AG-ReIDv2',model=model,round=rnd,query_group=group,n_queries=len(selected))
   for k in ('rank_first_positive','margin_distance','ahead_all_images','ahead_all_unique_ids'):
    x=np.array([r[k] for r in selected]);s['mean_'+k]=float(x.mean());s['median_'+k]=float(np.median(x))
   for cat in ('same_camera','same_view_other_camera','other_view'):
    for suffix in ('candidates','ahead_images','ahead_unique_ids','ahead_fraction'):
     x=np.array([r[cat+'_'+suffix] for r in selected if r[cat+'_'+suffix] is not None]);s['mean_'+cat+'_'+suffix]=float(x.mean()) if len(x) else None
   sums.append(s)
  print('DONE',model,rnd,flush=True);del Q,G;torch.cuda.empty_cache()
for path,data in [('agreid_test_errors_per_query.csv',rows),('agreid_test_errors_summary.csv',sums)]:
 with (O/path).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print('ALL_AG_TEST_ERRORS_DONE',flush=True)
