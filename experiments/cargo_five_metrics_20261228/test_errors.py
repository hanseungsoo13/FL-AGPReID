import sys,time,csv,os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
O=Path('experiments/cargo_five_metrics_20261228')
_,q,g=load_data({'DATA_ROOT':'/root/dataset/ReID/CARGO','DATASET':'cargo'})
gpid=np.array([r[1] for r in g]);gcam=np.array([r[2] for r in g]);gview=np.array([r[3] for r in g]);gname=np.array([os.path.basename(r[0]) for r in g])
models=('Prototype','FedAvg','FedRCL','MOON','Centralized');allrows=[];summary=[]
def wait(path):
 while not path.is_file():
  if (O/'extract.exit').exists() and (O/'extract.exit').read_text().strip()!='0':raise RuntimeError('Feature extraction failed')
  time.sleep(15)
for model in models:
 for rnd in (150,300):
  fp=O/('%s_%d_query.npy'%(model,rnd));gp=O/('%s_%d_gallery.npy'%(model,rnd));wait(fp);wait(gp)
  Q=np.load(fp);G=np.load(gp);assert len(q)==len(Q) and len(g)==len(G)
  print('START',model,rnd,flush=True);rows=[]
  for start in range(0,len(q),32):
   sim=Q[start:start+32]@G.T
   for ii,score in enumerate(sim):
    path,pid,cam,view=q[start+ii];valid=(gname!=os.path.basename(path)) & ~((gpid==pid)&(gcam==cam));pos=valid&(gpid==pid);neg=valid&(gpid!=pid)
    if not pos.any():continue
    bestpos=np.max(score[pos]);bestneg=np.max(score[neg]);ahead=neg&(score>bestpos);categories={'same_camera':gcam==cam,'same_view_other_camera':(gview==view)&(gcam!=cam),'other_view':gview!=view}
    row=dict(model=model,round=rnd,query_index=start+ii,pid=pid,camera=cam+1,query_view=view,rank_first_positive=1+int(ahead.sum()),margin_distance=float(bestpos-bestneg),ahead_all_images=int(ahead.sum()),ahead_all_unique_ids=int(len(np.unique(gpid[ahead]))))
    for key,mask in categories.items():
     cand=neg&mask;bad=ahead&mask;row[key+'_candidates']=int(cand.sum());row[key+'_ahead_images']=int(bad.sum());row[key+'_ahead_unique_ids']=int(len(np.unique(gpid[bad])));row[key+'_ahead_fraction']=float(bad.sum()/cand.sum()) if cand.any() else None
    rows.append(row)
  allrows.extend(rows)
  for group in ('ALL','Aerial','Ground'):
   sel=[r for r in rows if group=='ALL' or r['query_view']==group]
   s=dict(model=model,round=rnd,query_group=group,n_queries=len(sel))
   for k in ('rank_first_positive','margin_distance','ahead_all_images','ahead_all_unique_ids'):
    x=np.array([r[k] for r in sel]);s['mean_'+k]=float(x.mean());s['median_'+k]=float(np.median(x))
   for cat in ('same_camera','same_view_other_camera','other_view'):
    for suffix in ('candidates','ahead_images','ahead_unique_ids','ahead_fraction'):
     x=np.array([r[cat+'_'+suffix] for r in sel if r[cat+'_'+suffix] is not None]);s['mean_'+cat+'_'+suffix]=float(x.mean()) if len(x) else None
   summary.append(s)
  print('DONE',model,rnd,flush=True)
for path,data in [('test_errors_per_query.csv',allrows),('test_errors_summary.csv',summary)]:
 with (O/path).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print('ALL_TEST_ERRORS_DONE',flush=True)
