import os,sys,csv,itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
from fastreid.federated.checkpoints import load_checkpoint
ROOT=Path('experiments/camera_transfer_20261228');OUT=ROOT/'identity_directions'
_,ck=load_checkpoint(Path('logs/agreidv2_resnet50_camera_prototype_300_seed42/round_0150.pth'),expected='resnet')
train,q,g=load_data({'DATA_ROOT':ck['config']['DATA_ROOT'],'DATASET':'agreidv2'})
unique={}
for r in q+g:
 name=os.path.basename(r[0])
 if name in unique and (r[1],r[2]) != (unique[name][1],unique[name][2]): raise ValueError('ambiguous basename '+name)
 unique.setdefault(name,r)
records={'train':train,'test':list(unique.values())}
index={}
for split,recs in records.items():
 d=index[split]=defaultdict(list)
 for i,(_,pid,cam,_) in enumerate(recs):d[(cam,pid)].append(i)

def compare(a,b):
 aa=a@a.T;bb=b@b.T;ab=a@b.T
 la=np.sqrt(np.maximum(np.diag(aa)[:,None]+np.diag(aa)[None,:]-2*aa,0))
 lb=np.sqrt(np.maximum(np.diag(bb)[:,None]+np.diag(bb)[None,:]-2*bb,0))
 dot=np.diag(ab)[:,None]+np.diag(ab)[None,:]-ab-ab.T
 ok=(la>1e-10)&(lb>1e-10); cosine=np.zeros_like(dot);np.divide(dot,la*lb,out=cosine,where=ok);cosine=np.clip(cosine,-1,1)
 np.fill_diagonal(ok,False)
 return cosine,la,lb,ok

def delta_ci(a,b,mask,nboot=1000):
 rng=np.random.RandomState(20261228);n=len(a);delta=(b-a)*mask; np.fill_diagonal(delta,0)
 draws=rng.multinomial(n,np.full(n,1.0/n),size=nboot).astype(float)
 num=np.sum((draws@delta)*draws,axis=1);den=np.sum((draws@mask.astype(float))*draws,axis=1)
 vals=num[den>0]/den[den>0]
 return np.quantile(vals,[0.025,0.975])

rows=[];deltas=[]
for model in ('Prototype','FedAvg','FedRCL'):
 for split in ('train','test'):
  arr={rnd:np.load(ROOT/('%s_%d_%s_features.npy'%(model,rnd,split)),mmap_mode='r') for rnd in (150,300)}
  assert all(len(v)==len(records[split]) and v.shape[1]==512 for v in arr.values())
  for ca,cb in ((0,2),(0,3),(2,3)):
   for minimum in (1,2):
    d=index[split]
    ids=sorted({pid for c,pid in d if c==ca and len(d[(c,pid)])>=minimum}&{pid for c,pid in d if c==cb and len(d[(c,pid)])>=minimum})
    values={}
    for rnd in (150,300):
     centroid=[]
     for cam in (ca,cb):centroid.append(np.stack([np.mean(arr[rnd][d[(cam,pid)]],axis=0,dtype=np.float64) for pid in ids]))
     cos,la,lb,ok=compare(*centroid);triu=np.triu_indices(len(ids),1);valid=ok[triu]
     c=cos[triu][valid];lens0=la[triu][valid];lens1=lb[triu][valid]
     values[rnd]=(cos,la,lb,ok)
     row=dict(model=model,split=split,round=rnd,camera_a=ca,camera_b=cb,min_images_per_id_camera=minimum,n_ids=len(ids),n_pairs=len(c),mean_cos=float(np.mean(c)),median_cos=float(np.median(c)),positive_fraction=float(np.mean(c>0)),mean_len_a=float(np.mean(lens0)),mean_len_b=float(np.mean(lens1)),mean_images_a=float(np.mean([len(d[(ca,pid)]) for pid in ids])),mean_images_b=float(np.mean([len(d[(cb,pid)]) for pid in ids])))
     rows.append(row);print('RESULT',row,flush=True)
    c1,l1,m1,k1=values[150];c2,l2,m2,k2=values[300];valid=k1&k2;tri=np.triu_indices(len(ids),1);keep=valid[tri]
    cl,cu=delta_ci(c1,c2,valid)
    row=dict(model=model,split=split,camera_a=ca,camera_b=cb,min_images_per_id_camera=minimum,n_ids=len(ids),n_pairs=int(keep.sum()),delta_cos=float(np.mean((c2-c1)[tri][keep])),delta_cos_ci_low=float(cl),delta_cos_ci_high=float(cu),delta_len_a=float(np.mean((l2-l1)[tri][keep])),delta_len_b=float(np.mean((m2-m1)[tri][keep])))
    deltas.append(row);print('DELTA',row,flush=True)
for name,data in [('summary.csv',rows),('changes.csv',deltas)]:
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print('DONE',len(rows),len(deltas),flush=True)
