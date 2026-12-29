import sys,os,time,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
O=Path('experiments/cargo_five_metrics_20261228');AG=Path('experiments/camera_transfer_20261228')
fields=['dataset','model','round','split','kind','source','target','ids','sampled_pairs','mean_cos','mean_len_source','mean_len_target'];out=O/'directions.csv'
with out.open('w',newline='') as f:csv.DictWriter(f,fieldnames=fields).writeheader()
def wait(path):
 while not path.is_file():
  if (O/'extract.exit').is_file() and (O/'extract.exit').read_text().strip()!='0':raise RuntimeError('CARGO extraction failed')
  time.sleep(15)
def prepare(recs):
 cams=defaultdict(list);views=defaultdict(list)
 for i,r in enumerate(recs):cams[(r[2],r[1])].append(i);views[(r[3],r[1])].append(i)
 halves={}
 for (cam,pid),indices in cams.items():
  if len(indices)>=2:
   rng=np.random.RandomState((int(pid)*10007+int(cam)*71+42)%(2**32));order=rng.permutation(indices);mid=len(order)//2;halves[(cam,pid)]=(order[:mid],order[mid:])
 return cams,views,halves

def cents(vec,groups):return {key:vec[idx].mean(axis=0,dtype=np.float64).astype(np.float32) for key,idx in groups.items()}
def pairmetric(left,right,ids,seed):
 if len(ids)<2:return None
 a=np.stack([left[i] for i in ids]);b=np.stack([right[i] for i in ids]);n=len(ids);rng=np.random.RandomState(seed)
 count=min(4096,n*(n-1)//2); i=rng.randint(0,n,count);j=rng.randint(0,n-1,count);j+=j>=i
 x=a[i]-a[j];y=b[i]-b[j];la=np.linalg.norm(x,axis=1);lb=np.linalg.norm(y,axis=1);valid=(la>1e-10)&(lb>1e-10);cos=np.einsum('ij,ij->i',x[valid],y[valid])/(la[valid]*lb[valid])
 return dict(ids=n,sampled_pairs=int(valid.sum()),mean_cos=float(cos.mean()),mean_len_source=float(la[valid].mean()),mean_len_target=float(lb[valid].mean()))

def write(row):
 with out.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
for dataset,root,models in [('AG-ReIDv2','/root/dataset/ReID/AG-ReID_v2/AG-ReID.v2',('Prototype','FedAvg','FedRCL')),('CARGO','/root/dataset/ReID/CARGO',('Prototype','FedAvg','FedRCL','MOON','Centralized'))]:
 train,q,g=load_data({'DATA_ROOT':root,'DATASET':'agreidv2' if dataset=='AG-ReIDv2' else 'cargo'})
 if dataset=='AG-ReIDv2':
  uniq={}
  for r in q+g:uniq.setdefault(os.path.basename(r[0]),r)
  test=list(uniq.values());keep=None
 else:
  uniq={};keep=[]
  for i,r in enumerate(q+g):
   key=os.path.basename(r[0])
   if key in uniq:
    assert (r[1],r[2])==(uniq[key][1],uniq[key][2]);continue
   uniq[key]=r;keep.append(i)
  test=list(uniq.values());keep=np.asarray(keep)
 splits={'train':train,'test':test};prep={s:prepare(r) for s,r in splits.items()}
 for model in models:
  for rnd in (150,300):
   for split in ('train','test'):
    if dataset=='AG-ReIDv2':vec=np.load(AG/('%s_%d_%s_features.npy'%(model,rnd,split)),mmap_mode='r')
    elif split=='train':
     path=O/('%s_%d_train.npy'%(model,rnd));wait(path);vec=np.load(path,mmap_mode='r')
    else:
     qp=O/('%s_%d_query.npy'%(model,rnd));gp=O/('%s_%d_gallery.npy'%(model,rnd));wait(qp);wait(gp);vec=np.concatenate((np.load(qp),np.load(gp)))[keep]
    assert len(vec)==len(splits[split]);cams,views,halves=prep[split];c=cents(vec,cams);v=cents(vec,views)
    def run(kind,source,target,left,right,seed):
     common=sorted(set(left)&set(right));result=pairmetric(left,right,common,seed)
     if result is not None:
      row=dict(dataset=dataset,model=model,round=rnd,split=split,kind=kind,source=source,target=target,**result);write(row)
    va={p:z for (view,p),z in v.items() if view=='Aerial'};vg={p:z for (view,p),z in v.items() if view=='Ground'}
    run('view_A_G','Aerial','Ground',va,vg,100)
    camnums=sorted({cam for cam,pid in cams});acams=[x for x in camnums if x<5] if dataset=='CARGO' else [0];gcams=[x for x in camnums if x>=5] if dataset=='CARGO' else [2,3]
    for ca in acams:
     left={pid:z for (cam,pid),z in c.items() if cam==ca}
     for cb in gcams:
      right={pid:z for (cam,pid),z in c.items() if cam==cb};run('cross_camera',ca+1 if dataset=='CARGO' else ca,cb+1 if dataset=='CARGO' else cb,left,right,1000+ca*100+cb)
    for cam in camnums:
     group={pid:v for (cnum,pid),v in halves.items() if cnum==cam}
     left={pid:np.mean(vec[ij[0]],axis=0,dtype=np.float64).astype(np.float32) for pid,ij in group.items()};right={pid:np.mean(vec[ij[1]],axis=0,dtype=np.float64).astype(np.float32) for pid,ij in group.items()}
     run('within_camera_split',cam+1 if dataset=='CARGO' else cam,cam+1 if dataset=='CARGO' else cam,left,right,2000+cam)
    print('DONE',dataset,model,rnd,split,flush=True)
print('ALL_DIRECTIONS_DONE',flush=True)
