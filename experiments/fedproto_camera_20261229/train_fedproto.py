"""FedProto adaptation for ReID: persistent client encoders, global ID prototypes."""
import copy, json, os, random, sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np, torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.resnet50_fedavg import Encoder, Images, load_splits
from fastreid.federated.resnet_triplet import IdentityBatchSampler, batch_hard_triplet
from fastreid.federated.checkpoints import load_checkpoint
from fastreid.federated.data import load_data, camera_view
from fastreid.federated.evaluation import compute
from tools.eval_resnet50_fedavg import extract

torch.set_num_threads(4)
kind=sys.argv[1]; out=Path('experiments/fedproto_camera_20261229')/kind;out.mkdir(parents=True,exist_ok=False)
if kind=='cargo':
 checkpoint=Path('../../logs/cargo_resnet50_camera_prototype_lr005_300_seed42/round_0150.pth');raw_path=Path('experiments/cargo_five_metrics_20261228/Prototype_150_train_raw.npy')
elif kind=='agreidv2':
 checkpoint=Path('logs/agreidv2_resnet50_camera_prototype_300_seed42/round_0150.pth');raw_path=Path('experiments/cargo_five_metrics_20261228/AGReID_Prototype_150_train_raw.npy')
else: raise ValueError(kind)
_,ck=load_checkpoint(checkpoint,expected='resnet');cfg=ck['config'];assert ck['round']==150
# Avoid worker crashes on this host after CPU/CUDA initialization.
cfg['WORKERS']=0
random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
groups,query,gallery=load_splits(cfg['DATA_ROOT'],kind,'camera');records,_,_=load_data({'DATA_ROOT':cfg['DATA_ROOT'],'DATASET':kind});cams=sorted(groups)
assert set(cams)==set(ck['heads']);datasets={c:Images(groups[c],True) for c in cams}
loaders={c:DataLoader(ds,batch_sampler=IdentityBatchSampler(ds,cfg['BATCH_SIZE'],cfg['NUM_INSTANCES']),num_workers=cfg['WORKERS']) for c,ds in datasets.items()}
# 150 baseline initializes all persistent local models; build initial global prototypes using equal camera weighting.
raw=np.load(raw_path,mmap_mode='r');assert len(raw)==len(records);by=defaultdict(list)
for i,r in enumerate(records): by[(r[2],r[1])].append(i)
initial=defaultdict(list)
for (cam,pid),idx in by.items(): initial[pid].append(torch.from_numpy(np.asarray(raw[idx]).mean(axis=0)))
global_proto={pid:torch.stack(a).mean(0) for pid,a in initial.items()}
states={cam:ck['model'] for cam in cams};heads={c:copy.deepcopy(ck['heads'][c]) for c in cams};del ck,raw,by,initial
model=Encoder(str(Path(cfg['PRETRAIN']).expanduser()));device=torch.device('cuda:0')
metadata={'dataset':kind,'start_round':150,'end_round':300,'initial_checkpoint':str(checkpoint),'lambda':1.,'prototype_aggregation':'equal camera weights','regularizer':'mean squared distance between batch identity mean and global prototype','weight_aggregation':'none','id_matching':'shared ground truth ID','evaluation':'each image encoded using its camera local encoder','optimizer':'SGD recreated each local round, matching existing FL baseline','seed':42}
(out/'manifest.json').write_text(json.dumps(metadata,indent=2));print('MANIFEST',json.dumps(metadata),flush=True)
for rnd in range(151,301):
 contributions=defaultdict(list); losses=[]; regvals=[]; tick=time.time()
 for cam in cams:
  ds=datasets[cam];model.load_state_dict(states[cam]);model.to(device).train();head=nn.Linear(512,len(ds.labels)).to(device);head.load_state_dict(heads[cam]); reverse={v:k for k,v in ds.labels.items()};bank=torch.stack([global_proto[reverse[j]] for j in range(len(reverse))]).to(device)
  opt=torch.optim.SGD([{'params':model.backbone.parameters(),'lr':cfg['LR']*.1},{'params':model.bottleneck.parameters()},{'params':head.parameters()}],lr=cfg['LR'],momentum=.9,weight_decay=5e-4,nesterov=True)
  ll=[];rr=[]
  for images,labels in loaders[cam]:
   images=images.to(device);labels=labels.to(device);opt.zero_grad();z=model(images);loss=F.cross_entropy(head(z),labels)+cfg['TRIPLET_WEIGHT']*batch_hard_triplet(z,labels,cfg['TRIPLET_MARGIN']); uniq=labels.unique(); means=torch.stack([z[labels==j].mean(0) for j in uniq]); reg=F.mse_loss(means,bank[uniq]);loss=loss+reg
   if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
   loss.backward();opt.step();ll.append(loss.item());rr.append(reg.item())
  states[cam]=copy.deepcopy(model.cpu().state_dict());heads[cam]=copy.deepcopy(head.cpu().state_dict());model.to(device).eval();proto_loader=DataLoader(Images(groups[cam],False),batch_size=cfg['BATCH_SIZE'],shuffle=False,num_workers=cfg['WORKERS']);sums=torch.zeros((len(ds.labels),512),device=device);counts=torch.zeros(len(ds.labels),device=device)
  with torch.no_grad():
   for images,labels in proto_loader:
    labels=labels.to(device);sums.index_add_(0,labels,model(images.to(device)).float());counts.index_add_(0,labels,torch.ones_like(labels,dtype=torch.float))
  assert (counts>0).all(); means=(sums/counts[:,None]).cpu()
  for j,pid in reverse.items():contributions[pid].append(means[j])
  losses.append(float(np.mean(ll)));regvals.append(float(np.mean(rr)));model.cpu()
 global_proto={pid:torch.stack(v).mean(0) for pid,v in contributions.items()}
 print('ROUND',rnd,'seconds',round(time.time()-tick,1),'loss',losses,'proto_mse',regvals,flush=True)
 if rnd in (160,200,250,300):
  path=out/('round_%04d.pth'%rnd);tmp=path.with_suffix('.tmp');torch.save({'round':rnd,'client_models':states,'heads':heads,'global_prototypes':global_proto,'config':cfg,'experiment':metadata},tmp);tmp.replace(path);print('SAVED',path,flush=True)
# Evaluate each image using the corresponding persistent local encoder.
def features(records):
 dest=np.empty((len(records),512),dtype=np.float32)
 for cam in cams:
  idx=[i for i,r in enumerate(records) if r[2]==cam]
  if not idx:continue
  model.load_state_dict(states[cam]);model.to(device).eval();vals=extract(model,[records[i] for i in idx],device,64,cfg['WORKERS']);dest[idx]=vals;model.cpu()
 return dest
qv=features(query);gv=features(gallery);q4=[(*r,camera_view(r[2],kind)) for r in query];g4=[(*r,camera_view(r[2],kind)) for r in gallery];metrics=compute(q4,g4,qv,gv,kind);metrics.update({'round':300,'experiment':metadata});(out/'eval300.json').write_text(json.dumps(metrics,indent=2));print('EVAL',json.dumps(metrics['overall']),flush=True)
