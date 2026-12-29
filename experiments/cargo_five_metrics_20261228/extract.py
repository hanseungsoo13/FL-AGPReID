import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
from fastreid.federated.checkpoints import load_checkpoint
from fastreid.federated.resnet50_fedavg import Encoder
from tools.eval_resnet50_fedavg import extract
from fastreid.federated.resnet50_fedavg import Images
from torch.utils.data import DataLoader
import torch.nn.functional as F

def extract_raw(model, records):
 loader=DataLoader(Images([r[:3] for r in records],False),batch_size=64,num_workers=4,shuffle=False,pin_memory=True)
 raw=[]
 with torch.no_grad():
  for i,(images,_) in enumerate(loader):
   features=model(images.cuda(non_blocking=True)).float()
   assert torch.isfinite(features).all()
   raw.append(features.cpu())
   if (i+1)%100==0:print('features {}/{}'.format(min((i+1)*64,len(records)),len(records)),flush=True)
 raw=torch.cat(raw)
 return F.normalize(raw,dim=1).numpy(),raw.numpy()
OUT=Path('experiments/cargo_five_metrics_20261228')
SPECS=[('Prototype',Path('../../logs/cargo_resnet50_camera_prototype_lr005_300_seed42')),('FedAvg',Path('../../logs/cargo_resnet50_camera_fedavg_lr005_300_seed42')),('FedRCL',Path('../../logs/cargo_resnet50_camera_fedrcl_lr005_300_seed42')),('MOON',Path('../../logs/cargo_resnet50_camera_moon_lr005_300_seed42')),('Centralized',Path('../../logs/cargo_resnet50_shared_centralized_lr005_300_seed42'))]
train,q,g=load_data({'DATA_ROOT':'/root/dataset/ReID/CARGO','DATASET':'cargo'})
splits={'train':train,'query':q,'gallery':g}
print('DATA',[(k,len(v),len({r[1] for r in v})) for k,v in splits.items()],flush=True)
for name,folder in SPECS:
 for rnd in (150,300):
  paths={s:OUT/('%s_%d_%s.npy'%(name,rnd,s)) for s in splits}
  if all(p.is_file() for p in paths.values()) and (name!='Prototype' or (OUT/('%s_%d_train_raw.npy'%(name,rnd))).is_file()): print('SKIP',name,rnd,flush=True);continue
  path=folder/('round_%04d.pth'%rnd)
  _,ck=load_checkpoint(path,expected='resnet'); cfg=ck['config'];assert ck['round']==rnd and cfg.get('DATASET')=='cargo'
  print('START',name,rnd,str(path),flush=True)
  model=Encoder(str(Path(cfg['PRETRAIN']).expanduser()));model.load_state_dict(ck['model']);del ck;model.cuda().eval()
  for split,recs in splits.items():
   print('EXTRACT',name,rnd,split,flush=True)
   if name=='Prototype' and split=='train':
    values,raw=extract_raw(model,recs)
    raw_path=OUT/('%s_%d_train_raw.npy'%(name,rnd));raw_tmp=OUT/('%s_%d_train_raw.tmp.npy'%(name,rnd));np.save(raw_tmp,raw);raw_tmp.replace(raw_path);del raw
   else:
    values=extract(model,[r[:3] for r in recs],torch.device('cuda:0'),64,4)
   tmp=OUT/('%s_%d_%s.tmp.npy'%(name,rnd,split));np.save(tmp,values);tmp.replace(paths[split]);del values
  del model;torch.cuda.empty_cache();print('DONE',name,rnd,flush=True)
print('ALL_FEATURES_DONE',flush=True)
