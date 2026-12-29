import sys
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
from fastreid.federated.checkpoints import load_checkpoint
from fastreid.federated.resnet50_fedavg import Encoder,Images
O=Path('experiments/cargo_five_metrics_20261228'); F=Path('logs/agreidv2_resnet50_camera_prototype_300_seed42')
for rnd in (150,300):
 _,ck=load_checkpoint(F/('round_%04d.pth'%rnd),expected='resnet');cfg=ck['config'];tr,_,_=load_data({'DATASET':'agreidv2','DATA_ROOT':cfg['DATA_ROOT']});model=Encoder(str(Path(cfg['PRETRAIN']).expanduser()));model.load_state_dict(ck['model']);del ck;model.cuda().eval()
 loader=DataLoader(Images([r[:3] for r in tr],False),batch_size=64,num_workers=4,shuffle=False,pin_memory=True);raw=[]
 print('START',rnd,len(tr),flush=True)
 with torch.no_grad():
  for i,(images,_) in enumerate(loader):
   z=model(images.cuda(non_blocking=True)).float();assert torch.isfinite(z).all();raw.append(z.cpu())
   if (i+1)%100==0:print('features',64*(i+1),len(tr),flush=True)
 arr=torch.cat(raw).numpy();tmp=O/('AGReID_Prototype_%d_train_raw.tmp.npy'%rnd);np.save(tmp,arr);tmp.replace(O/('AGReID_Prototype_%d_train_raw.npy'%rnd));del model,arr;torch.cuda.empty_cache();print('DONE',rnd,flush=True)
