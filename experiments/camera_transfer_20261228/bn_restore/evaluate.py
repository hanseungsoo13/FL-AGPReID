#!/usr/bin/env python3
import os,sys,json,csv,argparse
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
from fastreid.federated.resnet50_fedavg import Encoder
from fastreid.federated.checkpoints import load_checkpoint
from tools.eval_resnet50_fedavg import extract

ROOT=Path('experiments/camera_transfer_20261228'); OUT=ROOT/'bn_restore'
FOLDERS={'FedAvg':Path('../../experiments/agreidv2_resnet50_fedavg_camera_triplet_300_seed42/output'),'Prototype':Path('logs/agreidv2_resnet50_camera_prototype_300_seed42'),'FedRCL':Path('logs/agreidv2_resnet50_camera_fedrcl_300_seed42')}
parser=argparse.ArgumentParser();parser.add_argument('--model',choices=sorted(FOLDERS),required=True); args=parser.parse_args();name=args.model
_,ck=load_checkpoint(FOLDERS[name]/'round_0150.pth',expected='resnet');cfg=ck['config']; del ck
train,q,g=load_data({'DATA_ROOT':cfg['DATA_ROOT'],'DATASET':'agreidv2'})
# Match the exact ordering used by the previously saved feature cache.
unique={}
for r in q+g:
 key=os.path.basename(r[0])
 if key in unique and (r[1],r[2]) != (unique[key][1],unique[key][2]): raise ValueError('ambiguous basename '+key)
 unique.setdefault(key,r)
test=list(unique.values());index={os.path.basename(r[0]):i for i,r in enumerate(test)}
splits={'train':train,'test':test}
qidx={'train':np.arange(len(train)), 'test':np.array([index[os.path.basename(r[0])] for r in q],dtype=np.int64)}
gidx={'train':np.arange(len(train)), 'test':np.array([index[os.path.basename(r[0])] for r in g],dtype=np.int64)}
# Include metadata from official query/gallery for exclusion and identity validation.
name_id={key:i for i,key in enumerate(sorted({os.path.basename(r[0]) for r in train+q+g}))}

def specs(split,direction):
 qrecs=train if split=='train' else q; grecs=train if split=='train' else g
 src,dst=('Aerial','Ground') if direction=='AG' else ('Ground','Aerial')
 qsel=[i for i,r in enumerate(qrecs) if r[3]==src];gsel=[i for i,r in enumerate(grecs) if r[3]==dst]
 qr=[qrecs[i] for i in qsel];gr=[grecs[i] for i in gsel]
 return {'qi':qidx[split][qsel], 'gi':gidx[split][gsel], 'qp':np.asarray([r[1] for r in qr]),'gp':np.asarray([r[1] for r in gr]), 'qc':np.asarray([r[2] for r in qr]),'gc':np.asarray([r[2] for r in gr]), 'qn':np.asarray([name_id[os.path.basename(r[0])] for r in qr]), 'gn':np.asarray([name_id[os.path.basename(r[0])] for r in gr]),'qpaths':np.asarray([r[0] for r in qr])}
protocol={(s,d):specs(s,d) for s in splits for d in ('AG','GA')}
print('MODEL',name,'PROTOCOL',[(s,d,len(v['qi']),len(v['gi'])) for (s,d),v in protocol.items()],flush=True)
device=torch.device('cuda:0')

def evaluate(vec,p):
 gf=torch.from_numpy(vec[p['gi']]).to(device); gp=torch.as_tensor(p['gp'],device=device); gc=torch.as_tensor(p['gc'],device=device); gn=torch.as_tensor(p['gn'],device=device)
 parts=[]
 with torch.no_grad():
  for start in range(0,len(p['qi']),128):
   end=min(start+128,len(p['qi'])); x=torch.from_numpy(vec[p['qi'][start:end]]).to(device)
   qp=torch.as_tensor(p['qp'][start:end],device=device)[:,None]; qc=torch.as_tensor(p['qc'][start:end],device=device)[:,None]; qn=torch.as_tensor(p['qn'][start:end],device=device)[:,None]
   valid=(qn!=gn[None,:]) & ~((qp==gp[None,:]) & (qc==gc[None,:])); sim=x.mm(gf.t());sim.masked_fill_(~valid,float('-inf'))
   order=torch.argsort(sim,dim=1,descending=True)
   match=(gp[order]==qp)&valid.gather(1,order)
   count=match.sum(dim=1); precision=match.float().cumsum(1)/torch.arange(1,match.shape[1]+1,device=device,dtype=torch.float32)[None,:]
   ap=(precision*match.float()).sum(1)/count.clamp(min=1).float();ap[count==0]=float('nan');parts.append(ap.cpu().numpy())
 return np.concatenate(parts)

fields=['model','round','stage','split','direction','mAP_pct','valid_queries','total_queries','delta_from_global_pp']
csvfile=OUT/(name+'_summary.csv')
with csvfile.open('w',newline='') as f:csv.DictWriter(f,fieldnames=fields).writeheader()
for rnd in (150,300):
 _,ck=load_checkpoint(FOLDERS[name]/('round_%04d.pth'%rnd),expected='resnet'); pretrain=str(Path(ck['config']['PRETRAIN']).expanduser()); global_weights=ck['model']; del ck
 baseline={}; masks={}
 for stage in ('global_before','local_cam3_global_bn'):
  allvec={}
  if stage=='global_before':
   for split in splits:allvec[split]=np.load(ROOT/('%s_%d_%s_features.npy'%(name,rnd,split)))
  else:
   state=ROOT/('replay_%s_%d'%(name,rnd))/'local_cam3.pth'
   local_weights=torch.load(str(state),map_location='cpu'); model=Encoder(pretrain)
   keys=[k for k in local_weights if k.endswith('.running_mean') or k.endswith('.running_var')]
   assert keys and all(k in global_weights and global_weights[k].shape==local_weights[k].shape for k in keys)
   changed=sum(not torch.equal(local_weights[k],global_weights[k]) for k in keys)
   assert changed>0
   hybrid=dict(local_weights)
   for k in keys: hybrid[k]=global_weights[k]
   assert all(torch.equal(hybrid[k],global_weights[k]) for k in keys)
   assert all(torch.equal(hybrid[k],local_weights[k]) for k in local_weights if k not in keys)
   print('BN_RESTORED',name,rnd,'buffers',len(keys),'changed',changed,flush=True)
   model.load_state_dict(hybrid,strict=True);model.to(device).eval()
   for split,recs in splits.items():
    print('FEATURES',name,rnd,stage,split,flush=True)
    allvec[split]=extract(model,[r[:3] for r in recs],device,64,4)
   del model;torch.cuda.empty_cache()
  results={}
  for split in splits:
   for direction in ('AG','GA'):
    key=(split,direction);ap=evaluate(allvec[split],protocol[key]); valid=np.isfinite(ap)
    if stage=='global_before':baseline[key]=ap;masks[key]=valid
    elif not np.array_equal(valid,masks[key]):raise ValueError('Valid query set changed: %s %s'%(stage,key))
    mean=float(np.mean(ap[valid])*100);delta=float(np.mean(ap[valid]-baseline[key][valid])*100)
    row={'model':name,'round':rnd,'stage':stage,'split':split,'direction':direction,'mAP_pct':mean,'valid_queries':int(valid.sum()),'total_queries':len(ap),'delta_from_global_pp':delta}
    with csvfile.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
    results[split+'_'+direction]=ap
    print('RESULT',json.dumps(row),flush=True)
  np.savez_compressed(str(OUT/('%s_%d_%s_AP.npz'%(name,rnd,stage))),**results)
  del allvec,results
print('MODEL_DONE',name,flush=True)
