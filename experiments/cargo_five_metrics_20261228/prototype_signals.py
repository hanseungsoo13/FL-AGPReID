import sys,time,csv,json
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np,torch
import torch.nn.functional as F
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.data import load_data
from fastreid.federated.checkpoints import load_checkpoint
O=Path('experiments/cargo_five_metrics_20261228')
def wait(p,exitfile):
 while not p.is_file():
  if exitfile.is_file() and exitfile.read_text().strip()!='0':raise RuntimeError('Extraction failed '+str(exitfile))
  time.sleep(15)
camrows=[];summary=[];images_overlap=[];pairrows=[]
for dataset,root,folder,template,ex in [
 ('CARGO','/root/dataset/ReID/CARGO','../../logs/cargo_resnet50_camera_prototype_lr005_300_seed42','Prototype_%d_train_raw.npy','extract.exit'),
 ('AG-ReIDv2','/root/dataset/ReID/AG-ReID_v2/AG-ReID.v2','logs/agreidv2_resnet50_camera_prototype_300_seed42','AGReID_Prototype_%d_train_raw.npy','extract_ag_raw.exit')]:
 records,_,_=load_data({'DATA_ROOT':root,'DATASET':'cargo' if dataset=='CARGO' else 'agreidv2'}); groups=defaultdict(list);idcams=defaultdict(set)
 for i,r in enumerate(records):groups[r[2]].append(i);idcams[r[1]].add(r[2])
 tops_by_cam={};hardpairs_by_round={150:defaultdict(set),300:defaultdict(set)}
 for rnd in (150,300):
  path=O/(template%rnd);wait(path,O/ex); raw=np.load(path,mmap_mode='r');assert len(raw)==len(records)
  _,ck=load_checkpoint(Path(folder)/('round_%04d.pth'%rnd),expected='resnet');tau=float(ck['config']['OBJECTIVE_TEMPERATURE']);del ck
  print('START',dataset,rnd,'tau',tau,flush=True)
  total_n=0;total_py=0.;total_signal=0.;total_topshare=0.;total_topprob=0.;total_neg=0.;total_hard10_share=0;total_hard10_n=0
  tops_by_cam[rnd]={}
  for cam,indices in sorted(groups.items()):
   ids=sorted({records[i][1] for i in indices});idmap={pid:i for i,pid in enumerate(ids)}
   labels=np.array([idmap[records[i][1]] for i in indices],np.int64);values=torch.from_numpy(np.array(raw[indices])).to('cuda:0');labs=torch.as_tensor(labels,device='cuda:0')
   sums=torch.zeros((len(ids),values.shape[1]),device='cuda:0');counts=torch.zeros(len(ids),device='cuda:0');sums.index_add_(0,labs,values);counts.index_add_(0,labs,torch.ones(len(labs),device='cuda:0'));proto=F.normalize(sums/counts[:,None],dim=1)
   norm=F.normalize(values,dim=1);agg=torch.zeros((len(ids),len(ids)),device='cuda:0');alltop=[];sum_py=0.;sum_signal=0.;sum_topshare=0.;sum_top=0.;sum_neg=0.; k=min(5,len(ids)-1)
   with torch.no_grad():
    for start in range(0,len(indices),256):
     y=labs[start:start+256];p=torch.softmax(norm[start:start+256].mm(proto.t())/tau,dim=1);py=p.gather(1,y[:,None])[:,0];agg.index_add_(0,y,p);p.scatter_(1,y[:,None],0);neg=p.sum(dim=1);vv,ii=p.topk(k,dim=1);tp=vv.sum(1)
     sum_py+=float(py.sum());sum_signal+=float((neg/tau).sum());sum_topshare+=float((tp/neg.clamp(min=1e-12)).sum());sum_top+=float(tp.sum());sum_neg+=float(neg.sum());alltop.append(ii.cpu().numpy())
   topids=np.asarray(ids)[np.concatenate(alltop)];tops_by_cam[rnd][cam]=topids
   agg.fill_diagonal_(-float('inf'));idx=agg.topk(min(10,len(ids)-1),dim=1).indices.cpu().numpy();hard10=0;hard10n=0
   for i,pid in enumerate(ids):
    for rank,j in enumerate(idx[i]):
     other=ids[j]; other_shared=len((idcams[pid]&idcams[other])-{cam})>0;hard10+=int(other_shared);hard10n+=1
     if rank<5:hardpairs_by_round[rnd][(pid,other)].add(cam)
   total_n+=len(indices);total_py+=sum_py;total_signal+=sum_signal;total_topshare+=sum_topshare;total_topprob+=sum_top;total_neg+=sum_neg;total_hard10_share+=hard10;total_hard10_n+=hard10n
   row=dict(dataset=dataset,round=rnd,camera=cam+1 if dataset=='CARGO' else cam,images=len(indices),ids=len(ids),tau=tau,mean_py=sum_py/len(indices),mean_signal=sum_signal/len(indices),mean_top5_share=sum_topshare/len(indices),weighted_top5_share=sum_top/sum_neg,top10_with_other_camera_fraction=hard10/hard10n)
   camrows.append(row);print('CAM',json.dumps(row),flush=True);del values,labs,sums,proto,norm,agg;torch.cuda.empty_cache()
  nrepeat=sum(len(cams)>=2 for cams in hardpairs_by_round[rnd].values());never=len(hardpairs_by_round[rnd]);row=dict(dataset=dataset,round=rnd,images=total_n,tau=tau,mean_py=total_py/total_n,mean_signal=total_signal/total_n,mean_top5_share=total_topshare/total_n,weighted_top5_share=total_topprob/total_neg,top10_with_other_camera_fraction=total_hard10_share/total_hard10_n,directed_hard_pairs=never,directed_hard_pairs_in_multiple_cameras=nrepeat,frac_hard_pairs_in_multiple_cameras=nrepeat/never)
  summary.append(row);print('SUMMARY',json.dumps(row),flush=True)
 for cam in sorted(groups):
  a=tops_by_cam[150][cam];b=tops_by_cam[300][cam];inter=(a[:,:,None]==b[:,None,:]).any(2).sum(1)
  images_overlap.append(dict(dataset=dataset,camera=cam+1 if dataset=='CARGO' else cam,images=len(a),mean_repeated_top5=float(inter.mean()),mean_repeated_top5_fraction=float(inter.mean()/5),top1_same_fraction=float(np.mean(a[:,0]==b[:,0]))))
 for rnd in (150,300):
  for (pid,other),cams in hardpairs_by_round[rnd].items():pairrows.append(dict(dataset=dataset,round=rnd,anchor_id=pid,negative_id=other,hard_camera_count=len(cams),cameras=' '.join(str(c+1 if dataset=='CARGO' else c) for c in sorted(cams))))
for filename,data in [('prototype_signal_summary.csv',summary),('prototype_signal_cameras.csv',camrows),('prototype_hard_overlap_150_300.csv',images_overlap),('prototype_hard_pairs.csv',pairrows)]:
 with (O/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print('ALL_PROTOTYPE_SIGNALS_DONE',flush=True)
