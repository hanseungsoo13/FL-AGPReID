import csv,json
from pathlib import Path
from statistics import mean
O=Path('experiments/cargo_five_metrics_20261228')
folders={'Centralized':'../../logs/cargo_resnet50_shared_centralized_lr005_300_seed42','FedAvg':'../../logs/cargo_resnet50_camera_fedavg_lr005_300_seed42','Prototype':'../../logs/cargo_resnet50_camera_prototype_lr005_300_seed42','MOON':'../../logs/cargo_resnet50_camera_moon_lr005_300_seed42','FedRCL':'../../logs/cargo_resnet50_camera_fedrcl_lr005_300_seed42'}
def read(name):
 with (O/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
 with (O/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for n in ('extract','extract_ag_raw','train_retrieval','test_errors','test_errors_ag','prototype_signals','directions'):
 assert (O/(n+'.exit')).read_text().strip()=='0',(n,'failed')
train=read('train_map.csv');assert len(train)==50
err=read('test_errors_per_query.csv');assert len(err)==5*2*312
agerr=read('agreid_test_errors_per_query.csv');assert len(agerr)==3*2*8499
report=[]
for model,path in folders.items():
 for protocol in ('ALL','AA','GG','AG','GA'):
  t={};u={};valid={}
  for rnd in (150,300):
   t[rnd]=float(next(r['mAP_pct'] for r in train if r['model']==model and int(r['round'])==rnd and r['protocol']==protocol))
   d=json.load(open(Path(path)/('eval_round%04d.json'%rnd)));metric=d['overall'] if protocol=='ALL' else d['view_protocols'][protocol];u[rnd]=float(metric['mAP'])*100;valid[rnd]=metric['valid_queries']
   if protocol=='ALL':
    x=[r for r in err if r['model']==model and int(r['round'])==rnd];rank1=sum(int(r['rank_first_positive'])==1 for r in x)/len(x)
    assert abs(rank1-float(metric['rank1']))<1e-10,(model,rnd,rank1,metric['rank1'])
  report.append(dict(model=model,protocol=protocol,train_150=t[150],train_300=t[300],train_change=t[300]-t[150],test_150=u[150],test_300=u[300],test_change=u[300]-u[150],test_valid_queries=valid[150]))
write('map_comparison.csv',report);print('MAP_ROWS',len(report),'rank1 all 10 checkpoints match official')
r=read('directions.csv');ds=[]
for dataset,models in [('CARGO',folders),('AG-ReIDv2',('Prototype','FedAvg','FedRCL'))]:
 for model in models:
  for split in ('train','test'):
   for kind in ('view_A_G','cross_camera','within_camera_split'):
    x={round_: [z for z in r if z['dataset']==dataset and z['model']==model and z['split']==split and z['kind']==kind and int(z['round'])==round_] for round_ in (150,300)}
    assert len(x[150])==len(x[300]) and len(x[150])>0,(dataset,model,split,kind,len(x[150]),len(x[300]))
    a,b=x[150],x[300];f=lambda arr,k:mean(float(z[k]) for z in arr)
    ds.append(dict(dataset=dataset,model=model,split=split,kind=kind,camera_groups=len(a),mean_ids_per_group=f(a,'ids'),cos_150=f(a,'mean_cos'),cos_300=f(b,'mean_cos'),cos_change=f(b,'mean_cos')-f(a,'mean_cos'),len_source_150=f(a,'mean_len_source'),len_source_300=f(b,'mean_len_source'),len_target_150=f(a,'mean_len_target'),len_target_300=f(b,'mean_len_target')))
write('directions_summary.csv',ds);print('DIRECTION_SUMMARY',len(ds))
for model in folders:
 for protocol in ('ALL','AA','GG','AG','GA'):
  z=next(x for x in report if x['model']==model and x['protocol']==protocol)
  print('MAP',model,protocol,round(z['train_150'],2),round(z['train_300'],2),round(z['test_150'],2),round(z['test_300'],2))
for dataset in ('CARGO','AG-ReIDv2'):
 for split in ('train','test'):
  for kind in ('view_A_G','cross_camera','within_camera_split'):
   z=next(x for x in ds if x['dataset']==dataset and x['model']=='Prototype' and x['split']==split and x['kind']==kind)
   print('DIRECTION',dataset,split,kind,round(z['cos_150'],4),round(z['cos_300'],4),'ids',round(z['mean_ids_per_group'],1))
