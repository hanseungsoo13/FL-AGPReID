import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from fastreid.federated.checkpoints import load_checkpoint
from experiments.camera_transfer_20261228.replay_engine import train
SPECS=[('FedAvg',Path('../../experiments/agreidv2_resnet50_fedavg_camera_triplet_300_seed42/output')),('Prototype',Path('logs/agreidv2_resnet50_camera_prototype_300_seed42')),('FedRCL',Path('logs/agreidv2_resnet50_camera_fedrcl_300_seed42'))]
for name,folder in SPECS:
 for rnd in (150,300):
  path=(folder/('round_%04d.pth'%rnd)).resolve()
  _,ck=load_checkpoint(path,expected='resnet')
  cfg=dict(ck['config']); cfg['RESUME_CHECKPOINT']=str(path)
  cfg['OUTPUT']='experiments/camera_transfer_20261228/replay_%s_%d'%(name,rnd)
  if name=='FedAvg':
   cfg.pop('WARMUP_ROUNDS',None); cfg.pop('AUGMENTATION_SCALE',None)
   cfg['METHOD']='fedavg'; cfg['BACKEND']='torchvision_resnet50'
  print('REPLAY_START',name,rnd,flush=True)
  train(cfg)
  print('REPLAY_DONE',name,rnd,flush=True)
