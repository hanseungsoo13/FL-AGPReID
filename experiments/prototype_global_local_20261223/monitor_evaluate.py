#!/usr/bin/env python3
"""Track the training process and evaluate saved rounds after it exits."""
import datetime, os, subprocess, sys, time
from pathlib import Path
base=Path('experiments/prototype_global_local_20261223')
status=base/'status.txt'; log=base/'train.log'; pid=int(sys.argv[1])
output=base/'cargo_prototype_global_local_seed42_60rounds_output'
def note(s):
    status.write_text('{} UTC: {}\n'.format(datetime.datetime.utcnow().isoformat(timespec='seconds'),s))
def alive():
    try:
        return 'train_prototype_global_local.py' in Path('/proc/{}/cmdline'.format(pid)).read_bytes().decode().replace('\x00',' ')
    except (FileNotFoundError,ProcessLookupError):return False
while alive():
    age=int(time.time()-log.stat().st_mtime) if log.exists() else -1
    note('training PID {} running; log age {} s{}'.format(pid,age,' (no recent log; inspect)' if age>1800 else ''))
    time.sleep(300)
if not (output/'round_60.pth').is_file():
    note('training exited without round_60.pth; inspect train.log');sys.exit(1)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='9',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
for r in (20,40,60):
    ck=output/'round_{:02d}.pth'.format(r)
    if not ck.is_file():note('missing checkpoint {}'.format(ck));sys.exit(1)
    note('evaluating round {} on GPU 9'.format(r))
    cmd=['/root/workplace/miniconda3/envs/fastreid/bin/python','-u','tools/eval_camera_fl_fast.py','--checkpoint',str(ck),'--output',str(base/'round_{}_eval.json'.format(r)),'--batch-size','64']
    with (base/'round_{}_eval.log'.format(r)).open('w') as f:
        rc=subprocess.call(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
    if rc:note('round {} evaluation failed with exit {}; inspect evaluation log'.format(r,rc));sys.exit(rc)
note('training and evaluation complete: rounds 20, 40, 60')
