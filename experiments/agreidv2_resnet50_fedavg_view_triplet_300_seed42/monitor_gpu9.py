#!/usr/bin/env python3
import datetime, sys, time
from pathlib import Path
base=Path('experiments/agreidv2_resnet50_fedavg_view_triplet_300_seed42')
log=base/'train_gpu9.log'; status=base/'status_gpu9.txt'; pid=int(sys.argv[1]);checkpoint=base/'output_manual/round_0300.pth'
def note(s):status.write_text('{} UTC: {}\n'.format(datetime.datetime.utcnow().isoformat(timespec='seconds'),s))
def running():
    try:return 'agreid_meda.py' in Path('/proc/{}/cmdline'.format(pid)).read_bytes().decode().replace('\x00',' ')
    except (FileNotFoundError,ProcessLookupError):return False
while running():
    age=int(time.time()-log.stat().st_mtime) if log.exists() else -1
    note('PID {} running; log age {} s{}'.format(pid,age,'; inspect potential stall' if age>1800 else ''))
    time.sleep(300)
if checkpoint.is_file() and checkpoint.stat().st_size:
    note('training completed: round_0300.pth exists')
else:
    note('training stopped without round_0300.pth; inspect train_gpu9.log')
