import sys,time,subprocess,psutil
from pathlib import Path
from datetime import datetime
RUN=Path(__file__).resolve().parent
END=datetime(2027,1,1,8).timestamp()
def check(m):
    b=psutil.sensors_battery()
    if time.time()+m>END or (RUN/'STOP.request').exists() or (b and not b.power_plugged):raise InterruptedError()
def log(*arg):print(time.strftime('%H:%M:%S'),*arg,flush=True)

import json,os
os.chdir(RUN)
def read(p):return json.loads(Path(p).read_text(encoding="utf8"))
def put(p,d):
    path=Path(p);tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)
def mem():return psutil.virtual_memory().available//1048576
def count():return read('data/status.json')['episodes_per_task']
def child(*cmd):
    return subprocess.run([sys.executable,'-B','-X','utf8','-u',*cmd],cwd=RUN).returncode
def totals():
    return sum(len(list(p.glob('*.json'))) for p in Path('data').iterdir() if p.is_dir())
def main():
    pool={}
    start=time.time();n=totals()
    last=start
    slot=20
    log('sampling',n,mem())
    try:
        while count()<500 and n<3420:
            check(180)
            if mem()>2320 and slot<22 and (slot==20 or time.time()-start>20):
                pool[slot]=subprocess.Popen([sys.executable,'-B','-u','backfill.py',str(slot)],cwd=RUN)
                slot+=1
            if mem()<950 and pool:
                (RUN/f'parallel/pause{max(pool)}').touch(exist_ok=True)
                break
            time.sleep(4)
            if time.time()-last>32:
                now=time.time()
                total=totals()
                log('throughput',round((total-n)*60/(now-last),1),'per minute',total,'available',mem(),'additional workers',sum(p.poll()==None for p in pool.values()))
                if n==total:break
                last=now;n=total
    finally:
        for i,p in pool.items():
            (RUN/f'parallel/pause{i}').touch(exist_ok=True)
            p.wait(timeout=40)
    log('done',totals())
if __name__=='__main__':main()
