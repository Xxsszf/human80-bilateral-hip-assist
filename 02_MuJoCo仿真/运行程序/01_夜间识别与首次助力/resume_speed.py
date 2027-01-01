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
from collections import deque
work=RUN/'parallel';work.mkdir(exist_ok=True)
def sample():
    done=0;steps=0
    for d in Path('data').iterdir():
        if not d.is_dir():continue
        for p in d.glob('*.json'):
            if p.name not in ('status.json','contract.json'):
                done+=1
                steps+=int(round(read(p)['duration_s']*100))
    return time.time(),done,steps
def diff(a,b):
    dt=b[0]-a[0]
    return dict(episodes_per_min=round((b[1]-a[1])*60/dt,2),control_steps_sec=round((b[2]-a[2])/dt),samples=b[1]-a[1])
def main():
    pool={}
    start=sample()
    s=start
    previous=0
    next_slot=10
    last_change=time.time()-30
    limited=False
    n=1
    stats=[]
    minmem=mem()
    try:
        while count()<500:
            check(150)
            time.sleep(4)
            free=mem()
            minmem=min(free,minmem)
            live=[k for k,p in pool.items() if p.poll() is None and not (work/f'pause{k}').exists()]
            if not psutil.pid_exists(int(Path('resume_collect.pid').read_text(encoding='utf-8-sig'))):break
            if free<900 and live:
                (work/f'pause{max(live)}').touch()
                log('memory headroom, retiring helper',max(live),free)
                last_change=time.time()
                limited=True
            if time.time()-last_change<30 or time.time()-s[0]<6:continue
            b=sample()
            cur=diff(s,b)
            row=dict(time=time.strftime('%H:%M:%S'),collectors=1+len(live),available_mib=free,minimum_available_mib=minmem,
                    completed=b[1],cpu_pct=psutil.cpu_percent(.5),**cur)
            stats.append(row)
            put(work/'resume_performance.json',stats)
            log('measured',row)
            s=b;minmem=free;last_change=time.time()
            if b[1]>3410:break
            if not limited and cur['samples']>=20 and cur['control_steps_sec']<.96*previous and live and len(live)>=2:
                log('throughput decreased, reverting one tier')
                (work/f'pause{max(live)}').touch()
                limited=True
            if free>2350 and next_slot<=(12 if Path('assist/performance.json').exists() else 10) and not limited and row['cpu_pct']<75:
                previous=cur['control_steps_sec']
                pool[next_slot]=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','backfill.py',str(next_slot)],cwd=RUN)
                log('testing collectors',len(live)+2)
                next_slot+=1
                last_change=time.time()+10
                s=sample()
    finally:
        for k in pool:(work/f'pause{k}').touch()
        for p in pool.values():p.wait(timeout=40)
    log('parallel sampling ended',sample())
if __name__=='__main__':
    try:main()
    except InterruptedError as e:log('stop',e)
