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
def gpu():
    return list(map(float,subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')))
def main():
    # Reserve RAM once CPU-only tiers have been sampled. Leave primary and first helper intact.
    start=time.time()
    while time.time()-start<130 and count()<500:
        check(300)
        if max(r['collectors'] for r in read('parallel/performance.json'))>=4:break
        time.sleep(3)
    for i in range(2,6):
        (RUN/f'parallel/pause{i}').touch(exist_ok=True)
    time.sleep(5)
    (RUN/'assist').mkdir(exist_ok=True)
    tested=[]
    for n in [1024,2048,4096,6144,8192]:
        check(180)
        f,temp,u=gpu()
        if mem()<2800 or temp>78 or f<3600 or u>70:
            log('waiting resources',mem(),f,temp,u);time.sleep(25)
            f,temp,u=gpu()
            if mem()<2700 or f<3600 or temp>78 or u>70:break
        if len(tested)>=2:
            a,b=tested[-2:]
            d=max(0,a['free_mib']-b['free_mib'])/(b['worlds']-a['worlds'])
            if b['free_mib']-d*(n-b['worlds'])<1200:
                log('no headroom',n);break
        log('starting GPU test',n,'available',mem(),f)
        rc=child('paired_gpu.py',str(n))
        if rc:log('probe exit',rc);break
        r=read(f'assist/bench_{n}.json')
        log('measured',r)
        if not r['usable']:break
        tested.append(r)
        if len(tested)>2 and r['pair_steps_per_s']<.9*max(x['pair_steps_per_s'] for x in tested):break
        time.sleep(4)
    if tested:
        speed=max(r['pair_steps_per_s'] for r in tested)
        best=min(r['worlds'] for r in tested if r['pair_steps_per_s']>=speed*.97)
        put('assist/performance.json',dict(tested=tested,recommended_worlds=best))
        log('RECOMMENDED',best)
    else:log('no verified tier')
if __name__=='__main__':main()
