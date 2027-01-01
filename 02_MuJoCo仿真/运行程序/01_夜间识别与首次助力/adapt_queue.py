import sys,time,subprocess,psutil
from pathlib import Path
from datetime import datetime
RUN=Path(__file__).resolve().parent
END=datetime(2027,1,1,8).timestamp()
def check(m):
    b=psutil.sensors_battery()
    if time.time()+m>END or (RUN/'STOP.request').exists() or (b and not b.power_plugged):raise InterruptedError()
def log(*arg):print(time.strftime('%H:%M:%S'),*arg,flush=True)

def main():
    start=time.time()
    while not (RUN/'recognition/60/done.json').exists():
        check(300)
        if time.time()-start>1200:raise RuntimeError('pilot recognition not complete')
        time.sleep(8)
    for key in ('uphill','rough_terrain'):
        for n in (2048,1024):
            check(120)
            raw=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            free,temp,util=map(float,raw.strip().split(','))
            if free<3000 or temp>80 or util>80 or psutil.virtual_memory().available<1350*1048576:
                log('waiting for resources',raw);time.sleep(35);continue
            r=subprocess.run([sys.executable,'-B','-u',str(RUN/'adapt.py'),key,str(n)])
            log(key,n,'exit',r.returncode)
            if r.returncode==0:break
            time.sleep(20)
    log('ADAPT QUEUE END')
if __name__=='__main__':
    try:main()
    except InterruptedError as e:log('stop',e)
