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
if __name__=='__main__':
    if not (RUN/'recognition/60/done.json').is_file():raise RuntimeError('pilot not complete')
    if read('recognition/60/done.json')['per_task_collected']!=60:raise RuntimeError()
    launched=psutil.Process(int(Path('recognize.pid').read_text(encoding='utf-8-sig')))
    workers=[p for p in launched.children() if p.pid==25860 and p.name().lower()=="python.exe"]
    assert len(workers)==1
    worker=workers[0]
    assert Path(worker.cwd()).resolve()==RUN and worker.cmdline()[-1]=='recognize.py'
    assert worker.pid==25860 and count()<400
    assert worker.cpu_percent(2)<1. and not (RUN/'recognition/500').exists()
    check(300)
    log('replacing completed pilot idle wait; PID',worker.pid,'RSS MiB',worker.memory_info().rss//1048576)
    worker.terminate();worker.wait(timeout=10)
    log('waiting for 500',mem())
    while count()<500:
        check(180)
        if time.time()-Path('data/status.json').stat().st_mtime>400 and not psutil.pid_exists(int(Path('collect.pid').read_text(encoding='utf-8-sig'))):
            log('collector stalled, resuming from recorded results')
            if child('collect.py'):raise RuntimeError('collector failed')
        time.sleep(12)
    check(180)
    time.sleep(6)
    for attempt in range(2):
        if (RUN/'recognition/500/done.json').is_file():break
        while mem()<1800:
            check(180);time.sleep(10)
        check(180)
        log('recognition full',attempt,mem())
        rc=child('-c',"from recognize import *;torch.cuda.set_per_process_memory_fraction(.42) if torch.cuda.is_available() else None;fit(500,'cuda' if torch.cuda.is_available() else 'cpu')")
        if not rc:break
        time.sleep(40)
    log('full recognition done?',(RUN/'recognition/500/done.json').is_file())
