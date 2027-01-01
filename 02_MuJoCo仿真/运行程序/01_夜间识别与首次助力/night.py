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
    for i in range(24):
        try:tmp.replace(path);return
        except PermissionError:
            if i==23:raise
            time.sleep(.1+i*.01)
def mem():return psutil.virtual_memory().available//1048576
def count():return read('data/status.json')['episodes_per_task']
def child(*cmd):
    return subprocess.run([sys.executable,'-B','-X','utf8','-u',*cmd],cwd=RUN).returncode
import traceback
A=Path('assist')
U=A/'unified'
tasks=['start_stop','variable_speed','uphill','downhill','stair_descent','backward','rough_terrain']
summary={'tasks':tasks,'end':'2027-01-01 08:00 Asia/Shanghai','sim_only':True,'commands':[]}
def update(stage):
    summary.update(stage=stage,updated=time.strftime('%Y-%m-%d %H:%M:%S'))
    put('night_status.json',summary)
    log('STAGE',stage)
    final_report()
def proc(*args):
    check(100)
    update(' '.join(map(str,args)))
    t=time.time()
    with subprocess.Popen([sys.executable,'-B','-u','-X','utf8',*map(str,args)],cwd=RUN) as p:
        while True:
            try:ret=p.wait(timeout=100);break
            except subprocess.TimeoutExpired:final_report()
    summary['commands'].append(dict(cmd=list(map(str,args)),exit=ret,seconds=round(time.time()-t)))
    update('exit '+str(ret))
    return ret==0
def cool():
    for _ in range(16):
        check(110)
        try:
            f,temp,use=map(float,subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
            if f>3500 and temp<78 and use<75 and mem()>2600:return True
        except Exception as ex:log('GPU state',str(ex))
        time.sleep(10)
    return False
def final_report():
    try:
        from report import render
        render()
    except Exception as ex:log('report retry later',ex)
def choice(r):
    s=r['results']
    avg=s['mean_effort_change_pct']
    ok=(r['passive']['all_pass'] and r['rows'][0]['assisted']['success'] and
            s['gait_ok']>=max(6,s['zero_success']-1) and s['active']>=6 and s['improved']>=1
            and avg is not None and avg<0)
    return [int(ok),*r['selection']]
def launch(k,version,tiers,seconds,tag,init=None):
    for tier in tiers[:2]:
        if not cool():continue
        extras=[] if init is None else [init]
        if proc('specialist.py','train',k,version,tier,seconds,tag,*extras):return True
        time.sleep(20)
    return False
def active(pid):
    try:return psutil.pid_exists(int(Path(pid).read_text(encoding='utf-8-sig')))
    except (OSError,ValueError):return False
def main():
    update('waiting for benchmark')
    while not (A/'performance.json').exists():
        check(300)
        if not active('probe_gpu.pid'):
            raise RuntimeError('GPU probing failed')
        time.sleep(5)
    perf=read(A/'performance.json')
    n=perf['recommended_worlds']
    tiers=[d['worlds'] for d in perf['tested'] if d['usable'] and d['worlds']<=n][::-1]
    summary.update(tiers=tiers)
    update('waiting for final recognition model')
    wait=time.time()
    while not Path('recognition/500/done.json').exists():
        check(500)
        if time.time()-wait>4200 or not active('recognition_wait.pid'):break
        time.sleep(12)
        if int(time.time()-wait)%72<12:final_report()
    version=500 if Path('recognition/500/done.json').exists() else 60
    quality=read(f'recognition/{version}/tcn_validation.json')
    if quality['macro_f1']<.75 or quality['phase_mae_cycle'] is None:raise RuntimeError('motion model failed validation')
    summary['sensor_model']=version
    # Hold out the final test split. Do not choose models or settings using its scores.
    eligible=[];finished=[];sources={};scores={}
    for k in tasks:
        check(2100)
        out=A/'special'/k
        budget=int(min(2200,max(360,(END-time.time()-5300)/(len(tasks)-tasks.index(k)))))
        if not launch(k,version,tiers,budget,'special'):continue
        if read(out/'result.json')['status']!='finished':continue
        finished.append(k)
        sources[k]='special'
        scores[k]=choice(read(out/'candidate.json'))
        if scores[k][0]:eligible.append(k)
        summary.update(specialists=finished,eligible=eligible,sources=sources)
        put(A/'sources.json',sources)
        update('validated '+k)
    # Extra trials only with sufficient time reserved for consolidation and both sets of test cases.
    for k in sorted(finished,key=lambda key:(scores[key][0],scores[key][5])):
        if scores[k][0] and scores[k][5]>=5:continue
        reserve=4200+len(finished)*240+max(2,len(eligible))*730
        budget=int(min(1000,END-time.time()-reserve))
        if budget<440:break
        source=A/'special'/k/'candidate.pt' if scores[k][1] and scores[k][2] else None
        if not launch(k,version,tiers,budget,'retry',source):continue
        path=A/'retry'/k
        if read(path/'result.json')['status']!='finished':continue
        score=choice(read(path/'candidate.json'))
        if score>scores[k]:
            sources[k]='retry'
            scores[k]=score
            if score[0] and k not in eligible:eligible.append(k)
            put(A/'sources.json',sources)
        update('rechecked '+k)
    joint=[]
    reserve=len(finished)*140+len(eligible)*140+720
    if len(eligible)>=2 and END-time.time()>reserve+900 and proc('joint.py','distill',version,*eligible):
        included=read(U/'included.json')
        options=['distilled.pt']
        prev=options[0]
        for cycle in range(2):
            order=included if cycle==0 else included[::-1]
            for j,k in enumerate(order):
                if END-time.time()<reserve+600:break
                duration=int(min(560.,(END-time.time()-reserve-350)/max(1,(2-cycle)*len(order)-j)))
                if duration<115:break
                dst=f'round{cycle}_{j}.pt'
                if cool() and proc('joint.py','block',version,k,n,duration,prev,dst):prev=dst
            if prev not in options:options.append(prev)
        if proc('joint.py','select',version,*options):joint=included
    for k in finished:
        if END-time.time()<155:break
        proc('specialist.py','test',k,version,A/sources[k]/k/'candidate.pt','special')
        if k in joint and END-time.time()>155:
            proc('specialist.py','test',k,version,U/'candidate.pt','joint')
        final_report()
    update('queue complete' if len(finished)==len(tasks) and all((A/'test'/'special'/k/'delay_noise.json').is_file() for k in finished) and not any(c['exit'] for c in summary['commands']) else 'queue ended with skipped or failed stages')
if __name__=='__main__':
    try:main()
    except InterruptedError:update('stopped by time, power or STOP.request')
    except Exception as ex:
        update('error '+str(ex));traceback.print_exc();sys.exit(1)
    finally:final_report()
