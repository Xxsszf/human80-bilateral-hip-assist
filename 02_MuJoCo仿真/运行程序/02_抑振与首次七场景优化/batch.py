"""Bounded hands-off run in D:/MyoSuite. No hardware interfaces."""
from pathlib import Path
from datetime import datetime
import sys,json,time,traceback,subprocess,psutil,os
ROOT=Path(__file__).resolve().parent
ORDER=['stair_descent','rough_terrain','start_stop','variable_speed','backward','uphill','downhill']
END=datetime(2027,1,1,18).timestamp()
state=dict(phase='start',completed=[],events=[],issues=[],deadline='2027-01-01 18:00',sim_only=True)
def remaining():return END-time.time()
def guard(reserve=60):
    battery=psutil.sensors_battery()
    if remaining()<reserve or (ROOT/'STOP.request').exists() or (battery and not battery.power_plugged) or psutil.disk_usage(str(ROOT)).free<5*1024**3:raise InterruptedError('time, stop file, AC power or disk')
def log(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)
def note(stage=None):
    if stage is not None:
        state['phase']=stage
        log('STAGE',stage)
    state['updated']=time.strftime('%Y-%m-%d %H:%M:%S')
    t=ROOT/'queue.tmp'
    t.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding='utf8')
    for j in range(20):
        try:t.replace(ROOT/'queue_status.json');break
        except PermissionError:time.sleep(.1)
    try:
        from status_doc import render
        render()
    except Exception as ex:log('summary will retry',str(ex))
def free():
    return psutil.virtual_memory().available//1048576
def launch(*args):
    guard(120);start=time.time()
    args=list(map(str,args))
    note(' '.join(args))
    with subprocess.Popen([sys.executable,'-B','-X','utf8','-u',*args],cwd=ROOT) as p:
        while True:
            try:code=p.wait(timeout=75);break
            except subprocess.TimeoutExpired:note()
    state['events'].append(dict(args=args,rc=code,elapsed_s=round(time.time()-start)))
    log('RETURN',code,args)
    note()
    return code==0
def ready(vram):
    for i in range(30):
        guard(240)
        try:
            q=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=8)
            f,c,u=map(float,q.strip().split(','))
            if f>=vram and c<78 and u<85 and free()>2450:return True
        except Exception as e:log('monitor',str(e))
        if i in [0,10,20]:note('waiting for available memory and GPU')
        time.sleep(10)
    return False
def tiered(command,key,tail):
    for n,need in [(4096,3450),(2048,2900),(1024,2400)]:
        if ready(need) and launch(*command,key,n,*tail):return True
        time.sleep(15)
    state['issues'].append('all tiers failed '+key+' '+str(command))
    return False
def wait_first():
    proc=int((ROOT/'precise.pid').read_text(encoding='utf-8-sig'))
    note('stair_descent in progress')
    while psutil.pid_exists(proc) and not (ROOT/'checkpoints/stair_descent/finished.json').is_file():
        guard(360)
        try:
            p=psutil.Process(proc)
            if 'stair_descent' not in p.cmdline():break
        except psutil.NoSuchProcess:break
        time.sleep(25);note()
    time.sleep(4)
def run():
    wait_first()
    for i,k in enumerate(ORDER):
        guard(240)
        dest=ROOT/'checkpoints'/k/'finished.json'
        if not dest.exists() and remaining()>6600:
            budget=int(min(200,max(56,(remaining()-7300)/max(1,len(ORDER)-i)/6.6)))
            tiered(['runtime.py','train'],k,[budget])
        if dest.exists():state['completed'].append(k)
        else:state['issues'].append('prior individual used for '+k)
        note('completed individual stage '+k)
    opts=[]
    if remaining()>5400 and launch('shared.py','clone'):
        opts.append('distilled')
        prev='distilled'
        for epoch in range(2):
            order=ORDER if epoch==0 else ORDER[::-1]
            for i,k in enumerate(order):
                if remaining()<5500:break
                steps=min(64,int((remaining()-4850)/((2-epoch)*len(ORDER)-i)/6.4))
                if steps<12:break
                name=f'cycle_{epoch}_{i}'
                if tiered(['shared.py','block'],k,[prev+'.pt',name+'.pt',steps]):prev=name
            if prev not in opts:opts.append(prev)
    else:state['issues'].append('distillation skipped or failed')
    if not launch('shared.py','select',*opts):
        state['issues'].append('selection failed')
    selected=ROOT/'joint/selection.json'
    if selected.exists():
        success=launch('shared.py','final')
        if not success:
            state['issues'].append('final test failed')
            if remaining()>2200:success=launch('shared.py','final')
        if success and (ROOT/'final/completed.json').exists():
            note('all tests complete' if not state['issues'] else 'tests complete with exceptions')
            return
    note('incomplete')
if __name__=='__main__':
    try:run()
    except InterruptedError as e:note('stopped '+str(e))
    except Exception as e:note('error '+str(e));traceback.print_exc();sys.exit(1)
    finally:note()
