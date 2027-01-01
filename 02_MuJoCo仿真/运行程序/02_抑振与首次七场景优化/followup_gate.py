"""Run targeted repair and readiness checks before multi-task distillation."""
from pathlib import Path
import json,sys,time,subprocess,os
ROOT=Path(__file__).resolve().parent
DIR=ROOT/'followup'
os.chdir(ROOT)
def feed(*args):
    return subprocess.run([sys.executable,'-B','-u','-X','utf8',*map(str,args)],cwd=ROOT).returncode
def put(name,value):
    p=DIR/name
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    os.replace(tmp,p)
def status(phase,issues):
    put('status.json',dict(phase=phase,issues=issues,updated=time.strftime('%Y-%m-%d %H:%M:%S')))
    print('FOLLOWUP',phase,issues,flush=True)
def prepare(check):
    before=time.time()
    issues=[]
    status('等待两项复现和停步参数校准',issues)
    while not all((DIR/path).exists() for path in ['calibration_done.json','uphill_before.json']):
        check(180)
        if time.time()-before>2400:raise RuntimeError('targeted calibration or diagnosis not available')
        time.sleep(12)
    for key in ['uphill','rough_terrain']:
        ok=False
        status('针对性加强 '+key,issues)
        for worlds in [2048,1024,4096]:
            check(1200)
            if feed('targeted.py',key,worlds,64)==0:
                ok=True;break
            time.sleep(6)
        if not ok:issues.append(key+' targeted GPU trials exhausted; review original candidate with new observer')
    status('对上坡和崎岖地面复测，并筛选教师权重',issues)
    if feed('choose_target.py')!=0:raise RuntimeError('targeted policy verification failed')
    status('两项复测已记录，开始七场景训练',issues)
