"""Integrate two focused policies into seven-scene simulation and perform matched tests."""
from pathlib import Path
import sys,time,subprocess,os,json
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
import shared as s
import walk
from evaluation_fix import stable_measure,run_case
from stop_guard import CalibratedGuard
import context_hip as ctx
from datetime import datetime
import numpy as np
import torch
from torch import nn
from copy import deepcopy

ctx.END=datetime(2027,1,1,18).timestamp()
OLD=BASE/'joint/candidate.pt'
FOCUS=BASE/'stair_backward_stability_20270101'
KEYS=('stair_descent','backward')
s.POOL=HERE/'joint'
s.POOL.mkdir(exist_ok=True)
s.install_calibrated_observer()
walk.measure=stable_measure

def origin(key):
    return FOCUS/key/'candidate.pt' if key in KEYS else OLD
s.selected=origin

def phase(label,**details):
    s.put(HERE/'status.json',dict(stage=label,at=time.strftime('%H:%M:%S'),**details))
    s.log('PHASE',label,details)

def imitate():
    torch.manual_seed(7127)
    bank=[]
    g=CalibratedGuard(1,'cpu')
    for k in s.ORDER:
        part=s.collect(k,g)
        bank.append(part)
        s.log('TEACHER',k,str(origin(k)),len(part[0]))
    x,y,g=[torch.cat(t) for t in zip(*bank)]
    weights=torch.cat([torch.full((len(t[0]),),1.75 if k in KEYS else 1.) for k,t in zip(s.ORDER,bank)])
    s.save_pt(s.POOL/'bank.pt',dict(x=x,y=y,g=g,tasks=list(s.ORDER)))
    m=s.actor(OLD).train()
    optimizer=torch.optim.AdamW(m.parameters(),lr=.00045)
    for i in range(48):
        s.check(80)
        for j in torch.randperm(len(x)).split(768):
            pred=m(x[j]+.004*torch.randn_like(x[j]))
            loss=((pred.tanh()-y[j].tanh()).square()*g[j,None]*weights[j,None]).mean()
            optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),.6,error_if_nonfinite=True)
            optimizer.step()
        if i+1 in (16,32,48):
            s.record(s.POOL/f'distilled_{i+1}.pt',m,'shared',i+1,0,'targeted distillation')
            s.log('DISTILLED',i+1)
def block(key,n,src,dst,nstep):
    with s.exclusive():s.block(key,int(n),s.POOL/src,s.POOL/dst,int(nstep))

def known(key):
    v=s.get(FOCUS/key/'challenge_old.json')
    return tuple(v['case'])

def rank_one(name,path):
    m=s.actor(path)
    g=CalibratedGuard(1,'cpu')
    dest=HERE/'ranking'/name
    dest.mkdir(exist_ok=True,parents=True)
    stress=s.regression(m,f'{HERE.name}/ranking/{name}',seed=78137,n=36)
    rows={}
    hard={}
    for k in s.ORDER:
        e=s.build_env(k)
        rows[k]=walk.validation_both(e,m,g,dest/k)
        if k in KEYS:
            # Previously identified challenge cases are explicit regression cases.
            d=run_case(e,known(k),g,m)
            hard[k]=d
    focus=[r for k in KEYS for r in rows[k].values()]
    allr=[r for w in rows.values() for r in w.values()]
    ok=stress['passive']==stress['n'] and stress['switch']==stress['coast']==21
    risk=sum(z['numerical_instability'] for z in allr)
    def cost(r):
        new=r['assisted']; zero=r['zero']
        if not new['success']:return 1.5
        return new['path_rmse_m']+new['final_error_m']
    # Focus on difficult starts, ordinary/lagged gait and then retention on the other scenes.
    rank=[int(ok),-risk,sum(r['assisted']['success'] for r in hard.values()),
        sum(bool(r['paired'] and r['paired']['tracking_ok']) for r in hard.values()),
        min(r['gait_ok'] for r in focus),sum(r['gait_ok'] for r in focus),
        -round(sum(cost(r) for r in hard.values()),6),sum(r['gait_ok'] for r in allr),
        sum(r['active'] for r in allr),-round(sum(r['mean_effort_change_pct'] or 0. for r in allr),6)]
    d=dict(name=name,source=str(path),rank=rank,pressure=stress,focus=hard,validation=rows)
    s.put(dest/'score.json',d)
    s.log('UNIFIED RANK',name,rank)
    return d

def choose(options):
    best=None
    for name,path in options:
        d=rank_one(name,path)
        if name=='prior_unified':continue
        if not d['rank'][0] or d['rank'][1]!=0:continue
        if best is None or d['rank']>best['rank']:
            best=d
    if best is None:
        raise RuntimeError('No merged candidate passed the independent vibration screen')
    s.pack(Path(best['source']),s.POOL/'candidate.pt',best['name'])
    s.put(s.POOL/'selection.json',best)

def recorded_replay(env,case,policy):
    step,result=env.step,env.result
    unstable=False
    def checked_step(command):
        nonlocal unstable
        try:return step(command)
        except FloatingPointError as error:
            if str(error)!='physics':raise
            unstable=True
            return True
    def checked_result():
        if unstable:return dict(success=False,outcome='numerical_instability')
        return result()
    env.step=checked_step
    env.result=checked_result
    try:return s.simulate(env,case,CalibratedGuard(1,'cpu'),policy)
    finally:
        env.step=step
        env.result=result

def test_one(key):
    dest=HERE/'final'/key
    dest.mkdir(parents=True,exist_ok=True)
    e=s.build_env(key)
    old=s.actor(OLD);new=s.actor(s.POOL/'candidate.pt')
    for split,noise,tag in [('test',False,'test'),('fresh',False,'fresh'),('val',True,'delay')]:
        cached=BASE/'final'/key/(tag+'.json')
        z=s.get(cached)
        # Replay the exact archived start values, including their order and control-free counterpart.
        sensor=CalibratedGuard(1,'cpu')
        rows=[]
        for old_row in z['cases']:
            s.check(30)
            rows.append(run_case(e,tuple(old_row['case']),sensor,new,old_row['zero'],noise))
        summary=walk.score(e,rows)
        summary['numerical_instability']=sum(r['assisted'].get('outcome')=='numerical_instability' for r in rows)
        out=dict(results=summary,cases=rows)
        s.put(dest/f'{tag}_old.json',z);s.put(dest/f'{tag}_new.json',out)
    selections=[('standard',(0,0.,0.))]
    if key in KEYS:
        selections.append(('challenge',known(key)))
        source=s.get(dest/'fresh_old.json')['cases']
        other=[a for a in source if a['zero']['success'] and a['assisted']['success'] and a['paired'] and not a['paired']['tracking_ok']]
        if other:
            selections.append(('extra_challenge',tuple(max(other,key=lambda a:a['assisted']['final_error_m'])['case'])))
    for label,c in selections:
        base=None
        if label!='standard':
            base=s.simulate(e,c,None,None)[0]
            s.put(dest/(label+'_compare.json'),{tag:run_case(e,c,CalibratedGuard(1,'cpu'),m,base)
                                                 for tag,m in [('old',old),('new',new)]})
        if label=='extra_challenge':continue
        traces={}
        for tag,policy in [('old',old),('new',new)]:
            r,x,q=recorded_replay(e,c,policy)
            traces[tag]=x;traces['qpos_'+tag]=q
            s.put(dest/f'{label}_{tag}.json',dict(case=c,result=r))
        np.savez_compressed(dest/f'{label}.npz',**traces)
    s.put(dest/'done.json',dict(task=key))
    s.log('UNIFIED TEST DONE',key)

def launch(*args):
    s.check(100)
    return subprocess.run([sys.executable,'-B','-u','-X','utf8',str(Path(__file__).resolve()),*map(str,args)],cwd=HERE).returncode

def orchestrate():
    phase('seven-scene distillation')
    imitate()
    prev='distilled_48.pt'
    options=[('prior_unified',OLD),('distilled_16',s.POOL/'distilled_16.pt'),('distilled_48',s.POOL/prev)]
    for i,k in enumerate(['stair_descent','backward','stair_descent','backward']):
        nxt=f'joint_{i+1}.pt'
        phase('paired PPO',motion=k,block=i+1)
        for n in (4096,2048,1024):
            if launch('block',k,n,prev,nxt,24)==0:
                prev=nxt
                break
        else:s.log('BLOCK SKIPPED',k)
        if i in (1,3) and not any(p.name==prev for _,p in options):options.append((Path(prev).stem,s.POOL/prev))
    phase('validation selection')
    choose(options)
    phase('full held-out and perturbation tests')
    m=s.actor(s.POOL/'candidate.pt')
    vibration=s.regression(m,f'{HERE.name}/final',seed=295031,n=80)
    waiting=list(s.ORDER);alive={};retries={}
    while waiting or alive:
        s.check(90)
        while waiting and len(alive)<3 and s.psutil.virtual_memory().available//1048576>1800:
            k=waiting.pop(0)
            alive[k]=subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(Path(__file__).resolve()),'test',k],cwd=HERE)
        for k,p in list(alive.items()):
            rc=p.poll()
            if rc is None:continue
            alive.pop(k)
            if not rc:continue
            retries[k]=retries.get(k,0)+1
            if retries[k]>1:raise RuntimeError('test failed twice '+k)
            waiting.append(k)
        time.sleep(2)
    s.put(HERE/'final'/'completed.json',dict(stability=vibration,finished=time.strftime('%H:%M:%S')))
    phase('exporting replays')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(HERE/'export.py')],cwd=HERE,check=True)
    phase('complete')

if __name__=='__main__':
    if len(sys.argv)==1:orchestrate()
    elif sys.argv[1]=='block':block(*sys.argv[2:])
    elif sys.argv[1]=='test':test_one(sys.argv[2])
    elif sys.argv[1]=='verify':
        parent=BASE/'unified_focus_20270101'
        phase('waiting for candidate comparison')
        until=time.time()+1200
        while not (parent/'final/completed.json').exists():
            s.check(100)
            if time.time()>until:raise TimeoutError('original final unfinished')
            time.sleep(10)
        previous=s.get(parent/'joint/selection.json')
        options=[s.get(f) for f in (parent/'ranking').glob('blend_*/score.json')]
        options=[d for d in options if d['rank'][0] and d['rank'][1]==0 and d['rank']>previous['rank']]
        if not options:
            phase('no stronger alternative')
            sys.exit(0)
        selected=max(options,key=lambda d:d['rank'])
        s.pack(Path(selected['source']),s.POOL/'candidate.pt',selected['name'])
        s.put(s.POOL/'selection.json',selected)
        phase('full held-out and perturbation tests',candidate=selected['name'])
        m=s.actor(s.POOL/'candidate.pt')
        vibration=s.regression(m,f'{HERE.name}/final',seed=831041,n=80)
        waiting=list(s.ORDER)
        active={}
        while waiting or active:
            s.check(100)
            while waiting and len(active)<3 and s.psutil.virtual_memory().available//1048576>1650:
                k=waiting.pop(0)
                active[k]=subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(Path(__file__).resolve()),'test',k],cwd=HERE)
            for k,p in list(active.items()):
                rc=p.poll()
                if rc is None:continue
                del active[k]
                if rc:raise RuntimeError('verification failed: '+k)
            time.sleep(2)
        s.put(HERE/'final'/'completed.json',dict(stability=vibration,finished=time.strftime('%H:%M:%S')))
        phase('exporting replays')
        subprocess.run([sys.executable,'-B','-u','-X','utf8',str(HERE/'export.py')],cwd=HERE,check=True)
        phase('complete')
