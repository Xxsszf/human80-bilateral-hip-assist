from pathlib import Path
import sys,os,math,time,subprocess
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import shared as s
import paired_precise as pair
import walk
from evaluation_fix import stable_measure
from stop_guard import CalibratedGuard
import context_hip as ctx
import numpy as np
import torch
from copy import deepcopy
from datetime import datetime
ctx.END=datetime(2027,1,1,18).timestamp()
OLD=s.POOL/'candidate.pt'
KEYS=('stair_descent','backward')
walk.measure=stable_measure
s.install_calibrated_observer()

def rank(v):
    a,b=v['clean'],v['delay']
    fails=sum(x.get('numerical_instability',0) for x in (a,b))
    jitter=sum(x.get('mean_path_penalty',0) for x in (a,b))
    return [-fails,min(a['gait_ok'],b['gait_ok']),a['gait_ok']+b['gait_ok'],
        a['both_complete']+b['both_complete'],-round(jitter,7),a['improved']+b['improved']]

def assess(e,m,d):
    d.mkdir(exist_ok=True,parents=True)
    sensor=CalibratedGuard(1,'cpu')
    v={}
    for label,noisy in [('clean',False),('delay',True)]:
        z=stable_measure(e,m,sensor,'val',noise=noisy)
        r=z['results']
        r['mean_path_penalty']=float(np.mean([
            max(0.,case['assisted']['path_rmse_m']-case['zero']['path_rmse_m'])+
            max(0.,case['assisted']['final_error_m']-case['zero']['final_error_m'])
            if case['paired'] and case['paired']['complete'] else .15
            for case in z['cases'] if case['zero']['success']]))
        v[label]=r
        s.put(d/(label+'.json'),z)
    return v

def train(key,n,updates,shift):
    dest=HERE/key
    dest.mkdir(exist_ok=True)
    default=s.refine.init
    s.refine.init=lambda seed:default(seed+shift)
    with s.exclusive():
        learner,e,diff=s.begin_paired_block(key,n,OLD)
        # Penalize action spikes and excess tracking error, with less exploration.
        learner.noise=.083
        old_step=learner.env.step
        def stable_step(action):
            previous=learner.env.tau.clone()
            r,done,diagnostics=old_step(action)
            applied=learner.env.tau
            extra=(applied-action).abs().sum(1)
            energy=(applied-previous).square().sum(1)
            return r-.033*extra-.049*energy,done,diagnostics
        learner.env.step=stable_step
        for i in range(1,updates+1):
            s.check(90)
            stats=learner.step()
            if i==1 or i%8==0:
                f,temp,use=s.health()
                s.log('FOCUS LEARN',key,n,i,learner.total,round(temp,1),f,stats.get('active'))
                s.put(dest/'progress.json',dict(key=key,worlds=n,updates=i,total=updates,steps=learner.total,temp=temp))
            if i in (16,32,48,64) or i==updates:
                s.record(dest/f'gpu_{i}.pt',learner.actor,key,i,learner.total,'focused stability PPO')
        s.put(dest/'training_done.json',dict(worlds=n,updates=updates,steps=learner.total))

def select(key):
    dest=HERE/key
    dest.mkdir(exist_ok=True)
    e=s.build_env(key)
    options=[('old',OLD),('prior_individual',s.teacher(key))]
    options.extend((p.stem,p) for p in sorted(dest.glob('gpu_*.pt')))
    for scale in (.82,.66):
        m=s.actor(OLD)
        with torch.no_grad():
            m.net[-1].weight.mul_(scale);m.net[-1].bias.mul_(scale)
        p=dest/f'soft_{scale:.2f}.pt'
        s.record(p,m,key,0,0,'stability torque ablation')
        options.append((p.stem,p))
    ranked=[]
    for name,path in options:
        s.check(110)
        m=s.actor(path)
        v=assess(e,m,dest/'validation'/name)
        score=rank(v)
        ranked.append((score,name,path,v))
        s.log('FOCUS VAL',key,name,score)
    for score,name,path,v in sorted(ranked,reverse=True,key=lambda row:row[0]):
        m=s.actor(path)
        # Reject candidates with a recurrence in any of the stop tests.
        pressure=s.regression(m,f'{HERE.name}/{key}/pressure/{name}',seed=28401,n=36)
        ok=(pressure['passive']==pressure['n'] and pressure['coast']==pressure['switch']==21 and pressure['settled']==42)
        if not ok:
            continue
        s.pack(path,dest/'candidate.pt',f'{key}_{name}')
        s.put(dest/'selection.json',dict(rank=score,name=name,validation=v,pressure=pressure,recorded=True))
        return
    raise RuntimeError('no candidate passed the stability screen for '+key)

def verify_one(key):
    d=HERE/key
    m=s.actor(d/'candidate.pt')
    baseline=s.actor(OLD)
    s.regression(m,f'{HERE.name}/{key}/pressure_final',seed=73011,n=80)
    e=s.build_env(key)
    for split,noisy in [('test',False),('fresh',False),('val',True)]:
        for name,policy in [('old',baseline),('new',m)]:
            z=stable_measure(e,policy,CalibratedGuard(1,'cpu'),split,noise=noisy)
            s.put(d/f'{split}_{name}.json',z)
            s.log('FOCUS TEST',key,split,name,z['results'])
    prior=s.get(d/'test_old.json')['cases']
    verified=s.get(d/'test_new.json')['cases']
    failed=[x for x,y in zip(prior,verified) if x['zero']['success'] and x['assisted']['success'] and not x['paired']['tracking_ok'] and y['assisted'].get('outcome')!='numerical_instability']
    chosen=max(failed,key=lambda x:x['assisted']['final_error_m']-x['zero']['final_error_m']) if failed else prior[0]
    for name,case in [('standard',(0,0.,0.)),('challenge',tuple(chosen['case']))]:
        traces={}
        for label,model in [('old',baseline),('new',m)]:
            result,x,q=s.simulate(e,case,CalibratedGuard(1,'cpu'),model)
            traces[label]=x
            traces['qpos_'+label]=q
            s.put(d/f'{name}_{label}.json',dict(case=case,result=result))
        np.savez_compressed(d/f'{name}.npz',**traces)

def orchestrate():
    for key in KEYS:
        done=False
        for worlds,shift in [(4096,71),(2048,931),(1024,1901),(1024,491)]:
            code=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'train',key,str(worlds),'48',str(shift)],cwd=HERE).returncode
            if code==0:
                done=True
                break
        s.log('FOCUS GPU DONE',key,done)
        if not done:raise RuntimeError('all GPU attempts failed for '+key)
    for key in KEYS:
        select(key)
        verify_one(key)
    s.put(HERE/'training_and_tests_done.json',dict(models=list(KEYS),actual_finish=time.strftime('%Y-%m-%d %H:%M:%S')))
    subprocess.run([sys.executable,'-B','-u',str(HERE/'replay_focus.py')],cwd=HERE,check=True)
    s.put(HERE/'finished.json',dict(models=list(KEYS),actual_finish=time.strftime('%Y-%m-%d %H:%M:%S')))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='train':train(sys.argv[2],*(int(x) for x in sys.argv[3:]))
    else:orchestrate()
