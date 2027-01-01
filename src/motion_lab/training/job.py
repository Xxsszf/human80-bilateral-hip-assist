"""One GPU task per process. The parent holds the queue/probe lock."""
import os
import signal
import sys
import time
from pathlib import Path
from copy import deepcopy
import torch
import numpy as np
from .plan import ROOT, plan, log, get, put, all_profiles, check_profile, settings
from .tracking import Scene, Actor
from .evaluate import evaluate
from .learner import Learner

STOP=ROOT/'STOP.request'
interrupted=False


def request_stop(*_):
    global interrupted
    interrupted=True


def stopping():
    return interrupted or STOP.exists()


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def write_model(path,content):
    tmp=path.with_suffix('.part')
    torch.save(content,tmp)
    os.replace(tmp,path)


def choose_start(actor,scene,folder,cfg):
    latest=folder/'latest.pt'
    if latest.is_file():
        ck=load(latest)
        if (ck.get('task'),ck.get('reference'),ck.get('format'))!=(scene.key,scene.fingerprint,1):
            raise ValueError("断点与本任务、模型或轨迹不兼容")
        actor.load_state_dict(ck['actor'])
        return ck,str(latest)
    if cfg['transfer_previous_passed']:
        order=cfg['order']
        for key in reversed(order[:order.index(scene.key)]):
            prev=ROOT/key/'run'
            if not (prev/'summary.json').exists() or not (prev/'best.pt').is_file():
                continue
            if get(prev/'summary.json')['state']!='passed':continue
            ck=load(prev/'best.pt')
            if ck.get('task')!=key or ck.get('format')!=1 or not ck['report']['passed']:
                continue
            actor.load_state_dict(ck['actor'])
            return None,str(prev/'best.pt')
    init=ROOT/cfg['base_policy']
    if init.is_file():
        actor.import_walk(init)
        return None,str(init)
    return None,'fresh'


def begin(key,n,minutes):
    signal.signal(signal.SIGINT,request_stop)
    cfg=plan()
    profile=all_profiles()[key]
    if n>check_profile(key,profile) or n not in [r['envs'] for r in profile['measurements']
        if r.get('usable') and r['free_mib']>=1024]:
        raise ValueError("并行数必须为不超过推荐值且通过实测的档位")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    seed=cfg['seed']+cfg['order'].index(key)
    torch.manual_seed(seed)
    scene=Scene(key)
    refine=os.environ.get('MOTION_LAB_REFINING')=='1'
    folder=ROOT/key/('refined' if refine else 'run')
    if refine:
        import hashlib
        from .refinement import ORDER,extend,VERSION,DESCENTS,stability_stats
        if key not in ORDER:raise ValueError(key)
        original=ROOT/key/'run'
        baseline=get(folder/'baseline.json')
        if baseline['baseline_sha256']!=hashlib.sha256((original/'best.pt').read_bytes()).hexdigest():
            raise RuntimeError('优化前模型已更新，需重测基线')
    folder.mkdir(exist_ok=True)
    actor=Actor(scene)
    source=original if refine and not (folder/'latest.pt').exists() else folder
    if refine and not (source/'latest.pt').is_file():raise RuntimeError('缺少原始续训断点')
    resume,init=choose_start(actor,scene,source,cfg)
    stamp=dict(format=1,task=key,reference=scene.fingerprint)
    if resume:
        torch.manual_seed(seed+resume['update'])
    best=folder/'best.pt'
    top=None
    if refine:
        stamp['refinement']='stability_v1' if key in DESCENTS else VERSION
        if not best.exists():
            prior=load(original/'best.pt')
            if prior['reference']!=scene.fingerprint or prior['task']!=key:raise ValueError('策略或场景不匹配')
            write_model(best,{**stamp,'actor':prior['actor'],'report':baseline})
            put(folder/'best.json',baseline)
            del prior
    if best.exists():
        stored=load(best)
        if any(stored.get(k)!=v for k,v in stamp.items()):
            raise RuntimeError("旧最佳模型不匹配，请核对 run 目录")
        top=stored['report']
        del stored
    print(f"{key}  envs={n}  init={init}  budget={minutes:g} min",flush=True)
    if stopping():return 130
    torch.cuda.set_device(0)
    torch.cuda.set_stream(torch.cuda.Stream())
    agent=Learner(scene,actor,profile,n,resume,refine=refine)
    del resume
    log(folder,dict(event='begin',source=init,envs=n,minutes=minutes,steps=agent.steps))
    put(folder/'summary.json',dict(state='running',**stamp,init=init))
    saved=-1
    def save():
        nonlocal saved
        if saved!=agent.update and agent.update>0:
            write_model(folder/'latest.pt',{**stamp,**agent.state()})
            saved=agent.update
    streak=0
    def validate():
        nonlocal top,streak
        save()
        torch.cuda.synchronize()
        policy=deepcopy(agent.actor).cpu().eval()
        torch.cuda.synchronize()
        report,_=evaluate(scene,policy,cfg,interrupt=stopping)
        report.update(update=agent.update,steps=agent.steps)
        if refine:
            extend(scene,policy,cfg,report,interrupt=stopping)
            streak=streak+1 if report['robust'] else 0
            if key in DESCENTS:print(key,'selection stability',report['stability'],flush=True)
            print(f"{key} extra {report['extra_successes']}/{report['extra_trials']}  streak={streak}",flush=True)
        log(folder,dict(event='validation',**report))
        print(f"{key} CPU {report['successes']}/{report['trials']}  "
              f"standard={report['episodes'][0]['outcome']}",flush=True)
        def rank(item):
            return item['selection_rank'] if refine else (item['passed'],item['rank'])
        if top is None or rank(report)>rank(top):
            write_model(best,{**stamp,'actor':policy.state_dict(),'report':report})
            top=report
            put(folder/'best.json',report)
        return streak>=2 if refine else report['passed']
    last_save=0
    started=last_check=time.monotonic()
    end=started+minutes*60
    finished=False
    steps_at_start=agent.steps
    stamp_time=started
    try:
        while not stopping() and time.monotonic()<end:
            metrics=agent.iteration()
            now=time.monotonic()
            if metrics['free_mib']<650:
                save()
                print('剩余显存过低，回退到较小的实测档位',flush=True)
                return 42
            if now-last_save>=cfg['checkpoint_every_seconds']:
                save()
                last_save=now
            if agent.update%10==0 or agent.update==1:
                metrics['sps']=int((agent.steps-steps_at_start)/max(.01,now-stamp_time))
                log(folder,dict(event='train',**metrics))
                print(time.strftime('%H:%M:%S'),key,metrics,flush=True)
                steps_at_start,stamp_time=agent.steps,now
            if not stopping() and now-last_check>=cfg['validate_every_seconds']:
                finished=validate()
                if finished:break
                last_check=time.monotonic()
                steps_at_start,stamp_time=agent.steps,last_check
        save()
        if stopping():raise InterruptedError
        if not finished:validate()
        finished=bool(top['passed'])
        if stopping():raise InterruptedError
        # The final set never selects a checkpoint or decides promotion.
        selected=load(best)
        policy=Actor(scene)
        policy.load_state_dict(selected['actor'])
        policy.eval()
        score,_=evaluate(scene,policy,cfg,heldout=True,interrupt=stopping)
        score.update(update=top['update'],steps=top['steps'])
        put(folder/'heldout.json',score)
        from .evaluate import rollout
        from .tracking import Tracking
        record,qpos,qvel=rollout(Tracking(scene,policy,'cpu'),0,0.,0.)
        temp=folder/'rollout.tmp.npz'
        np.savez(temp,qpos=qpos[::2],qvel=qvel[::2],fps=50,
                 time=np.arange(len(qpos))[::2]/100,ground=scene.ground,
                 task=key,update=top['update'],outcome=record['outcome'])
        os.replace(temp,folder/'rollout.npz')
        report=dict(**stamp,state='passed' if finished else 'budget_reached',
                    source=init,envs=n,steps=agent.steps,update=agent.update,
                    selected_update=top['update'],standard=record,
                    selection_successes=top['successes'],selection_count=top['trials'],
                    heldout_successes=score['successes'],heldout_count=score['trials'])
        if refine:
            if key in DESCENTS:
                stability=dict(before=stability_stats(get(original/'heldout.json')['episodes']),
                               after=stability_stats(score['episodes']))
                put(folder/'stability.json',stability)
                report['stability']=stability
                print(key,'heldout stability',stability,flush=True)
            report.update(extra_successes=top['extra_successes'],extra_count=top['extra_trials'],
                          improved_on_selection=top['selection_rank']>baseline['selection_rank'],
                          two_robust_checks=streak>=2,baseline_heldout=get(original/'summary.json')['heldout_successes'])
        put(folder/'summary.json',report)
        log(folder,dict(event='finished',**report))
        print(key,report['state'],'heldout',score['successes'],'/',score['trials'],flush=True)
        return 0
    except InterruptedError:
        save()
        put(folder/'summary.json',dict(**stamp,state='paused',steps=agent.steps))
        return 130


def entry():
    if os.environ.get('MOTION_LAB_EXPLICIT')!='run' or len(sys.argv)!=4:
        raise SystemExit("请使用工作区的 train.py run 手动启动")
    try:
        return begin(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
    except torch.cuda.OutOfMemoryError:
        print('CUDA 显存不足，将尝试已验证的较小并行数。',flush=True)
        return 42
    except RuntimeError as e:
        if 'unspecified launch failure' in str(e).lower() or getattr(e,'error_code',None)==719:
            import traceback
            traceback.print_exc()
            print('CUDA 719，保留上次安全断点，退出失效的 CUDA 上下文。',flush=True)
            return 43
        if 'out of memory' in str(e).lower():
            print(str(e),flush=True)
            return 42
        raise


if __name__=='__main__':
    sys.exit(entry())

