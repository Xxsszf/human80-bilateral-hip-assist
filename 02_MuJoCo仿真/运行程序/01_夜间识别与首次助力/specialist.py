from paired_gpu import *
from mixed_stability_ppo import Passive
from history_torque_ppo import REGRESSION_SPECS,NEW_SPECS
from pathlib import Path
import time,sys
def save(path,actor,key,version,step,source,tag,stats):
    save_pt(path,dict(actor={k:t.detach().cpu() for k,t in actor.state_dict().items()},
        task=key,version=version,iteration=step,init=str(source or 'zero_output'),
        kind=tag,stats=stats,sim_only=True,deployable=False,control_hz=50,only='hip_flexion_r,hip_flexion_l'))

@torch.no_grad()
def disturbances(actor,sensor,final=False):
    # Synthetic missing-IMU passive probes: never a hardware validation.
    env=Passive()
    trials=[]
    for spec in (REGRESSION_SPECS+NEW_SPECS if final else REGRESSION_SPECS):
        check(15)
        traces=[]
        for active in (False,True):
            _=env.reset(spec,8.)
            history=[]
            for i in range(400):
                now=np.r_[env.data.qpos,env.data.qvel,env.applied,0.,0.,9.81,0.,0.,0.].astype('f')
                history.append(now)
                if active:
                    index=i-round(spec['delay']/.02)
                    if index>=0:
                        x,g=sensor.push(torch.from_numpy(history[index][None]),torch.tensor([index==0]))
                        cmd=target(actor(x),g).numpy()[0]
                    else:cmd=np.zeros(2)
                else:cmd=np.zeros(2)
                env.step(cmd)
            traces.append(np.asarray(env.trace))
        a,b=traces
        excursion=float(abs(b[:,1:3]).max()-abs(a[:,1:3]).max())
        drift=float(np.sqrt(np.mean(b[-100:,3:5]**2))-np.sqrt(np.mean(a[-100:,3:5]**2)))
        torque=float(np.sqrt(np.mean(b[-100:,7:9]**2)))
        trials.append(dict(extra_peak_rad=excursion,extra_speed_rms=drift,torque_rms=torque,
                           passed=excursion<=.1 and drift<=.05 and torque<=.1))
    return dict(cases=trials,passed=sum(int(x['passed']) for x in trials),total=len(trials),
                all_pass=all(x['passed'] for x in trials),limitation='passive legs and ideal stationary IMU; simulation only')

def validation(e,base,sensor,actor):
    rows=[]
    for case,b in zip(cases('val'),base):
        check(20)
        rows.append(assess_pair(e,case,sensor,actor,b))
    s=summary(rows)
    return dict(results=s,rows=rows,rank=validation_rank(rows))

def bench_legs(key,version):
    e=build_env(key)
    sets={}
    for split in ['val','train']:
        rows=[]
        for c in cases(split):
            check(35)
            rows.append(simulate(e,c,None,None)[0])
        sets[split]=rows
    return e,sets
def train(key,version,n,seconds,tag,source=None,smoke=False):
    init(8912+TASKS.index(key)+sum(map(ord,tag)))
    out=OUT/tag/key
    out.mkdir(parents=True,exist_ok=True)
    if not smoke:
        e,base=bench_legs(key,version)
        put(out/'baseline.json',base)
        passes={k:sum(int(r['success']) for r in rows) for k,rows in base.items()}
        log('paired baseline',key,passes)
        if not base['val'][0]['success'] or passes['val']<6 or passes['train']<11:
            put(out/'result.json',dict(status='zero_baseline_unstable',passes=passes,deployable=False))
            return
    else:
        e=build_env(key)
        base={'val':[simulate(e,(0,0.,0.),None,None)[0]]}
    sensor=Input(1,'cpu',version)
    agent=Learner(e,n//2,version,source)
    start=time.time()
    limit=min(start+seconds,END-100)
    put(out/'settings.json',dict(task=key,tag=tag,worlds=n,pairs=n//2,version=version,muscles=str(e.path),
        start=time.strftime('%Y-%m-%d %H:%M:%S'),seconds=seconds,source=str(source),hardware=False))
    best=None;plateau=0;elapsed=start;best_it=0
    prev_steps=0;clock=time.time();j=0
    while True:
        check(70)
        j+=1
        m=agent.step()
        if j==1 or j%10==0 or smoke:
            now=time.time()
            f,temp,u=gpu()
            m.update(it=j,wall_s=round(now-start,2),pair_steps_sec=int((agent.total-prev_steps)/max(.001,now-clock)),
                     gpu_free_mib=f,temp_c=temp,gpu_pct=u,at=time.strftime('%Y-%m-%d %H:%M:%S'))
            prev_steps=agent.total;clock=time.time()
            log(tag,key,m)
            with (out/'progress.jsonl').open('a') as fp:fp.write(json.dumps(m,allow_nan=False)+'\n')
            if f<850 or temp>=83:raise RuntimeError('GPU headroom')
            save_pt(out/'latest.pt',dict(sim_only=True,actor=agent.actor.state_dict(),critic=agent.v.state_dict(),
                optimizer=agent.opt.state_dict(),value_optimizer=agent.cv.state_dict(),version=version,task=key,iteration=j,paired_steps=agent.total))
        if smoke and j<3:continue
        if smoke or time.time()>=limit or time.time()-elapsed>=min(200.,seconds*.27) or j==30:
            ac=deepcopy(agent.actor).cpu().eval()
            v=validation(e,base['val'],sensor,ac)
            safety=disturbances(ac,sensor)
            ranking=[int(safety['all_pass']),*v['rank']]
            v.update(passive=safety,iteration=j,selection=ranking)
            log(tag,key,'validation',ranking,v['results'])
            put(out/f'validation_{j}.json',v)
            if best is None or ranking>best:
                best=ranking;best_it=j;plateau=0
                save(out/'candidate.pt',ac,key,version,j,source,tag,v['results'])
                put(out/'candidate.json',v)
            else:plateau+=1
            elapsed=time.time();clock=elapsed;prev_steps=agent.total
            if smoke or time.time()>=limit or plateau>=4:break
    put(out/'result.json',dict(status='finished',selection=best,iteration=best_it,updates=j,version=version,
        pairs=agent.total,seconds=round(time.time()-start),deployable=False))
    log('TRAIN END',tag,key,best)
def test(key,version,path,name):
    e=build_env(key);sensor=Input(1,'cpu',version);a=Hip()
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['version']==version
    a.load_state_dict(state['actor']);a.eval()
    out=OUT/'test'/name/key;out.mkdir(exist_ok=True,parents=True)
    stress=disturbances(a,sensor,True)
    put(out/'passive.json',stress)
    results=[]
    for i,c in enumerate([(0,0.,0.)]+cases('test')):
        check(15)
        zero,z,q0=simulate(e,c,None,None)
        result,x,q=simulate(e,c,sensor,a)
        item=dict(case=c,zero=zero,assisted=result,paired=compare(zero,result) if zero['success'] else None)
        if i==0:
            put(out/'standard.json',item)
            np.savez_compressed(out/'standard.npz',zero=z,assisted=x,qpos_zero=q0,qpos_assist=q,hz=50,pose_hz=100)
        else:results.append(item)
    put(out/'test.json',dict(path=str(path),results=summary(results),cases=results,deployable=False))
    log('TEST',name,key,summary(results),'passive',stress['passed'],stress['total'])
    noisy=[]
    for c in cases('val'):
        check(8)
        noisy.append(assess_pair(e,c,sensor,a,noisy=True))
    put(out/'delay_noise.json',dict(lag_ms=20,results=summary(noisy),cases=noisy))
if __name__=='__main__':
    op,key,v=sys.argv[1:4]
    with exclusive():
        if op=='test':test(key,int(v),Path(sys.argv[4]),sys.argv[5])
        else:train(key,int(v),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6],
              Path(sys.argv[7]) if len(sys.argv)>7 else None,op=='smoke')
