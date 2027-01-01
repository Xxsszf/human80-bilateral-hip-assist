"""Flat gait diagnostic. Closed-loop cross-entropy search, frozen history encoder. Simulation only."""
from context_hip import *
from history_torque_ppo import (HistoryEnvironment,Walking,Passive,HistoryPolicy,quiet_inputs,
    TRAIN_PHASES,VAL_PHASES,TEST_PHASES,evaluate,metrics,mean_action,random_spec)
OUT=RUN/'flat_timing'
OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(3179)
def budget():
    check(100)
    while psutil.virtual_memory().available<1150*1048576:
        check(120)
        time.sleep(12)
@torch.no_grad()
def design(p,env):
    # Learn a low-dimensional basis of output weights using only training histories.
    # At inference there is no clock, ground truth, or feedback from the reference.
    gait=[];labels=[]
    for k,phase in enumerate(TRAIN_PHASES):
        budget()
        env.baseline(phase)
        x=env.reset(phase);ys=[]
        while True:
            ys.append(env.command_label())
            u=[0.,.15,.35,.70][k%4]*mean_action(p,x)
            x,_,done,info=env.step(u)
            if done:break
        if info['terminated']:continue
        y=np.asarray(ys)
        early=np.vstack([y[2:],y[-2:]])
        late=np.vstack([y[:2],y[:-2]])
        cols=[(y>0)*y,(y<0)*y,(early-late)*.5,np.tanh(y*1.5),
              np.sign(y)*(np.abs(y)>5.5),np.where(y>6.,y-6.,0.),np.where(y<-6.,y+6.,0.),
              np.sign(y)*(np.abs(y)>2.5)]
        labels.append(np.stack(cols,-1)/10.)
        gait.append(np.array(env.actor_observations))
    if len(labels)<4:raise RuntimeError('unstable teachers')
    cold=quiet_inputs(8662,2400)
    passive=HistoryEnvironment(Passive(),passive=True)
    tails=[]
    for i in range(22):
        x=passive.reset(random_spec(rng),4.)
        for j in range(200):
            x,_,_,_=passive.step((.22 if i%2 else 0.)*mean_action(p,x))
        tails.append(np.array(passive.actor_observations))
    def embed(a):
        h=p.actor[:-1](torch.as_tensor(a,dtype=torch.float32)).numpy().astype('d')
        return np.c_[h,np.ones(len(h))]
    walk=embed(np.concatenate(gait));idle=embed(cold);pas=embed(np.concatenate(tails))
    cov=walk.T@walk+45.*idle.T@idle+25.*pas.T@pas+.01*np.eye(65)
    basis=np.linalg.solve(cov,walk.T@np.concatenate(labels).reshape(len(walk),-1)).reshape(65,2,8)
    old=np.vstack([p.actor[-1].weight.numpy().T,p.actor[-1].bias.numpy()[None]])
    basis=np.concatenate([basis,old[:,:,None]],axis=2)
    return basis,idle,pas
@torch.no_grad()
def assign(p,basis,a):
    w=np.einsum('nik,ik->ni',basis,a.reshape(2,-1))
    p.actor[-1].weight.copy_(torch.from_numpy(w[:-1].T))
    p.actor[-1].bias.copy_(torch.from_numpy(w[-1]))
    return w
def cost(row,amp):
    b=row['baseline'];s=row['policy']
    v=max(0.,(s['pelvis_rmse_m']-b['pelvis_rmse_m'])/.01-.80)
    energy=np.clip(row['activation_change_pct'],-4.,8.)
    c=8*min(v,10.)+4*sum(not t for t in row['gates'].values())+.8*energy
    for side in row['timing'].values():
        for direction in ['flexion','extension']:
            c+=11.*max(0.,.86-side[direction+'_coverage'])
        c+=10.*max(0.,.93-side['positive_work_fraction'])+max(0.,side['target_rmse_nm']-4.8)
        c+=.11*side['target_rmse_nm']
        c+=amp*(max(0.,8.02-side['positive_peak_nm'])+max(0.,8.02-side['negative_peak_nm']))
    return float(c)
@torch.no_grad()
def trial(env,p,basis,idle,pas,a,phases,amp):
    budget()
    w=assign(p,basis,a)
    q=10*np.tanh(idle@w)
    pressure=max(0.,np.abs(q).max()-.23)*14+max(0.,np.sqrt(np.mean(q*q,0)).max()-.065)*60
    pressure+=8.*np.sqrt(np.mean((10*np.tanh(pas@w))**2))
    scores=[]
    for phase in phases:
        x=env.reset(float(phase))
        while True:
            x,_,done,i=env.step(mean_action(p,x))
            if done:break
        if i['terminated'] or len(env.trace)!=1200:return 200.+pressure
        row=metrics(env.baselines[float(phase)],np.asarray(env.trace),True)
        scores.append(cost(row,amp))
    return float(np.mean(scores)+.35*np.max(scores)+pressure)
def rank(v):
    s=v['summary']
    return [int(v['quiet']['pass_all']),v['regression_stress']['pass_count'],s['completed'],s['gait_pass'],
      s['all_pass'],int(v['decision']['eligible_simulation_candidate']),s['timing_pass'],
      -s['activation_change_pct'],-s['timing_score']]

def report_timing():
    text=['# 平地双髋助力时机补充试验','',f"更新于 {time.strftime('%Y-%m-%d %H:%M:%S')}。仅限仿真，所有模型均不可直接上机。",'',
          '固定历史传感器编码层，使用交叉熵方法调整最后一层权重。按训练相位搜索，验证集选模，结束后用留出相位复测一次。沿用原有行走、助力方向与时机、峰值、静止及被动扰动条件。','',
          '| 工况 | 步态保持 | 时机 | 两项同时通过 | 激活变化 | 静止 | 被动扰动 | 新扰动 | 四方向峰值 | 全部仿真条件 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    mark=lambda ok:'通过' if ok else '未过'
    path=OUT/'candidate.json'
    entries=[('第五轮留出测试',RUN/'original_eval/results.json'),('本轮 PPO 留出测试',RUN/'flat_ppo/test.json')]
    if path.exists():
        step=get(path)['step']
        entries.append(('补充试验验证 '+step,OUT/(step+'.json')))
    entries.append(('补充试验留出测试',OUT/'test.json'))
    for name,f in entries:
        if not f.exists():continue
        v=get(f);s=v['summary'];d=v['decision'];n=s['cases']
        new=str(v['new_stress']['pass_count'])+'/4' if v.get('new_stress') else '留出'
        text.append(f"| {name} | {s['gait_pass']}/{n} | {s['timing_pass']}/{n} | {s['all_pass']}/{n} | {s['activation_change_pct']:+.3f}% | {mark(v['quiet']['pass_all'])} | {v['regression_stress']['pass_count']}/8 | {new} | {mark(d['amplitude_8nm_all_directions'])} | {mark(d['eligible_simulation_candidate'])} |")
    text+=['','激活变化为相对零助力的肌肉激活平方均值变化，负值表示下降。验证结果仅用于选模。未达标的候选保留用于诊断。','',
           '本表对应独立平地实验。多场景助力结果见[训练进度与结果](训练进度与结果.md)。']
    (RUN/'平地助力时机复测.md').write_text('\n'.join(text)+'\n',encoding='utf-8-sig')
def update_timing():
    try:report_timing()
    except Exception as ex:log('timing report retry later',ex)

def main():
    update_timing()
    budget()
    torch.manual_seed(3179)
    policy=HistoryPolicy()
    policy.load_state_dict(torch.load(SOURCE,weights_only=True,map_location='cpu')['model_state_dict'])
    policy.eval()
    env=HistoryEnvironment(Walking(12.))
    assert env.va.tolist()==[6,20]
    put(OUT/'setup.json',dict(sim_only=True,deployable=False,method='cross entropy over history-policy output weights',
        train=TRAIN_PHASES,validation=VAL_PHASES,heldout=TEST_PHASES,hardware=False))
    basis,idle,pas=design(policy,env)
    log('training basis',basis.shape)
    best=None
    def validate(name,x):
        nonlocal best
        budget()
        assign(policy,basis,x)
        report=evaluate(env,policy,VAL_PHASES)
        rank_v=rank(report)
        put(OUT/(name+'.json'),report)
        log('validation',name,rank_v)
        if best is None or rank_v>best:
            best=rank_v
            save_pt(OUT/'candidate.pt',dict(model_state_dict=policy.state_dict(),step=name,
                 simulation_only=True,deployable=False,rank=rank_v))
            put(OUT/'candidate.json',dict(step=name,rank=best,simulation_only=True,deployable=False))
            update_timing()
    end=min(END-600,time.time()+16600)
    for run in range(3):
        if time.time()+240>end:break
        mu=np.tile([[.15,.15,0.,.54,0.,0.,0.,.23,0.],
            [.22,.22,.12,.45,.20,.06,.06,.35,0.],
            [.18,.18,0.,.40,.25,.5,.5,.15,.06]][run],2)
        scale=np.tile([.085,.085,.12,.22,.26,.28,.28,.18,.05],2)
        sd=scale.copy()
        validate(f'r{run}_start',mu)
        amp=[.0,.05,.24][run]
        for gen in range(68):
            if time.time()+160>end:break
            phases=rng.choice(TRAIN_PHASES,2,replace=False)
            noise=rng.normal(size=(10,len(mu)))
            noise[:5,9:]=noise[:5,:9]
            pool=np.vstack([mu,mu+noise*sd,mu-noise*sd])
            pool=np.clip(pool,-1.7,1.7)
            scores=np.array([trial(env,policy,basis,idle,pas,x,phases,amp) for x in pool])
            assert np.isfinite(scores).all()
            order=scores.argsort()
            top=pool[order[:6]]
            mu=.32*mu+.68*top.mean(0)
            sd=np.clip(.65*sd+.35*top.std(0),.08*scale,1.3*scale)
            log('search',run,gen,round(scores.min(),4),round(scores.mean(),4),psutil.virtual_memory().available//1048576)
            put(OUT/'progress.json',dict(run=run,generation=gen,mean=mu.tolist(),sd=sd.tolist(),loss=float(scores.min())))
            if gen%4==3 or gen==0:
                validate(f'r{run}_g{gen}',mu)
                if gen%12==11:validate(f'r{run}_g{gen}_elite',top[0])
    if best:
        budget()
        policy.load_state_dict(torch.load(OUT/'candidate.pt',weights_only=True,map_location='cpu')['model_state_dict'])
        result=evaluate(env,policy,TEST_PHASES,OUT,'final',heldout=True)
        put(OUT/'test.json',result)
        update_timing()
        log('TIMING FINISHED',result['summary'],result['decision'])
    env.env.close()
if __name__=='__main__':
    try:main()
    except InterruptedError as ex:log('stopped',ex)
