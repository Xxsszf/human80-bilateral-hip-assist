"""Simulation only. Preserve original diagnostic gates. Never promote any candidate."""
from context_hip import *
from history_torque_ppo import (TRAIN_PHASES,VAL_PHASES,TEST_PHASES,HistoryPolicy,Walking,HistoryEnvironment,Passive,
    random_spec,quiet_inputs,evaluate,quiet_rehearsal_update,optimize,save)
import hashlib
BASE=RUN/'flat_ppo'
BASE.mkdir(exist_ok=True)
def rank(v):
    s=v['summary']
    return [int(v['quiet']['pass_all']),v['regression_stress']['pass_count'],s['completed'],s['gait_pass'],
            int(v['decision']['eligible_simulation_candidate']),s['timing_pass'],-s['activation_change_pct'], -s['timing_score']]
def init(scale,seed):
    torch.manual_seed(seed)
    p=HistoryPolicy()
    ck=torch.load(SOURCE,map_location='cpu',weights_only=True)
    p.load_state_dict(ck['model_state_dict'])
    with torch.no_grad():
        p.actor[-1].weight.mul_(scale);p.actor[-1].bias.mul_(scale)
        p.log_std.fill_(np.log(.025))
        for layer in p.critic:
            if hasattr(layer,'reset_parameters'):layer.reset_parameters()
    ao=torch.optim.Adam(list(p.actor.parameters())+[p.log_std],lr=4e-5)
    co=torch.optim.Adam(p.critic.parameters(),lr=8e-4)
    return p,ao,co

@torch.no_grad()
def sample(policy,walk,passive,rng,phase):
    bank=[];wr=[];pr=[];fail=0
    for task,length in [(0,600),(1,200),(1,200)]:
        env=passive if task else walk
        obs=env.reset(random_spec(rng),4.) if task else env.reset(float(phase))
        for i in range(length):
            if i%100==0:check(1)
            label=np.zeros(2,np.float32) if task else env.command_label().copy()
            act,z,lp,value=policy.act_task(torch.from_numpy(obs[None]),task)
            nxt,r,done,info=env.step(act[0].numpy())
            if not task:
                fail+=int(info['terminated'])
                b=env.baselines[env.phase]
                end=len(env.trace)
                cur=np.asarray(env.trace[-2:])
                ref=b['trace'][end-len(cur):end]
                # Credit reductions in muscle load only at comparable speed.
                gain=(ref[:,9]-cur[:,9]).mean()/max(b['summary']['activation_sq'],1e-6)
                slower=max(0.,(ref[:,12]-cur[:,12]).mean())/max(b['summary']['mean_speed_m_s'],.1)
                r+=float(3.*np.clip(gain-slower,-1,1))
                wr.append(r)
            else:pr.append(r)
            nv=0. if done else float(policy.value(torch.from_numpy(nxt[None]),task))
            bank.append((obs.copy(),z[0].numpy().copy(),lp.item(),float(r),value.item(),nv,done,task,label))
            obs=nxt
            if done and i+1<length:
                if task:raise ValueError('passive time')
                obs=env.reset(float(rng.choice(TRAIN_PHASES)))
    passive.base.cache.clear()
    return bank,dict(walk_reward=float(np.mean(wr)),passive_reward=float(np.mean(pr)),early_failures=fail)

def main():
    check(60)
    env=HistoryEnvironment(Walking(12.))
    assert env.va.tolist()==[6,20] and env.env.model.nu==80
    pas=HistoryEnvironment(Passive(),passive=True)
    put(BASE/'setup.json',dict(task='flat and passive',hz=50,history_ms=400,outputs=['hip_flexion_r','hip_flexion_l'],
        train=TRAIN_PHASES,val=VAL_PHASES,report_only=TEST_PHASES,hardware=False,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        ranking='quiet,passive,completed,gait,original gates,timing,lower activation,lower timing error',
        reward='original walking terms plus paired muscle effort with speed penalty; original passive and quiet losses',
        warning='Simulation research only. Original eligibility checks retained. No firmware or hardware.'))
    for phase in TRAIN_PHASES+VAL_PHASES:
        check(45);b=env.baseline(float(phase));log('verified zero',phase,b['completed'])
    quiet_bank=quiet_inputs(773)
    # Budget several independent runs; all four held-out phases stay out of selection.
    runs=[(810,.12,256),(811,.30,256),(812,.05,256),(813,1.0,128)]
    winner=None
    for seed,scale,steps in runs:
        check(100)
        out=BASE/f'seed{seed}';out.mkdir(exist_ok=True)
        policy,ao,co=init(scale,seed)
        rng=np.random.default_rng(seed)
        best=None
        contract=dict(seed=seed,initial_output_layer_scale=scale,input_size=147,physics_hz=1000,simulation_only=True,deployable=False)
        def checkpoint(name,it):
            tmp=out/(name+'.tmp')
            save(tmp,policy,ao,co,it,contract,rng)
            tmp.replace(out/(name+'.pt'))
        order=[]
        for it in range(steps+1):
            check(75)
            if it:
                if not order:order=list(rng.permutation(TRAIN_PHASES))
                bank,stats=sample(policy,env,pas,rng,order.pop())
                stats.update(optimize(policy,ao,co,bank,4,rng))
                quiet_rehearsal_update(policy,ao,quiet_bank,rng)
                if not all(torch.isfinite(p).all() for p in policy.parameters()):raise FloatingPointError()
                with (out/'training.jsonl').open('a') as f:f.write(json.dumps(dict(iteration=it,**stats),allow_nan=False)+'\n')
                if it==1 or it%5==0 or it==steps:
                    checkpoint('latest',it);log('PPO',seed,it,'KL',round(stats['approx_kl'],5))
            if it%32==0 or it==steps:
                result=evaluate(env,policy,VAL_PHASES)
                put(out/f'val_{it:04}.json',result)
                score=rank(result)
                log('VALIDATION',seed,it,score)
                if best is None or score>best:
                    checkpoint('selected',it);best=score
                if winner is None or score>winner['rank']:
                    winner=dict(seed=seed,iteration=it,rank=score,deployable=False)
                    checkpoint('candidate',it)
                    put(BASE/'candidate.json',winner)
    if winner:
        d=BASE/('seed'+str(winner['seed']))
        policy.load_state_dict(torch.load(d/'candidate.pt',map_location='cpu',weights_only=True)['model_state_dict'])
        policy.eval()
        final=evaluate(env,policy,TEST_PHASES,d,'final',heldout=True)
        put(BASE/'test.json',final)
        log('FLAT FINISHED',winner,final['summary'],final['decision'])
    env.env.close()
if __name__=='__main__':
    try:main()
    except InterruptedError as e:log('stopped',e)
