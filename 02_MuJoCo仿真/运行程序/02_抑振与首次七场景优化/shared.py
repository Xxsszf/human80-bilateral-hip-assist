"""Guarded multi-task policy, training-only imitation and paired multi-task PPO."""
from runtime import *
from release import BRAKE
from walk import cases,rawref,ref
import walk
from evaluation_fix import stable_measure,run_case
from stop_guard import CalibratedGuard,CALIBRATION
from followup_gate import prepare
measure=stable_measure
walk.measure=stable_measure
def install_calibrated_observer():
    global Guard
    Guard=CalibratedGuard
    for module in [stress,transitions,coast,refine,paired_precise]:
        module.Guard=Guard
POOL=ROOT/'joint'
POOL.mkdir(exist_ok=True)
def selected(key):
    followup=CALIBRATION.parent/'teachers.json'
    if followup.exists():
        record=get(followup).get(key)
        if record:return Path(record['path'])
    p=BATCH/key/'candidate.pt'
    return p if (p.parent/'finished.json').exists() else teacher(key)
@torch.no_grad()
def collect(key,g):
    e=build_env(key)
    ac=actor(selected(key));bank=[]
    rng=np.random.default_rng(3911+TASKS.index(key))
    noise=np.array([.002,.002,.02,.02,0.,0.,.12,.12,.12,.01,.01,.01])
    for j,c in enumerate(cases('train')):
        check(45)
        e.reset(c)
        hist=[];local=[];lag=[0,1,0,2][j%4]
        while True:
            value=e.measure()
            if lag:value+=rng.normal(size=12)*noise
            hist.append(value.astype('f'))
            x,gate=g.push(torch.from_numpy(hist[max(0,len(hist)-1-lag)][None]),torch.tensor([len(hist)==1]))
            z=ac(x)
            local.append((x,z.clamp(-2.4,2.4),gate))
            try:
                if e.step(target(z,gate)[0].numpy()):break
            except FloatingPointError as error:
                if str(error)!='physics':raise
                local.clear()
                log('DISTILL REJECT',key,c)
                break
        if local and e.result()['success']:bank.extend(local)
    if not bank:raise RuntimeError('No complete training episodes for '+key)
    return [torch.cat(t) for t in zip(*bank)]
def clone():
    torch.manual_seed(1791)
    g=Guard(1,'cpu')
    bank=[]
    for key in ORDER:
        batch=collect(key,g)
        log('DISTILL',key,len(batch[0]),float((batch[2]>.05).float().mean()))
        bank.append(batch)
    x,y,g=[torch.cat(b) for b in zip(*bank)]
    save_pt(POOL/'bank.pt',dict(x=x,y=y,g=g,tasks=ORDER))
    model=actor().train()
    opt=torch.optim.AdamW(model.parameters(),lr=.0008)
    for epoch in range(48):
        check(30)
        total=0.
        for ix in torch.randperm(len(x)).split(768):
            p=model(x[ix]+.006*torch.randn_like(x[ix]))
            diff=(p.tanh()-y[ix].tanh()).square()
            loss=(g[ix,None]*diff).mean()+.003*((1.-g[ix,None])*p.square()).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.7,error_if_nonfinite=True);opt.step()
            total+=len(ix)*float(loss.detach())
        if (epoch+1)%8==0:log('CLONE',epoch+1,total/len(x))
    record(POOL/'distilled.pt',model,'shared',48,0,'distilled')
def begin_paired_block(key,worlds,source):
    import gc
    default_init=refine.init
    try:
        for offset in (0,29,931,1901):
            refine.init=lambda seed:default_init(seed+offset)
            try:
                return begin(key,worlds,source)
            except RuntimeError as error:
                if not str(error).startswith('baseline mismatch '):raise
                log('JOINT PAIR RETRY',key,worlds,offset,str(error))
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        refine.init=default_init
    raise RuntimeError(f'baseline preflight failed all seeds for {key} at {worlds} worlds')
def block(key,n,source,dest,updates):
    agent,e,diff=begin_paired_block(key,n,source)
    agent.noise=.092
    d=torch.load(POOL/'bank.pt',weights_only=True,map_location='cpu')
    x,y,g=[d[k].cuda() for k in ('x','y','g')]
    start=time.time()
    for i in range(1,updates+1):
        check(100)
        agent.opt.param_groups[0]['lr']=min(4.e-5,agent.opt.param_groups[0]['lr'])
        stats=agent.step()
        # Rehearsal retains other motions while updating on the live task.
        for _ in range(3):
            ix=torch.randint(len(g),(768,),device='cuda')
            loss=((agent.actor(x[ix]).tanh()-y[ix].tanh()).square()*g[ix,None]).mean()
            agent.opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(agent.actor.parameters(),.15,error_if_nonfinite=True);agent.opt.step()
        if i==1 or i%8==0 or i==updates:
            f,temp,u=health()
            rate=int(agent.total/(time.time()-start))
            log('SHARED',key,i,agent.total,rate,temp)
            record(POOL/'intermediate.pt',agent.actor,'shared',i,agent.total,key)
            put(POOL/'progress.json',dict(key=key,step=i,updates=updates,worlds=n,fps=rate,temperature=temp,source=source.name,destination=dest.name))
    record(dest,agent.actor,'shared',updates,agent.total,key)
def pack(path,dest,name):
    bundle=dict(actor=actor(path).state_dict(),version=500,
        recognition=torch.load(sensor_path(500),map_location='cpu',weights_only=True),
        motion_gate=torch.load(GATE,map_location='cpu',weights_only=True),
        release_gate=torch.load(BRAKE,map_location='cpu',weights_only=True),
        motion_labels=MODES,training_tasks=ORDER,source=name,observer=('stop_guard.CalibratedGuard' if Guard is CalibratedGuard else 'release.FastGuard'),
        calibrated_config=get(CALIBRATION)['config'] if Guard is CalibratedGuard else None,
        control_hz=50,outputs=['hip_flexion_r','hip_flexion_l'],requires_guards=True,sim_only=True,deployable=False)
    save_pt(dest,bundle)
    chk=torch.load(dest,map_location='cpu',weights_only=True)
    assert all(torch.equal(chk['actor'][k],v) for k,v in bundle['actor'].items())
def known_uphill(model,observer,destination):
    p=CALIBRATION.parent/'uphill_before.json'
    if not p.exists():return []
    env=build_env('uphill')
    rows=[run_case(env,row['case'],observer,model,row['zero']) for row in get(p)['cases']
        if row['assisted'].get('outcome')=='numerical_instability']
    put(destination/'uphill_regression.json',rows)
    return rows
def aggregate_validation(results):
    rows=[r for pair in results.values() for r in pair.values()]
    valid=[r for r in rows if r['mean_effort_change_pct'] is not None]
    completed=sum(r['both_complete'] for r in valid)
    gain=-sum(r['mean_effort_change_pct']*r['both_complete'] for r in valid)/max(1,completed)
    return sum(r['gait_ok'] for r in rows),gain
def score_shared(name,path,g,prior_gait,prior_gain):
    from hashlib import sha256
    folder='ranking/'+name
    digest=sha256()
    for f in [path,GATE,BRAKE,Path(__file__),ROOT/'evaluation_fix.py',ROOT/'stop_guard.py',ROOT/'stress.py',
            ROOT/'transitions.py',ROOT/'coast.py',CALIBRATION,ROOT/'followup/uphill_before.json']:
        if f.exists():digest.update(f.read_bytes())
    digest.update(repr((prior_gait,prior_gain,Guard.__name__)).encode())
    signature=digest.hexdigest()
    destination=ROOT/folder/'scores.json'
    if destination.exists():
        before=get(destination)
        if before.get('signature')==signature:
            log('SCORE CACHED',name,before['rank'])
            return before
    m=actor(path)
    s=regression(m,folder,seed=671,n=36)
    activity=transitions.active_motion(m,folder)
    jitter=float(np.mean([r['now']['energy_above_6hz_fraction'] if r['now'] else 1. for r in activity]))
    scores={}
    for k in ORDER:
        scores[k]=validation_both(build_env(k),m,g,ROOT/folder/k)
    rows=[r for pair in scores.values() for r in pair.values()]
    instability=sum(r.get('numerical_instability',0) for r in rows)
    known=known_uphill(m,g,ROOT/folder)
    known_failures=sum(not (r['paired'] and r['paired']['tracking_ok']) for r in known)
    focus=sum(min(d['clean']['gait_ok'],d['delay']['gait_ok']) for k,d in scores.items() if k in ('uphill','rough_terrain'))
    gait,gain=aggregate_validation(scores)
    both_improved=gait>prior_gait and gain>prior_gain
    active=sum(a['active'] for a in rows)
    ok=[r['gait_ok'] for r in rows]
    total=sum(ok);improved=sum(r['improved'] for r in rows)
    stable=(s['settled']==42 and s['passive']==s['n'] and s['switch']==21 and s['coast']==21)
    # Rank safety and paired gait preservation before efficiency. No test-set selection.
    rank=[int(stable),s['settled'],s['passive'],s['coast']+s['switch'],-known_failures,-instability,sum(r['success'] for r in activity),
        int(active>=.9*sum(r['zero_success'] for r in rows)),int(both_improved),focus,
        sum(int(a['std_success']) for a in rows),min(ok),total,round(gain+.04*improved-20.*jitter,5)]
    log('SCORE',name,rank)
    metric_info=dict(name=name,source=str(path),rank=rank,stable=stable,stability=s,validation=scores,
        mean_reduction_pct=gain,high_frequency_share=jitter,gait=total,improved=improved,
        prior_gait=prior_gait,prior_mean_reduction_pct=prior_gain,both_improved_on_validation=both_improved,
        simulation_only=True,deployable=False)
    metric_info['signature']=signature
    put(destination,metric_info)
    return metric_info
def select(options):
    best=None;g=Guard(1,'cpu')
    # Compare with the previous model only on the established validation starts.
    from hashlib import sha256
    sources={k: teacher(k) if k=='rough_terrain' else PREV for k in ORDER}
    baseline_path=ROOT/'ranking/prior_validation'/'ready.json'
    saved=get(baseline_path) if baseline_path.exists() else None
    expected={k:sha256(p.read_bytes()).hexdigest() for k,p in sources.items()}
    if saved and saved['sha256']==expected and set(saved['results'])==set(ORDER):
        old=saved['results']
    else:
        old={}
        g_old=OldInput(1,'cpu',500)
        for k in ORDER:
            old[k]=validation_both(build_env(k),actor(sources[k]),g_old,ROOT/'ranking/prior_validation'/k)
    prior_gait,prior_gain=aggregate_validation(old)
    put(ROOT/'ranking/prior_validation'/'aggregate.json',dict(gait=prior_gait,mean_reduction_pct=prior_gain))
    options=list(options)
    base_count=len(options)
    best_source=None
    for index,(name,path) in enumerate(options):
        check(200)
        if not path.exists():continue
        metric_info=score_shared(name,path,g,prior_gait,prior_gain)
        rank=metric_info['rank']
        if best is None or rank>best:
            best=rank
            best_source=path
            pack(path,POOL/'candidate.pt',name)
            put(POOL/'selection.json',metric_info)
        if index==base_count-1 and best is not None and not best[0] and END-time.time()>2600:
            for coefficient in (.87,.73,.55):
                conservative=actor(best_source)
                with torch.no_grad():
                    conservative.net[-1].weight.mul_(coefficient)
                    conservative.net[-1].bias.mul_(coefficient)
                tag=f'joint_conservative_{coefficient:.2f}'
                out=POOL/(tag+'.pt')
                record(out,conservative,'shared',0,0,'conservative output scale')
                options.append((tag,out))
    if best is None:raise RuntimeError('No shared candidate')
def final_task(key):
    check(110)
    m=actor(POOL/'candidate.pt')
    g=Guard(1,'cpu')
    full('final',key,m,g,True)
    e=build_env(key)
    prior=actor(teacher(key) if key=='rough_terrain' else PREV)
    before=measure(e,prior,OldInput(1,'cpu',500),'fresh')
    dest=ROOT/'final'/key
    put(dest/'fresh_prior.json',before)
    put(dest/'completed.json',dict(key=key,model=get(POOL/'selection.json')['name']))
def final():
    check(200)
    m=actor(POOL/'candidate.pt')
    s=regression(m,'final',seed=927101,n=80)
    transitions.active_motion(m,'final')
    known_uphill(m,Guard(1,'cpu'),ROOT/'final')
    model=get(POOL/'selection.json')['name']
    pending=[key for key in ORDER if not (ROOT/'final'/key/'completed.json').exists() or
        get(ROOT/'final'/key/'completed.json')['model']!=model]
    workers={}
    attempts={key:0 for key in pending}
    failures=[]
    try:
        while pending or workers:
            check(125)
            free=psutil.virtual_memory().available//1048576
            while pending and len(workers)<3 and (free>3100 if workers else free>1600):
                key=pending.pop(0)
                cmd=[sys.executable,'-B','-u','-X','utf8',str(Path(__file__).resolve()),'final-task',key]
                workers[key]=subprocess.Popen(cmd,cwd=ROOT)
                attempts[key]+=1
                free-=1350
                log('FINAL CPU',key,attempts[key])
            for key,p in workers.copy().items():
                code=p.poll()
                if code is None:continue
                del workers[key]
                if code and attempts[key]<2:pending.append(key)
                elif code:failures.append(key)
            time.sleep(2)
    finally:
        for p in workers.values():
            if p.poll() is None:p.wait(timeout=50)
    if failures:raise RuntimeError('final workers failed twice: '+', '.join(failures))
    put(ROOT/'final'/'completed.json',dict(result='complete',stability=s,simulation_only=True,deployable=False))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='clone':
        prepare(check)
        install_calibrated_observer()
        clone()
    elif mode=='block':
        install_calibrated_observer()
        with exclusive():block(sys.argv[2],int(sys.argv[3]),POOL/sys.argv[4],POOL/sys.argv[5],int(sys.argv[6]))
    elif mode=='select':
        if CALIBRATION.exists():install_calibrated_observer()
        select([('old_with_guard',PREV)]+[(s,POOL/(s+'.pt')) for s in sys.argv[2:]])
    elif mode=='final':
        if CALIBRATION.exists():install_calibrated_observer()
        final()
    elif mode=='final-task':
        if CALIBRATION.exists():install_calibrated_observer()
        final_task(sys.argv[2])
    elif mode=='snapshot':pack(PREV,ROOT/'guarded_baseline.pt','old_with_guard')
    else:raise ValueError(mode)
