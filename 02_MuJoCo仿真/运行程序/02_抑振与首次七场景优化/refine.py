from walk import validation_both,metric
from paired_precise import *
def teacher(key):
    return PRIOR/'assist'/get(PRIOR/'assist/sources.json')[key]/key/'candidate.pt'
def plan(key):
    return PREV if key in ['uphill','backward','variable_speed'] else teacher(key)
def record(path,policy,key,it,steps,role):
    save_pt(path,dict(actor={k:t.detach().cpu() for k,t in policy.state_dict().items()},version=500,
        task=key,step=it,paired_steps=steps,role=role,guard_required=True,simulation_only=True,deployable=False))
def health():
    check(120)
    f,temp,u=gpu()
    if f<850 or temp>=83 or psutil.virtual_memory().available//1048576<700:raise RuntimeError('headroom')
    return f,temp,u
def begin(key,n,source):
    init(7103+TASKS.index(key))
    e=build_env(key)
    l=Learner(e,n//2,500,source)
    env=l.env
    with torch.no_grad():
        env.step(torch.zeros_like(env.tau))
        diff=float(env.raw_diff.max())
        log('PRECHECK',n,diff,int((env.raw_diff>1e-4).sum()))
        if not np.isfinite(diff) or diff>1e-4:raise RuntimeError('baseline mismatch '+str(diff))
    log('READY',key,n,source.name,'zero mismatch',diff)
    return l,e,diff
def train(key,n,limit):
    check(240)
    dest=BATCH/key
    dest.mkdir(exist_ok=True)
    src=plan(key)
    l,e,diff=begin(key,n,src)
    guard=Guard(1,'cpu')
    best=None;stale=0;clock=time.time();before=0
    put(dest/'settings.json',dict(start=time.strftime('%Y-%m-%d %H:%M:%S'),initial=str(src),worlds=n,
        max_steps=limit,zero_diff=diff,sim_only=True,lag_ms=[0,20,40,60],only='bilateral hip flexion',guard=str(GATE)))
    def consider(ac,label,j):
        nonlocal best,stale
        v=validation_both(e,ac,guard,dest/label)
        rank=metric(v)
        log('CHECK',key,label,rank)
        if best is None or rank>best:
            best=rank;stale=0
            record(dest/'candidate.pt',ac,key,j,l.total if j>0 else 0,'individual')
            put(dest/'selection.json',dict(label=label,rank=rank,metrics=v,sim_only=True,deployable=False))
        elif j>0:stale+=1
    # Use independent training and validation splits. No test outcomes participate.
    for j in range(1,limit+1):
        check(150)
        stats=l.step()
        if j in [1,3] or j%8==0 or j==limit:
            f,temp,u=health()
            now=time.time()
            stats.update(warmup_resyncs=int(l.env.warmup_outliers),step=j,key=key,worlds=n,fps=int((l.total-before)/(now-clock)),steps=l.total,
                   gpu_free_mib=f,gpu_temp=temp,gpu_pct=u,wall=time.strftime('%Y-%m-%d %H:%M:%S'))
            before=l.total;clock=now
            with (dest/'progress.jsonl').open('a') as fp:fp.write(json.dumps(stats,allow_nan=False)+'\n')
            log('LEARN',key,j,stats['steps'],stats['fps'],temp,stats.get('activation_gain'))
            record(dest/'latest.pt',l.actor,key,j,l.total,'intermediate')
        if j in [16,56,104,152,200,248] or j==limit:
            if best is None:
                consider(actor(teacher(key)),'prev_individual',0)
                consider(actor(PREV),'prev_shared',0)
            consider(deepcopy(l.actor).cpu().eval(),f'step{j}',j)
            if stale>=3 and j>=152:break
            clock=time.time();before=l.total
    put(dest/'finished.json',dict(done=True,updates=j,steps=l.total,selection=best))
    log('FINISH',key,j,l.total,best)
if __name__=='__main__':
    with exclusive():train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
