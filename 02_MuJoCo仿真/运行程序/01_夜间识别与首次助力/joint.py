from specialist import *
ROOTDIR=OUT/'unified'
ROOTDIR.mkdir(exist_ok=True)
@torch.no_grad()
def bank_for(e,teacher,observer):
    # Deliberately collect on training initial conditions only. No scenario index in the controller.
    xs=[];ys=[];gs=[]
    for case in cases('train')[:12]:
        check(20)
        e.reset(case)
        step=0
        X=[];Y=[];G=[]
        while True:
            x,g=observer.push(torch.from_numpy(e.measure().astype('f'))[None],torch.tensor([step==0]))
            z=teacher(x)
            cmd=target(z,g)[0].numpy()
            X.append(x);Y.append(z.clamp(-2.,2.));G.append(g)
            step+=1
            if e.step(cmd):break
        if e.result()['success']:
            xs+=X;ys+=Y;gs+=G
    if not xs:return None
    return torch.cat(xs),torch.cat(ys),torch.cat(gs)
def clone(version,keys):
    torch.manual_seed(61231)
    observer=Input(1,'cpu',version)
    chunks=[];included=[]
    for key in keys:
        ck=torch.load(OUT/get(OUT/'sources.json')[key]/key/'candidate.pt',weights_only=True,map_location='cpu')
        assert ck['version']==version
        teacher=Hip()
        teacher.load_state_dict(ck['actor']);teacher.eval()
        data=bank_for(build_env(key),teacher,observer)
        if data is None:continue
        chunks.append(data);included.append(key)
        log('CLONE',key,len(data[0]))
    if len(included)<2:raise RuntimeError('fewer than two suitable specialists')
    x,y,g=[torch.cat(a) for a in zip(*chunks)]
    save_pt(ROOTDIR/'bank.pt',dict(x=x,y=y,g=g,tasks=included))
    actor=Hip()
    opt=torch.optim.AdamW(actor.parameters(),lr=.001)
    for epoch in range(48):
        check(15)
        total=0.
        for ix in torch.randperm(len(x)).split(768):
            w=g[ix,None]
            pred=actor(x[ix]+torch.randn_like(x[ix])*.006)
            loss=((pred.tanh()-y[ix].tanh()).square()*w).mean()+.02*((1.-w)*pred.square()).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
            opt.step();total+=loss.item()*len(ix)
        if epoch%8==7:log('joint distillation',epoch+1,total/len(x))
    save(ROOTDIR/'distilled.pt',actor,'joint',version,48,None,'distilled',dict(tasks=included,frames=len(x)))
    put(ROOTDIR/'included.json',included)

def block(key,version,n,budget,prev,out):
    init(401+TASKS.index(key))
    data=torch.load(ROOTDIR/'bank.pt',weights_only=True,map_location='cpu')
    x,y,g=[data[k].cuda() for k in ['x','y','g']]
    e=build_env(key)
    agent=Learner(e,n//2,version,prev)
    # Mix live paired PPO with rehearsal of other motions to reduce forgetting.
    agent.noise=.12
    limit=min(time.time()+budget,END-100)
    i=0
    while i==0 or time.time()<limit:
        check(75)
        i+=1
        m=agent.step()
        agent.opt.param_groups[0]['lr']=min(6e-5,agent.opt.param_groups[0]['lr'])
        ix=torch.randint(len(x),(1024,),device='cuda')
        loss=((agent.actor(x[ix]).tanh()-y[ix].tanh()).square()*g[ix,None]).mean()
        agent.opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(agent.actor.parameters(),.15,error_if_nonfinite=True)
        agent.opt.step()
        if i%10==1:
            f,temp,u=gpu()
            log('MULTI',key,i,m,'C',temp,'VRAM MiB',f)
            if f<850 or temp>=83:raise RuntimeError('GPU headroom')
            save(out.with_suffix('.progress'),agent.actor,'joint',version,i,prev.name,key,m)
    save(out,agent.actor,'joint',version,i,prev.name,key,m)

def choose(version,paths):
    observer=Input(1,'cpu',version)
    names=get(ROOTDIR/'included.json')
    pool={k:build_env(k) for k in names}
    zero={}
    for k,e in pool.items():
        zero[k]=[]
        for case in cases('val'):
            check(20)
            zero[k].append(simulate(e,case,None,None)[0])
    best=None
    for path in paths:
        check(75)
        actor=Hip()
        c=torch.load(path,map_location='cpu',weights_only=True)
        assert c['version']==version
        actor.load_state_dict(c['actor']);actor.eval()
        s=disturbances(actor,observer)
        results={k:validation(e,zero[k],observer,actor) for k,e in pool.items()}
        ranks=[r['rank'] for r in results.values()]
        score=[int(s['all_pass']),sum(r[0] for r in ranks),min(r[1] for r in ranks),*np.sum(np.asarray(ranks)[:,1:],axis=0).tolist()]
        log('JOINT RANK',path.name,score)
        put(ROOTDIR/(path.stem+'_val.json'),dict(rank=score,results=results,passive=s))
        if best is None or score>best:
            best=score
            save_pt(ROOTDIR/'candidate.pt',c)
            put(ROOTDIR/'candidate.json',dict(model=path.name,rank=score,tasks=names,simulation_only=True,deployable=False))
if __name__=='__main__':
    with exclusive():
        mode=sys.argv[1];v=int(sys.argv[2]);args=sys.argv[3:]
        if mode=='distill':clone(v,args)
        elif mode=='select':choose(v,[ROOTDIR/f for f in args])
        elif mode=='block':block(args[0],v,int(args[1]),int(args[2]),ROOTDIR/args[3],ROOTDIR/args[4])
        else:raise ValueError(mode)
