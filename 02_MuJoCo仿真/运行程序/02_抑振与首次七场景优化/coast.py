from transitions import *
@torch.no_grad()
def coast(policy,observer,spec,x,seed,mode):
    # A synthetic change of model tests retained history, not a human transition.
    e=Passive()
    spec=spec.copy()
    # Start the free swing with the previous hip velocity and a continuous hip angle.
    spec['q']=(x[-1,:2]+.02*x[-1,2:4]).astype(float).tolist()
    spec['v']=x[-1,2:4].astype(float).tolist()
    e.reset(spec,8.)
    e.applied[:]=x[-1,4:6]
    for _ in range(400):e.step(np.zeros(2))
    zero=np.asarray(e.trace)
    rng=np.random.default_rng(seed)
    e.reset(spec,8.)
    delay=round(spec['delay']/.02)
    e.applied[:]=x[-1,4:6]
    hist=list(x)
    cmd=np.zeros(2)
    for j,h in enumerate(x[:-delay] if delay else x):
        inp,g=observer.push(torch.tensor(h[None],dtype=torch.float32),torch.tensor([j==0]))
        cmd=target(policy(inp),g)[0].numpy()
    previous=x[-1,6:].copy()
    for i in range(400):
        imu=np.array([0.,0.,9.81,0.,0.,0.])
        if mode=='dropout':imu*=0.
        elif mode=='frozen':imu=previous.copy()
        else:
            imu+=np.exp(-i/6.)*(previous-imu)
            imu+=rng.normal(size=6)*np.array([.12]*3+[.01]*3)
        h=np.r_[e.data.qpos,e.data.qvel,e.applied,imu].astype('f')
        hist.append(h)
        z,gate=observer.push(torch.from_numpy(hist[-1-delay][None]),torch.tensor([False]))
        u=target(policy(z),gate)[0].numpy()
        e.step(u)
    b=np.asarray(e.trace)
    row=result(zero,b)
    ix=np.flatnonzero(np.abs(b[:,7:9]).max(axis=1)>.1)
    row['last_output_s']=float((1+ix[-1])*.02) if len(ix) else 0.
    row['tail_settled']=bool(row['extra_speed_rms']<=.05 and row['torque_rms']<=.1)
    return row
def coasts(model,save_as,classic=False,seed=853):
    dest=ROOT/save_as
    dest.mkdir(exist_ok=True,parents=True)
    sensor=OldInput(1,'cpu',500) if classic else Guard(1,'cpu')
    rows=[]
    for j,key in enumerate(ORDER):
        x=np.load(rawref(key)/'standard.npz')['assisted'][:,:12].astype('f')
        for k,mode in enumerate(['settling','frozen','settling']):
            check(30)
            t=int(len(x)*[.32,.48,.62][k])
            spec=SPEC[8].copy()
            spec['delay']=[.02,.04,.06][k]
            row=coast(model,sensor,spec,x[t-48:t],seed+j*3+k,mode)
            rows.append(dict(key=key,mode=mode,**row))
        out=dict(synthetic=True,limitation='spliced gait history and passive model; continuous hip q,v,tau at a change of simulated dynamics',total=len(rows),
            passed=sum(r['passed'] for r in rows),tail_settled=sum(r['tail_settled'] for r in rows),
            latest_output=max(r['last_output_s'] for r in rows),cases=rows)
        put(dest/'coast.json',out)
        log('TRANSITION',save_as,key,out['passed'],out['tail_settled'],out['total'],out['latest_output'])
    return out

if __name__=='__main__':
    m=actor()
    switches(m,'verified')
    coasts(m,'verified')
    coasts(m,'original',True)
    suite(m,'verified',36)
