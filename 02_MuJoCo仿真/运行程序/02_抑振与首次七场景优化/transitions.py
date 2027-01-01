from walk import *
@torch.no_grad()
def switch(policy,observer,spec,x,seed,mode):
    # A discontinuous synthetic splice tests retained history, not a human transition.
    e=Passive()
    zero,_=passive_run(e,spec)
    rng=np.random.default_rng(seed)
    e.reset(spec,8.)
    delay=round(spec['delay']/.02)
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
def switches(model,save_as,classic=False,seed=853):
    dest=ROOT/save_as
    dest.mkdir(exist_ok=True,parents=True)
    sensor=OldInput(1,'cpu',500) if classic else Guard(1,'cpu')
    rows=[]
    for j,key in enumerate(ORDER):
        x=np.load(rawref(key)/'standard.npz')['assisted'][:,:12].astype('f')
        for k,mode in enumerate(['dropout','frozen','settling']):
            check(30)
            t=int(len(x)*[.32,.48,.62][k])
            spec=SPEC[8].copy()
            spec['delay']=[.02,.04,.06][k]
            row=switch(model,sensor,spec,x[t-48:t],seed+j*3+k,mode)
            rows.append(dict(key=key,mode=mode,**row))
        out=dict(synthetic=True,limitation='spliced gait history and passive model; discontinuous states',total=len(rows),
            passed=sum(r['passed'] for r in rows),tail_settled=sum(r['tail_settled'] for r in rows),
            latest_output=max(r['last_output_s'] for r in rows),cases=rows)
        put(dest/'transitions.json',out)
        log('TRANSITION',save_as,key,out['passed'],out['tail_settled'],out['total'],out['latest_output'])
    return out
def dynamics(z):
    x=z[:,4:6]
    effort=float(np.sqrt((x*x).mean()))
    accel=float(np.sqrt(np.mean(np.diff(x,2,axis=0)**2)))
    spec=abs(np.fft.rfft((x-x.mean(0))*np.hanning(len(x))[:,None],axis=0))**2
    high=float(spec[np.fft.rfftfreq(len(x),.02)>6.].sum()/max(1e-12,spec.sum()))
    return dict(rms=effort,second_difference_rms=accel,energy_above_6hz_fraction=high)
def active_motion(policy,label):
    sensor=Guard(1,'cpu')
    out=[]
    for key in ORDER:
        check(20)
        e=build_env(key)
        try:
            r,x,q=simulate(e,(0,0.,0.),sensor,policy)
        except FloatingPointError as error:
            if str(error)!='physics':raise
            r=dict(success=False)
            x=q=None
            log('STANDARD DIVERGENCE',label,key,e.i)
        refdir=ref(key) if (ref(key)/'standard.npz').exists() else rawref(key)
        with np.load(refdir/'standard.npz') as prev:
            baseline=dynamics(prev['assisted'])
        dest=ROOT/label/key
        dest.mkdir(exist_ok=True,parents=True)
        current=None
        if x is not None and len(x)>2:
            np.savez_compressed(dest/'standard.npz',assisted=x,qpos_assist=q,hz=50,pose_hz=100)
            current=dynamics(x)
        out.append(dict(key=key,prior=baseline,now=current,success=r['success'],previous=str(refdir)))
        put(ROOT/label/'active_motion.json',out)
        log('STANDARD',label,key,r['success'],out[-1]['now'])
    return out
if __name__=='__main__':
    m=actor()
    switches(m,'guarded')
    switches(m,'original',True)
    active_motion(m,'guarded')
