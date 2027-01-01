"""Re-use the unchanged physical model, classifier and legacy metrics. Simulation only."""
import sys,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'hip_assist_20261231'
sys.path.insert(1,str(PRIOR))
import context_hip as ctx
from datetime import datetime
# This independent job has its own power, space and stop controls.
ctx.STOP=ROOT/'STOP.request'
ctx.END=datetime(2027,1,1,18,0).timestamp()
from specialist import *
from hip_controller import Input as OldInput
from mixed_stability_ppo import passive_spec
from history_torque_ppo import random_spec
PREV=PRIOR/'assist'/'unified'/'candidate.pt'
BATCH=ROOT/'checkpoints'
BATCH.mkdir(exist_ok=True)
def actor(path=PREV):
    m=Hip()
    c=torch.load(path,map_location='cpu',weights_only=True)
    assert c['version']==500
    m.load_state_dict(c['actor'])
    return m.eval()
SPEC=REGRESSION_SPECS+NEW_SPECS
def result(a,b):
    peak=float(abs(b[:,1:3]).max()-abs(a[:,1:3]).max())
    extra=float(np.sqrt(np.mean(b[-100:,3:5]**2))-np.sqrt(np.mean(a[-100:,3:5]**2)))
    tail=float(np.sqrt(np.mean(b[-100:,7:9]**2)))
    return dict(extra_peak_rad=peak,extra_speed_rms=extra,torque_rms=tail,
        peak_torque=float(np.abs(b[:,7:9]).max()),net_work_j=float(b[:,9:11].sum()),
        passed=peak<=.1 and extra<=.05 and tail<=.1)
@torch.no_grad()
def passive_run(env,spec,policy=None,sensor=None,noise=0.,seed=128,mode='steady'):
    env.reset(spec,8.)
    history=[];info=[]
    rng=np.random.default_rng(seed)
    delay=round(spec['delay']/.02)
    bias=rng.normal(size=6)*np.array([.06]*3+[.008]*3)*noise
    for i in range(400):
        cmd=np.zeros(2)
        if policy is not None:
            imu=np.array([0.,0.,9.81,0.,0.,0.])+bias
            if mode=='wobble':
                imu+=np.array([.32,.28,.34,.038,.033,.042])*np.sin(.087*i+np.arange(6))
            if mode=='freeze':imu=np.array([2.,.5,10.,.2,-.1,.5])
            sample=np.r_[env.data.qpos,env.data.qvel,env.applied,imu]
            if noise:sample+=rng.standard_normal(12)*noise*np.array([.002]*2+[.02]*2+[0.]*2+[.12]*3+[.01]*3)
            history.append(sample.astype('f'))
            if i>=delay:
                x,g=sensor.push(torch.from_numpy(history[i-delay][None]),torch.tensor([i==delay]))
                cmd=target(policy(x),g)[0].numpy()
                info.append([i,g.item(),*x[0,147:147+N].tolist()])
        env.step(cmd)
    return np.asarray(env.trace),np.asarray(info)
def reproduce():
    e=Passive();a=actor();s=OldInput(1,'cpu',500)
    results=[]
    for i in [8,*range(8),9,10,11]:
        check(20)
        spec=SPEC[i]; z,_=passive_run(e,spec)
        b,info=passive_run(e,spec,a,s)
        d=result(z,b)
        ix=info[:,1]>.02
        if ix.any():
            d.update(frames_enabled=int(ix.sum()),first_s=float(info[ix,0][0]*.02),
                     classes=Counter(MODES[k] for k in info[ix,2:].argmax(1)))
        log('REPLAY',i+1,d)
        results.append(dict(case=i+1,spec=spec,**d))
        np.savez_compressed(ROOT/f'repro_{i+1:02d}.npz',zero=z,legacy=b,obs=info)
        put(ROOT/'reproduction.json',results)
if __name__=='__main__':reproduce()
