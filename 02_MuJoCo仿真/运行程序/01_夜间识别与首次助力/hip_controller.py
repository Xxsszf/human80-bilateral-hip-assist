"""Integrated model for lower-body SIMULATION only. No hardware interfaces."""
from mounted import *
from recognize import Temporal,MODES,N,WIN
from torch import nn
from torch.nn import functional as F
from copy import deepcopy
from collections import Counter
from functools import lru_cache
W=147+N+5
OUT=RUN/'assist'
OUT.mkdir(exist_ok=True)
def sensor_path(version):return RUN/'recognition'/str(version)/'tcn.pt'
def build_env(key):
    e=Episode(key)
    folder=RUN/'zero_adapt'/key
    if (folder/'result.json').exists() and (folder/'candidate.pt').exists():
        r=get(folder/'result.json')
        if r.get('updated') and r['selection_rank'][0]==1 and r['selection_rank'][1]>=7:
            ck=torch.load(folder/'candidate.pt',map_location='cpu',weights_only=True)
            assert ck['task']==key and ck['mounted']
            e.tr.actor.load_state_dict(ck['actor']);e.path=folder/'candidate.pt'
    return e

class Input:
    def __init__(self,n,device,version):
        state=torch.load(sensor_path(version),map_location='cpu',weights_only=True)
        assert state['modes']==MODES and state['window']==32
        self.net=Temporal('tcn').to(device)
        self.net.load_state_dict(state['state']);self.net.eval()
        self.mean=state['mean'].to(device)
        self.std=state['std'].to(device)
        self.scale=torch.tensor([1.,1.,5.,5.,10.,10.],device=device)
        self.data=torch.zeros(n,WIN,12,device=device)
        self.valid=torch.zeros(n,WIN,device=device)
    def push(self,x,reset):
        self.data=torch.roll(self.data,-1,1)
        self.valid=torch.roll(self.valid,-1,1)
        self.data.masked_fill_(reset[:,None,None],0.)
        self.valid.masked_fill_(reset[:,None],0.)
        self.valid[:,-1]=1.
        self.data[:,-1]=x
        features=torch.cat((self.data[:,:,:4],self.data[:,:,6:]),2)
        z=self.net(((features-self.mean)/self.std).clamp(-7,7))
        prob=z[:,:N].softmax(1)
        # No reference pose, task key, simulation time or force plates in this observation.
        ready=self.valid[:,0]
        aux=torch.cat([prob,z[:,N:].clamp(-2,2)],1)*ready[:,None]
        hist=torch.cat([(self.data[:,-21:,:6]/self.scale).flatten(1),self.valid[:,-21:],aux],1)
        gate=ready*((prob.amax(1)-.55)/.35).clamp(0.,1.)*(1.-prob[:,0]).square()
        # Quiet or uncertain motion suppresses the simulated target.
        gate*=((self.data[:,-6:,2:4].abs().amax((1,2))-.12)/.42).clamp(0.,1.)
        return hist,gate

class Hip(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(W,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2))
        state=torch.load(SOURCE,weights_only=True,map_location='cpu')['model_state_dict']
        with torch.no_grad():
            self.net[0].weight[:,:147].copy_(state['actor.0.weight'])
            self.net[0].weight[:,147:].mul_(.25)
            self.net[0].bias.copy_(state['actor.0.bias'])
            self.net[2].weight.copy_(state['actor.2.weight'])
            self.net[2].bias.copy_(state['actor.2.bias'])
            # Retain the temporal representation but start with no assist.
            self.net[4].weight.zero_();self.net[4].bias.zero_()
    def forward(self,x):return self.net(x)
def target(z,g):
    return 3.*torch.tanh(z)*g[:,None]

def cases(split):
    starts={'train':[0,6,16,24,30,36,46,52,60,64,68,76,78,84,90,94],
            'val':[0,8,20,34,48,62,74,88],
            'test':list(range(1,100,2))}[split]
    if split=='test':starts=np.random.default_rng(886).choice(starts,32,replace=False).tolist()
    rng=np.random.default_rng({'train':346,'val':641,'test':8809}[split])
    return [(i,0. if i==0 else float(rng.uniform(-.012,.012)),0. if i==0 else float(rng.uniform(-.035,.035))) for i in starts]

@torch.no_grad()
def simulate(e,case,sensor,actor,noisy=False):
    e.reset(case);trace=[];prev=False;invalid=0;seq=0
    rg=np.random.default_rng(4631+case[0]);last=None
    while True:
        sample=e.measure()
        if noisy:
            sample+=rg.normal(size=12)*np.array([.002]*2+[.02]*2+[0.]*2+[.12]*3+[.01]*3)
            lag=last
            last=sample
            if lag is not None:sample=lag
        if actor is None:cmd=np.zeros(2)
        else:
            x,gate=sensor.push(torch.from_numpy(sample.astype('f'))[None],torch.tensor([not prev]))
            cmd=target(actor(x),gate)[0].numpy()
            if gate.item()==0:invalid+=1
            prev=True
        trace.append([*sample,*cmd,float(np.mean(e.d.act**2)),*e.d.qpos[:3],*e.d.qvel[:3]])
        if e.step(cmd):break
    a=np.asarray(trace)
    result=e.result()
    result.update(activation=float(a[:,14].mean()),rms=float(np.sqrt(np.mean(a[:,4:6]**2))),
                  peak=float(np.abs(a[:,4:6]).max()),gate_zero=invalid,frames=len(a))
    return result,a,np.asarray(e.q)

def compare(base,a):
    dr=a['activation']/max(base['activation'],1.e-8)-1
    stable=a['success'] and a['path_rmse_m']<=base['path_rmse_m']+.015 and a['final_error_m']<=base['final_error_m']+.03
    return dict(complete=a['success'],tracking_ok=bool(stable),effort_change_pct=100*dr if a['success'] else None,
        active=a['rms']>.02,improved=bool(stable and dr<0 and a['rms']>.02))

def assess_pair(e,case,sensor,actor,baseline=None,noisy=False):
    if baseline is None:baseline=simulate(e,case,None,None)[0]
    r,_,_=simulate(e,case,sensor,actor,noisy)
    return dict(case=case,zero=baseline,assisted=r,paired=compare(baseline,r) if baseline['success'] else None)

def summary(rows):
    good=[r['paired'] for r in rows if r['paired']]
    deltas=[r['effort_change_pct'] for r in good if r['complete']]
    return dict(trials=len(rows),zero_success=len(good),assisted_success=sum(r['assisted']['success'] for r in rows),
        both_complete=sum(r['complete'] for r in good),gait_ok=sum(r['tracking_ok'] for r in good),
        improved=sum(r['improved'] for r in good),active=sum(r['active'] for r in good),
        mean_effort_change_pct=float(np.mean(deltas)) if deltas else None,
        deployable=False)
def validation_rank(rows):
    s=summary(rows)
    avg=s['mean_effort_change_pct']
    return [int(rows[0]['assisted']['success']),s['both_complete'],s['gait_ok'],s['improved'],s['active'],-avg if avg is not None else -999]
