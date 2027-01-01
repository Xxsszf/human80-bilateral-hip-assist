"""Causal activity corroboration trained on physical gait vs passive/ambiguous sensor histories."""
from bench import *
GATE=ROOT/'motion_gate.pt'
def features(x):
    # Exclude both torque channels, use centered sensor histories only.
    h=torch.cat([x[:,:,:4],x[:,:,6:]],dim=2)
    def amplitude(y):return y.std(1,unbiased=False)
    return torch.log(torch.cat([amplitude(h),amplitude(h[:,1:]-h[:,:-1]),amplitude(h[:,-10:])],1)+1e-4)
def model():
    return nn.Sequential(nn.Linear(30,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
def positive(split,limit,dev):
    out=[];counts={}
    for key in TASKS:
        check(60)
        n=0;count=0
        for file in sorted((PRIOR/'data'/key).glob(split+'_*.json')):
            if not get(file)['success']:continue
            with np.load(file.with_suffix('.npz'),allow_pickle=False) as d:
                moving=np.abs(d['privileged'][:,8])>.19
                # Translation is only a training annotation. No root signals at inference.
                ends=np.flatnonzero(moving & (np.arange(len(moving))>=31))[::3]
                x=d['x'][ends[:,None]+np.arange(-31,1)]
                out.append(x)
                count+=len(x);n+=1
            if n>=limit:break
        counts[key]=count
    log('motion windows',split,counts)
    return torch.tensor(np.concatenate(out),device=dev)
def generate(real,seed):
    torch.manual_seed(seed)
    dev=real.device
    std=torch.tensor([.002,.002,.02,.02,0,0,.12,.12,.12,.01,.01,.01],device=dev)
    rows=[]
    for pos in real.split(3072):
        n=len(pos)
        def rand(*shape):return torch.rand(n,*shape,device=dev)
        t=torch.arange(32,device=dev)[None,:,None]*.02
        # Damped free swings as well as sustained and growing oscillations.
        phase=rand(1,2)*6.283
        w=4.+rand(1,1)*7.
        damp=-1.2+rand(1,1)*5.
        a=(.018+rand(1,2).square()*.61)*torch.exp(-damp*t)
        ang=w*t+phase
        neg=torch.zeros_like(pos)
        neg[:,:,:2]=a*torch.sin(ang)+rand(1,2)*.1-.05
        neg[:,:,2:4]=a*(w*torch.cos(ang)-damp*torch.sin(ang))
        # Include true joint motion with a missing/frozen IMU.
        neg[:n//4,:,:4]=pos[:n//4,:,:4]
        neg[:,:,8]=9.81
        ripple=torch.tensor([.52,.52,.52,.072,.072,.072],device=dev)
        neg[:,:,6:]+=ripple*rand(1,1)*torch.sin(t*(1.+rand(1,1)*9.)+rand(1,6)*6.28)
        neg[:n//5,:,6:]=pos[:n//5,-1:,6:]
        for y in (pos,neg):
            aug=y+torch.randn_like(y)*std*(rand(1,1)*1.9)
            rows.append((features(aug),int(y is pos)))
    return torch.cat([x for x,_ in rows]),torch.cat([torch.full((len(x),),v,device=dev,dtype=torch.float32) for x,v in rows])
def fit():
    check(120)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda':torch.cuda.set_per_process_memory_fraction(.38)
    x,y=generate(positive('train',135,dev),1741)
    v,t=generate(positive('val',36,dev),21791)
    mean=x.mean(0);std=x.std(0).clamp_min(.1)
    x=(x-mean)/std;v=(v-mean)/std
    m=model().to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    best=1e6
    for epoch in range(32):
        check(20)
        m.train()
        for ix in torch.randperm(len(x),device=dev).split(1024):
            logits=m(x[ix]).flatten()
            loss=F.binary_cross_entropy_with_logits(logits,y[ix],weight=1.+3.*(1.-y[ix]))
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            prob=m(v).flatten().sigmoid()
            miss=(prob[t>0]<.80).float().mean().item();false=(prob[t==0]>.45).float().mean().item()
            score=miss+6*false
            if score<best:
                best=score
                state=dict(epoch=epoch+1,miss=miss,false_motion=false,train=len(x),val=len(v))
                save_pt(GATE,dict(state={k:z.cpu() for k,z in m.state_dict().items()},mean=mean.cpu(),std=std.cpu(),simulation_only=True,**state))
                put(ROOT/'gate_val.json',state)
        if epoch%5==0:log('gate',epoch+1,miss,false)
    b=torch.load(GATE,map_location=dev,weights_only=True);m.load_state_dict(b['state'])
    u,r=generate(positive('test',60,dev),45091)
    with torch.no_grad():
        pr=m((u-mean)/std).flatten().sigmoid()
        record=dict(windows=len(u),positive=int((r>0).sum()),miss=float((pr[r>0]<.8).float().mean()),false_motion=float((pr[r==0]>.45).float().mean()))
        put(ROOT/'gate_test.json',record)
        log('GATE DONE',record)
class MotionGuard(OldInput):
    def __init__(self,n,device,version=500):
        super().__init__(n,device,version)
        b=torch.load(GATE,map_location='cpu',weights_only=True)
        self.detector=model().to(device)
        self.detector.load_state_dict(b['state']);self.detector.eval()
        self.center=b['mean'].to(device);self.unit=b['std'].to(device)
        self.level=torch.zeros(n,device=device)
    @torch.no_grad()
    def push(self,x,reset):
        valid=torch.isfinite(x).all(1)
        reset=reset|~valid
        hist,raw=super().push(torch.nan_to_num(x,nan=0.,posinf=0.,neginf=0.),reset)
        p=self.detector(((features(self.data)-self.center)/self.unit).clamp(-8,8)).flatten().sigmoid()
        motion=self.data[:,-12:,6:].std(1,unbiased=False)
        evidence=(motion[:,:3].norm(dim=1)>.38)&(motion[:,3:].norm(dim=1)>.048)
        delta=self.data[:,-4:,6:]-self.data[:,-1:,6:]
        frozen=delta.abs().amax((1,2))<1e-6
        ok=valid&(self.valid[:,0]>0)&evidence&~frozen&(p>.45)
        desired=raw*((p-.45)/.40).clamp(0,1)
        last=self.level.masked_fill(reset,0.)
        self.level=torch.where(ok,last+(desired-last).clamp(-.36,.20),0.)
        return hist,torch.minimum(self.level,raw)
class Guard(MotionGuard):
    """Revision 2. Restart observation history after inconsistent sensor frames."""
    @torch.no_grad()
    def push(self,x,reset):
        last=self.data[:,-1]
        discrepancy=x[:,:2]-last[:,:2]-.01*(last[:,2:4]+x[:,2:4])
        lost=(discrepancy.abs().amax(1)>.05)&(self.valid[:,-1]>0)
        invalid=x[:,6:].abs().amax(1)<1e-7
        return super().push(x,reset|lost|invalid)
if __name__=='__main__':fit()
