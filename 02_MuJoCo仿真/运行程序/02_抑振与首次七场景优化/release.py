"""Detect the end of body motion from six consecutive causal inertial frames."""
from guard import *
BRAKE=ROOT/'release_detector.pt'
def network_release():
    return nn.Sequential(nn.Linear(35,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
def vectors(x,offset,scale):
    y=(x-offset)/scale
    a=y[:,:-1]
    b=y[:,1:]
    ratio=(a*b).sum(2)/(1.+a.square().sum(2))
    rem=b-a*ratio[:,:,None]
    l=lambda v:torch.log1p(torch.linalg.vector_norm(v,dim=-1))
    return torch.stack([ratio.clamp(-2,2),l(rem[:,:,:3]),l(rem[:,:,3:]),l(b-a),l(b),l(b[:,:,:3]),l(b[:,:,3:])],dim=2).flatten(1)
def config(device):
    return torch.tensor([0.,0.,9.81,0.,0.,0.],device=device),torch.tensor([.12,.12,.12,.01,.01,.01],device=device)
def sample(pos):
    m=len(pos)
    center,scale=config(pos.device)
    rand=lambda *s:torch.rand(m,*s,device=pos.device)
    noise=torch.randn_like(pos)*scale*rand(1,1)*1.65
    a=pos+noise
    # Simulate inertial settling with varied orientations, time constants and vibration.
    j=torch.randint(1,6,(m,),device=pos.device)
    w=pos[torch.arange(m,device=pos.device),j-1][:,None,:]
    dt=(torch.arange(6,device=pos.device)[None,:]-j[:,None]+1).clamp_min(0)[:,:,None]
    damp=torch.exp(-dt/(1.4+rand(1,1)*9.))
    endpoint=center+torch.randn(m,1,6,device=pos.device)*scale*rand(1,1)*1.5
    tail=endpoint+(w-endpoint)*damp
    ripple=torch.sin(dt*rand(1,1)*.5+rand(1,6)*6.28)*scale*rand(1,1)
    b=torch.where(dt>0,tail+ripple,pos)+noise
    return vectors(a,center,scale),vectors(b,center,scale)
def train_release():
    check(120)
    torch.manual_seed(503)
    x=positive('train',95,'cpu')[:,-6:,6:].clone()
    v=positive('val',30,'cpu')[:,-6:,6:].clone()
    va,vb=sample(v)
    m=network_release()
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    best=-1
    for epoch in range(40):
        check(60)
        for ix in torch.randperm(len(x)).split(1536):
            a,b=sample(x[ix]);z=m(torch.cat([a,b])).flatten()
            loss=3.*F.softplus(z[:len(ix)]).mean()+F.softplus(-z[len(ix):]).mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            l=m(va).flatten()
            threshold=max(float(torch.quantile(l,.999)),.5)
            eff=float((m(vb).flatten()>threshold).float().mean())
            false=float((l>threshold).float().mean())
            if eff>best:
                best=eff
                stats=dict(epoch=epoch+1,threshold=threshold,synthetic_sensitivity=eff,false_fraction=false,sim_only=True)
                save_pt(BRAKE,dict(state=m.state_dict(),**stats))
                put(ROOT/'release_val.json',stats)
        if epoch%5==4:log('release',epoch+1,eff,false)
    log('RELEASE DONE',get(ROOT/'release_val.json'))
class FastGuard(Guard):
    def __init__(self,n,device,version=500):
        super().__init__(n,device,version)
        b=torch.load(BRAKE,weights_only=True,map_location='cpu')
        self.release=network_release().to(device)
        self.release.load_state_dict(b['state']);self.release.eval()
        self.threshold=b['threshold']
        self.offset,self.sigma=config(device)
        self.hold=torch.zeros(n,device=device)
    @torch.no_grad()
    def push(self,x,reset):
        h,g=super().push(x,reset)
        v=self.data[:,-6:,6:]
        bad=(self.release(vectors(v,self.offset,self.sigma)).flatten()>self.threshold)
        same=(v[:,-1]-v[:,-2]).abs().amax(1)<1e-7
        shut=(bad|same)&(self.valid[:,-6]>0)
        self.hold=torch.where(shut,torch.full_like(self.hold,15.),(self.hold-1.).clamp_min(0.)).masked_fill(reset,0.)
        self.level=self.level.masked_fill(self.hold>0,0.)
        return h,torch.where(self.hold>0,0.,g)
if __name__=='__main__':train_release()
