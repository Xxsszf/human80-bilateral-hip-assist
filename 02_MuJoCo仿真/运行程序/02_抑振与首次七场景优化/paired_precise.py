"""Paired zero-versus-assisted 50 Hz GPU PPO. Only hip forces, simulation only."""
from guard import *
from training.learner import Simulator,gae,policy_loss
from training.plan import exclusive
import subprocess
HORIZON=32
class Paired:
    def __init__(self,e,n,version):
        import warp as wp
        self.n=n
        self.e=e
        self.sc=e.sc
        self.task=Tracking(self.sc,deepcopy(e.tr.actor).cuda().eval(),'cuda')
        torch.cuda.synchronize()
        self.s=Simulator(self.sc,2*n)
        self.force=wp.to_torch(self.s.data.qfrc_applied)
        self.sens=wp.to_torch(self.s.data.sensordata)
        self.qa=torch.tensor(e.qa,device='cuda',dtype=torch.long)
        self.va=torch.tensor(e.va,device='cuda',dtype=torch.long)
        self.neutral=torch.tensor(e.m.qpos0[e.qa],device='cuda',dtype=torch.float32)
        assert self.sens.shape==(2*n,10) and self.force.shape==(2*n,34) and self.sc.last%2==0
        self.index=torch.zeros(n,device='cuda',dtype=torch.long)
        self.tau=torch.zeros(n,2,device='cuda')
        self.observer=Guard(n,'cuda',version)
        self.rows=torch.arange(n,device='cuda')
        self.buffer=torch.zeros(n,4,12,device='cuda')
        self.delay=torch.zeros(n,dtype=torch.long,device='cuda')
        self.gain=torch.zeros(n,1,device='cuda')
        self.std=torch.tensor([.002]*2+[.02]*2+[0.]*2+[.12]*3+[.01]*3,device='cuda')
        self.bias=torch.zeros(n,12,device='cuda')
        self.previous_change=torch.zeros(n,2,device='cuda')
        self.unassisted=torch.ones(n,dtype=torch.bool,device='cuda')
        self.warmup_outliers=torch.zeros((),device='cuda')
        self.reset(self.index==0)

    @torch.no_grad()
    def obs(self,mask):
        n=self.n;s=self.s
        raw=torch.cat([s.qpos[:n].index_select(1,self.qa)-self.neutral,s.qvel[:n].index_select(1,self.va),
            self.tau,self.sens[:n,4:10]],1)
        # Only measured channels, no task ID, goal phase or baseline outputs.
        # Randomize whole-frame latency, white noise and constant offset for each episode.
        draw=torch.rand(n,device='cuda')
        ticks=(draw>.46).long()+(draw>.84).long()+(draw>.96).long()
        self.delay=torch.where(mask,ticks,self.delay)
        mix=torch.rand(n,1,device='cuda')
        self.gain=torch.where(mask[:,None],(mix>.25)*mix*1.65,self.gain)
        self.bias=torch.where(mask[:,None],torch.randn_like(raw)*self.std*self.gain*.33,self.bias)
        noisy=raw+self.bias+torch.randn_like(raw)*self.gain*self.std
        self.buffer=torch.roll(self.buffer,1,1)
        self.buffer[:,0]=noisy
        self.buffer=torch.where(mask[:,None,None],noisy[:,None,:],self.buffer)
        self.x,self.g=self.observer.push(self.buffer[self.rows,self.delay],mask)
        self.previous_change.masked_fill_(mask[:,None],0.)

    @torch.no_grad()
    def reset(self,mask):
        n=self.n;s=self.s;t=self.task
        self.unassisted.logical_or_(mask)
        choice=torch.rand(n,device='cuda')
        proposed=2*torch.randint(0,(self.sc.last-120)//2,(n,),device='cuda')
        near=2*torch.randint(0,50,(n,),device='cuda')
        proposed=torch.where(choice<.62,near,proposed)
        proposed=torch.where(choice<.12,0,proposed)
        self.index=torch.where(mask,proposed,self.index)
        q=t.q[self.index];v=t.v[self.index]
        q[:,0]+=(torch.rand(n,device='cuda')-.5)*.024
        v[:,1]+=(torch.rand(n,device='cuda')-.5)*.07
        both=mask.repeat(2)
        self.tau.masked_fill_(mask[:,None],0.)
        self.force.masked_fill_(both[:,None],0.)
        s.time.masked_fill_(both,0.)
        for var,value in [(s.qpos,q.repeat(2,1)),(s.qvel,v.repeat(2,1)),(s.act,.08),(s.ctrl,.08),(s.qacc_warmstart,0.)]:
            var.copy_(torch.where(both[:,None],value,var))
        s.forward()
        self.obs(mask)

    @torch.no_grad()
    def step(self,action):
        s=self.s;n=self.n;t=self.task
        old=self.tau.clone()
        self.unassisted.logical_and_(action.abs().amax(1)==0.)
        idx=self.index.repeat(2)
        for _ in range(2):
            self.tau.add_((action-self.tau).clamp(-.50,.50))
            self.force[:n].index_copy_(1,self.va,self.tau)
            controls=t.actor(t.obs(s,idx)).clamp(0.,1.)
            controls[:n].copy_(torch.where(self.unassisted[:,None],controls[n:],controls[:n]))
            s.ctrl.copy_(controls)
            s.advance()
            idx+=1
        self.index=idx[:n]
        # A single common trajectory until the very first nonzero target. Thereafter
        # the assisted and control worlds evolve independently for the entire episode.
        self.raw_diff=(s.qpos[:n]-s.qpos[n:]).abs().amax(1)
        self.warmup_outliers.add_((self.unassisted & (self.raw_diff>1e-4)).sum())
        for state in (s.qpos,s.qvel,s.act,s.ctrl,s.qacc_warmstart):
            state[:n].copy_(torch.where(self.unassisted[:,None],state[n:],state[:n]))
        q=s.qpos
        err=q[:,:3]-t.q[idx,:3]
        angle=4*(1.-(q[:,3:7]*t.q[idx,3:7]).sum(1).square()).clamp_min(0)
        fail=(err[:,2].abs()>.27)|(err[:,0].abs()>.32)|(err[:,1].abs()>.44)|(angle>.92)|(s.qvel.abs().amax(1)>150)
        finite=s.qpos.isfinite().all(1)&s.qvel.isfinite().all(1)&s.act.isfinite().all(1)
        fail=fail|~finite
        end=self.index>=self.sc.last
        done=fail[:n]|fail[n:]|end
        # Compare only synchronized pairs; neither policy gets credit for early failure.
        effort=s.act.square().mean(1)
        gain=((effort[n:]-effort[:n])/effort[n:].clamp_min(.025)).clamp(-.6,.6)
        pelvis=err.square().sum(1)
        vdiff=(s.qvel[:,:3]-t.v[idx,:3]).square().sum(1)
        track=(pelvis[:n]-pelvis[n:]-.0006).clamp_min(0)
        lag=(vdiff[:n]-vdiff[n:]-.005).clamp_min(0)
        dwork=(self.tau*s.qvel[:n].index_select(1,self.va)).sum(1)
        power=dwork.clamp(-5.,5.)
        # Keep assistance effective without rewarding positive feedback into free motion.
        r=7.*gain-1.15*torch.log1p(track/.005)-.20*torch.log1p(lag/.05)
        change=self.tau-old
        r-=.045*(change-self.previous_change).square().sum(1)
        self.previous_change=change
        r-=.25*((err[:n,:2].norm(dim=1)-err[n:,:2].norm(dim=1)-.01).clamp_min(0)/.04).clamp_max(4.)
        r-=.025*(self.tau-old).square().sum(1)+.004*self.tau.square().sum(1)
        r+=.003*power
        r-=.18*(t.v[self.index,1].abs()<.06)*self.tau.square().sum(1)
        r-=14.*fail[:n]+1.*fail[n:]
        r-=3.*(end & ((err[:n,1].abs()>.18)|(err[:n,0].abs()>.19)))
        stats=torch.stack([gain.sum(),self.tau.abs().sum(),fail[:n].sum(),fail[n:].sum(),
            (~finite).sum(),self.force[n:].abs().max(),self.g.sum()])
        self.reset(done)
        return r,done,stats

def network():
    return nn.Sequential(nn.Linear(W,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,1))
class Learner:
    def __init__(self,e,n,version,source=None):
        self.env=Paired(e,n,version)
        self.n=n
        self.actor=Hip().cuda()
        self.v=network().cuda()
        if source:self.actor.load_state_dict(torch.load(source,map_location='cpu',weights_only=True)['actor'])
        self.opt=torch.optim.Adam(self.actor.parameters(),lr=6.e-5,fused=True)
        self.cv=torch.optim.Adam(self.v.parameters(),lr=7e-4,fused=True)
        self.total=0
        self.noise=.115
    @torch.no_grad()
    def collect(self):
        e=self.env
        obs=[];mu=[];eps=[];rs=[];ds=[];vs=[];gates=[]
        stats=torch.zeros(7,device='cuda')
        for j in range(HORIZON):
            obs.append(e.x);gates.append(e.g)
            m=self.actor(e.x)
            mu.append(m)
            vs.append(self.v(e.x).flatten())
            eps.append(torch.randn_like(m))
            r,done,z=e.step(target(m+self.noise*eps[-1],e.g))
            stats+=z
            rs.append(r);ds.append(done.float())
            if j%4==3:torch.cuda.current_stream().synchronize()
        vs=torch.stack(vs);rs=torch.stack(rs)
        adv=gae(vs,rs,torch.stack(ds),self.v(e.x).flatten())
        flat=lambda a:torch.stack(a).flatten(0,1)
        return flat(obs),flat(mu),flat(eps),adv.flatten(),(adv+vs).flatten(),flat(gates),stats,rs.mean()
    def step(self):
        x,mu,eps,adv,ret,gates,s,r=self.collect()
        if not torch.isfinite(adv).all() or s[4].item()!=0 or s[5].item()!=0:
            raise FloatingPointError('invalid paired dynamics or nonzero control on baseline')
        mask=gates>.05
        active=adv[mask]
        self.total+=len(x)
        if len(active)<128:return dict(warmup=True,steps=self.total)
        a=(adv-active.mean())/(active.std()+1e-6)
        kls=[]
        for epoch in range(3):
            for ix in torch.randperm(len(x),device='cuda').split(4096):
                v=self.v(x[ix]).flatten()
                vl=F.smooth_l1_loss(v,ret[ix])
                self.cv.zero_grad(set_to_none=True);vl.backward()
                nn.utils.clip_grad_norm_(self.v.parameters(),1.,error_if_nonfinite=True);self.cv.step()
                sel=ix[mask[ix]]
                if len(sel)<32:continue
                new=self.actor(x[sel])
                loss,kl=policy_loss(new,mu[sel],eps[sel],a[sel],self.noise)
                self.opt.zero_grad(set_to_none=True)
                (loss+.002*new.square().mean()).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(),.6,error_if_nonfinite=True);self.opt.step()
                kls.append(kl)
            if kls and torch.stack(kls[-4:]).mean().item()>.018:break
        kl=torch.stack(kls).mean().item() if kls else 0.
        g=self.opt.param_groups[0]
        g['lr']=min(8.e-5,max(7.e-6,g['lr']*(.72 if kl>.018 else 1.08 if kl<.005 else 1.)))
        return dict(steps=self.total,kl=kl,reward=float(r),active=float(mask.float().mean()),
            activation_gain=float(s[0])/len(x),mean_abs_torque=float(s[1])/(2*len(x)),
            failed_assist=int(s[2]),failed_zero=int(s[3]))
def gpu():
    res=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return list(map(float,res.strip().split(',')))
def init(seed):
    check(90)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.set_device(0)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_float32_matmul_precision('highest')
