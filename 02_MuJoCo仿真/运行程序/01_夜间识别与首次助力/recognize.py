"""Causal lower-body motion recognition, speed and bilateral stride phase. No actuation."""
from context_hip import *
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
DATA=RUN/'data'
OUT=RUN/'recognition'
MODES=['still','start','stop','forward','backward','uphill','downhill','stair_descent','rough_terrain']
N=len(MODES)
WIN=32

def targets(key,y):
    # Ground truth only; no absolute positions, velocities of the root or reference time fed to network.
    s=-y[:,5]
    speed=uniform_filter1d(-y[:,8],size=17,mode='nearest')
    trend=uniform_filter1d(speed,size=23,mode='nearest')
    mode=np.full(len(speed),3,np.int64)
    if key=='backward':mode[:]=4
    if key in ('uphill','downhill'):mode[(s>=.85)&(s<3.57)]=MODES.index(key)
    if key=='stair_descent':mode[(s>=.75)&(s<1.95)]=7
    if key=='rough_terrain':mode[(s>=.17)&(s<3.91)]=8
    # Transition labels use changes of the smoothed reference-free speed.
    mag=abs(trend)
    still=mag<.075
    early=np.r_[np.repeat(mag[0],25),mag[:-25]]
    late=np.r_[mag[25:],np.repeat(mag[-1],25)]
    mode[(early<.10)&(late>.19)]=1
    mode[(late<.10)&(early>.19)]=2
    mode[still]=0
    phase=np.zeros((len(speed),2,2),np.float32)
    for j in range(2):
        load=uniform_filter1d(y[:,j*2:j*2+2].sum(1),5)
        contact=load>65
        starts=np.flatnonzero(contact[1:]&~contact[:-1])+1
        edges=[]
        for a in starts:
            if a>=4 and not contact[a-4:a].any() and contact[a:a+4].sum()>=3 and (not edges or a-edges[-1]>24):
                edges.append(a)
        for a,b in zip(edges,edges[1:]):
            if 32<=b-a<=98 and not still[a:b].any():
                angle=np.arange(b-a)*2*np.pi/(b-a)
                phase[a:b,j]=np.stack([np.sin(angle),np.cos(angle)],1)
    return mode,speed,phase

class Temporal(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='tcn':
            layers=[]
            for j in range(4):
                layers+=[nn.Conv1d(10 if j==0 else 48,48,3,dilation=2**j),nn.SiLU()]
            self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(48,N+5))
        else:
            self.net=nn.Sequential(nn.Flatten(),nn.Linear(10*WIN,112),nn.SiLU(),nn.Dropout(.08),nn.Linear(112,N+5))
    def forward(self,x):
        return self.net(x.transpose(1,2))

def dataset(count,split,dev):
    streams=[];targets_list=[];indices=[];offset=0;used=0
    for folder in sorted(DATA.iterdir()):
        if not folder.is_dir():continue
        for f in sorted(folder.glob(split+'_*.json')):
            if int(f.stem.split('_')[-1])>=count or not get(f)['success']:continue
            with np.load(f.with_suffix('.npz'),allow_pickle=False) as z:
                x=z['x'][:,[0,1,2,3,6,7,8,9,10,11]]
                m,v,ph=targets(folder.name,z['privileged'])
            if len(x)<WIN:continue
            streams.append(x)
            targets_list.append(np.column_stack([m,v,ph.reshape(-1,4)]).astype('f'))
            indices.append(np.arange(WIN-1,len(x),2)+offset)
            offset+=len(x);used+=1
    log('loaded',split,count,used,'episodes',offset,'frames')
    return [torch.tensor(np.concatenate(a),device=dev) for a in (streams,targets_list,indices)]
def batches(ds,stride,shuffle):
    x,y,index=ds
    ix=index[torch.randperm(len(index),device=x.device)] if shuffle else index
    for end in ix.split(stride):
        yield x[end[:,None]+torch.arange(1-WIN,1,device=x.device)],y[end]

@torch.no_grad()
def metrics(net,ds):
    net.eval()
    preds=[];ys=[]
    for x,y in batches(ds,1024,False):
        preds.append(net(x));ys.append(y)
    p=torch.cat(preds);y=torch.cat(ys)
    truth=y[:,0].long();prob=p[:,:N].softmax(1);conf,guess=prob.max(1)
    cm=torch.bincount(truth*N+guess,minlength=N*N).view(N,N)
    f1=2*cm.diag()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    pred=p[:,N+1:].view(-1,2,2);target=y[:,2:].view(-1,2,2)
    good=target.norm(dim=2)>.5
    delta=F.cosine_similarity(pred,target,dim=2).clamp(-1,1).acos()/(2*np.pi)
    return dict(macro_f1=float(f1.mean()),f1=f1.tolist(),accuracy=float((guess==truth).float().mean()),
                confusion=cm.tolist(),phase_mae_cycle=float(delta[good].mean()) if good.any() else None,
                valid_phase_samples=int(good.sum()),speed_mae=float((p[:,N]-y[:,1]).abs().mean()),
                still_false_motion=float((guess[truth==0]!=0).float().mean()) if (truth==0).any() else None,
                confidence_below_70=float((conf<.7).float().mean()))

def fit(count,dev):
    torch.manual_seed(832)
    folder=OUT/str(count);folder.mkdir(exist_ok=True,parents=True)
    train=dataset(count,'train',dev);val=dataset(count,'val',dev)
    test=dataset(count,'test',dev) if count==500 else None
    mean=train[0].mean(0)
    std=train[0].std(0).clamp_min(.01)
    for ds in (train,val,test):
        if ds is not None:ds[0].sub_(mean).div_(std).clamp_(-7.,7.)
    labels=train[1][train[2],0].long()
    hist=torch.bincount(labels,minlength=N)
    weights=(hist.sum()/hist.clamp_min(1)/N).sqrt().clamp(.4,4.)
    log('class counts',hist.tolist())
    for kind in ('mlp','tcn'):
        net=Temporal(kind).to(dev)
        optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0008)
        epochs=12 if count<500 else 28
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
        best=-1e6
        for epoch in range(epochs):
            check(20)
            net.train()
            for i,(x,y) in enumerate(batches(train,768,True)):
                if i%100==0:check(10)
                x=x+torch.randn_like(x)*.035
                z=net(x)
                phase=y[:,2:].reshape(-1,2,2)
                err=(z[:,N+1:].reshape(-1,2,2)-phase).square().sum(-1)
                valid=phase.norm(dim=-1)>.5
                ploss=(err*valid).sum()/valid.sum().clamp_min(1)
                loss=F.cross_entropy(z[:,:N],y[:,0].long(),weight=weights)+.60*ploss+1.8*F.smooth_l1_loss(z[:,N],y[:,1],beta=.2)
                optimizer.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);optimizer.step()
            sched.step()
            v=metrics(net,val)
            score=v['macro_f1']-.6*(v['phase_mae_cycle'] or 0.)-.3*v['speed_mae']
            if score>best:
                best=score
                save_pt(folder/(kind+'.pt'),dict(state={k:t.cpu() for k,t in net.state_dict().items()},model=kind,window=WIN,
                        mean=mean.cpu(),std=std.cpu(),modes=MODES,epoch=epoch+1,sim_only=True,hz=50))
                put(folder/(kind+'_validation.json'),v)
            log(kind,epoch+1,'val',v['macro_f1'],v['phase_mae_cycle'],v['speed_mae'])
        if test is not None:
            ck=torch.load(folder/(kind+'.pt'),map_location=dev,weights_only=True)
            net.load_state_dict(ck['state']);result=metrics(net,test)
            put(folder/(kind+'_test.json'),result)
            log(kind,'test',result)
    put(folder/'done.json',dict(device=dev,per_task_collected=count,labels=MODES,sim_only=True))
def main():
    for n in [60,500]:
        while not (DATA/'status.json').exists() or get(DATA/'status.json')['episodes_per_task']<n:
            check(90)
            if time.time()-(DATA/'status.json').stat().st_mtime>300:raise RuntimeError('collection stalled')
            time.sleep(10)
        check(60)
        dev='cuda' if torch.cuda.is_available() else 'cpu'
        if dev=='cuda':
            torch.cuda.set_per_process_memory_fraction(.36)
            torch.backends.cuda.matmul.allow_tf32=True
        try:fit(n,dev)
        except torch.cuda.OutOfMemoryError:
            log('retry CPU')
            fit(n,'cpu')
        torch.cuda.empty_cache()
    log('RECOGNITION FINISHED')
if __name__=='__main__':
    try:main()
    except InterruptedError as e:log('stopped',e)
