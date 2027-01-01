"""Frozen-exoskeleton zero-torque muscle-policy adaptation. No motor commands."""
from mounted import *
import subprocess
from training.learner import Learner
from training.plan import all_profiles,exclusive
from training.evaluate import rollout
from copy import deepcopy
OUT=RUN/'zero_adapt'
class Settle(Tracking):
    def reward(self,s,i,old,prev):
        r,done,reach=super().reward(s,i,old,prev)
        dv=s.qvel[:,:2]-self.v[i,:2]
        error=s.qpos[:,:2]-self.q[i,:2]+.2*dv
        cost=error.square()/(error.square()+.009)
        r-=.25*cost[:,0]+(.32+.55*(i>self.scene.last-175).float())*cost[:,1]
        return torch.nan_to_num(r,nan=-2.),done,reach
def measure(sc,actor,split):
    with torch.no_grad():
        task=Tracking(sc,actor,'cpu')
        rng=np.random.default_rng(3232 if split=='val' else 7781)
        cases=[(0,0.,0.)]+[(i,float(rng.uniform(-.012,.012)),float(rng.uniform(-.035,.035)))
                         for i in ([11,23,39,54,71,85,96] if split=='val' else range(1,94,3))]
        rows=[]
        for case in cases:
            check(4)
            rows.append(rollout(task,*case)[0])
        score=[int(rows[0]['success']),sum(int(r['success']) for r in rows),
               float(np.mean([r['progress']-.4*r['path_rmse_m']-.2*r['final_error_m'] for r in rows]))]
        return dict(split=split,rank=score,rows=rows)
def one(key,n):
    check(120)
    torch.manual_seed(616)
    out=OUT/key;out.mkdir(parents=True,exist_ok=True)
    e=Episode(key)
    sc=e.sc;actor=e.tr.actor
    before=measure(sc,actor,'val')
    put(out/'before.json',before)
    log(key,'baseline',before['rank'])
    if before['rank'][1]==8:
        put(out/'result.json',dict(status='baseline_passed',rank=before['rank']))
        return
    prof=all_profiles()[key]
    assert any(x['envs']==n and x.get('usable') for x in prof['measurements'])
    init=torch.load(e.path.parent/'latest.pt',weights_only=True,map_location='cpu')
    assert init['reference']==sc.fingerprint and init['task']==key and init['update']==get(e.path.parent/'best.json')['update']
    torch.cuda.set_device(0)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_float32_matmul_precision('high')
    agent=Learner(sc,actor,prof,n,init,refine=True)
    agent.task=Settle(sc,agent.actor,'cuda')
    agent.bounded_stream=True
    best=before['rank'];streak=0;best_it=None
    limit=min(END-100,time.time()+1200)
    for j in range(1,661):
        check(80)
        m=agent.iteration()
        if m['free_mib']<800:raise RuntimeError('GPU headroom')
        if j==1 or j%25==0:
            log('ADAPT',key,j,m)
            save_pt(out/'latest.pt',dict(task=key,mounted=True,checkpoint_type='human_80_muscles',**agent.state()))
        if j%75==0 or j==660 or time.time()>=limit:
            ac=deepcopy(agent.actor).cpu().eval()
            r=measure(sc,ac,'val')
            put(out/f'val_{j}.json',r)
            log(key,'selection',j,r['rank'])
            if r['rank']>best:
                best=r['rank'];best_it=j
                save_pt(out/'candidate.pt',dict(actor=ac.state_dict(),task=key,mounted=True,checkpoint_type='human_80_muscles',updates=j))
            streak=streak+1 if r['rank'][1]==8 else 0
            if streak>=2 or time.time()>=limit:break
    if best_it:
        ac=Actor(sc)
        ac.load_state_dict(torch.load(out/'candidate.pt',weights_only=True,map_location='cpu')['actor'])
        ac.eval()
        result=measure(sc,ac,'test')
        put(out/'test.json',result)
        log('ADAPT FINAL',key,result['rank'])
    put(out/'result.json',dict(status='finished',selection_rank=best,updated=best_it,simulation_only=True))
def main():
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)==3:
        with exclusive():one(sys.argv[1],int(sys.argv[2]))
        return
    start=time.time()
    while not (RUN/'recognition/60/done.json').exists():
        check(300)
        if time.time()-start>1200:raise RuntimeError('pilot recognition not complete')
        time.sleep(8)
    for key in ('uphill','rough_terrain'):
        for n in (2048,1024):
            check(120)
            raw=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            free,temp,util=map(float,raw.strip().split(','))
            if free<3000 or temp>80 or util>80 or psutil.virtual_memory().available<1350*1048576:
                log('waiting for resources',raw);time.sleep(35);continue
            r=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),key,str(n)])
            log(key,n,'exit',r.returncode)
            if r.returncode==0:break
            time.sleep(20)
    log('ADAPT QUEUE END')
if __name__=='__main__':
    try:main()
    except InterruptedError as e:log('stop',e)
