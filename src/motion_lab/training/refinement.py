"""Second pass for four tasks. Both the baseline and final test split remain read-only."""
import numpy as np
import torch
from .evaluate import FIXED, trial_inputs, rollout
from .tracking import Tracking

from .plan import REFINE_ORDER as ORDER
VERSION = 'v2'
EXTRA = 12

def validation_cases(cfg):
    # Each phase in this development split is disjoint from both original splits.
    used = set(FIXED) | {i for i,_,_ in trial_inputs(True,cfg['heldout_trials'],cfg['seed']+1701)}
    available = [i for i in range(100) if i not in used]
    rng = np.random.default_rng(cfg['seed']+703)
    phases = [int(rng.choice(group)) for group in np.array_split(available,EXTRA)]
    return [(i, float(rng.uniform(-.014,.014)), float(rng.uniform(-.04,.04))) for i in phases]

DESCENTS=('stair_descent','downhill')

def stability_stats(rows):
    # A contact with the lower platform is not proof of balance after landing.
    covered=[r for r in rows if not r['checks']['missing_surfaces']]
    return dict(trials=len(rows),all_surfaces=len(covered),
                complete=sum(int(r['success']) for r in rows),
                incomplete_after_coverage=sum(int(not r['success']) for r in covered),
                off_track=sum(r['outcome']=='off_track' for r in rows),
                fall=sum(r['outcome']=='fall' for r in rows))

def extend(scene, actor, cfg, report, interrupt=None):
    task=Tracking(scene,actor,'cpu')
    rows=[]
    for case in validation_cases(cfg):
        if interrupt and interrupt():raise InterruptedError('validation interrupted')
        rows.append(rollout(task,*case)[0])
    n=sum(int(r['success']) for r in rows)
    allrows=report['episodes']+rows
    avg=float(np.mean([r['progress']-.35*r['path_rmse_m']-.15*r['final_error_m'] for r in allrows]))
    clean=sum(not r['checks'].get('hit_bar',False) and r['progress']>.85 for r in allrows)
    rank=[int(report['passed']),int(report['episodes'][0]['success']),report['successes']+n,clean,round(avg,6)]
    report.update(extra_successes=n,extra_trials=EXTRA,extra_episodes=rows,selection_rank=rank,
                  robust=bool(report['successes']==report['trials'] and n>=11))
    if scene.key in DESCENTS:report['stability']=stability_stats(allrows)
    return report

class RefinedTracking(Tracking):
    """Training-only terms. CPU scoring, observations, contacts and dynamics are unchanged."""
    def __init__(self,scene,actor,device):
        super().__init__(scene,actor,device)
        key=scene.key
        if key in DESCENTS:
            # Time of the planned transition to the lower platform (100 Hz).
            self.landing=int(np.flatnonzero(-scene.q[:,1]>=scene.ground[-1,0])[0])
            ramp=torch.arange(scene.last+1,device=device)-self.landing
            self.settle=((ramp+65)/75.).clamp(0,1)
        if key=='obstacle':
            # Use both toe capsules of both feet; the toe sites alone miss the tips.
            ids=[scene.m.geom(f'bofoot_col{j}_{side}').id for side in ('r','l') for j in (1,2)]
            if not np.all(scene.m.geom_type[ids]==3):
                raise ValueError('Unexpected foot geometry')
            self.toes=torch.tensor(ids,dtype=torch.long,device=device)
            sizes=torch.as_tensor(scene.m.geom_size[ids],dtype=torch.float32,device=device)
            self.radius=sizes[:,0]
            self.offset=sizes[:,1,None]*torch.linspace(-1.,1.,5,device=device)
            # The trailing right foot plants before the hurdle, then swings over it.
            a,b,h=scene.bar
            right=-scene.feet[:,1,1]
            crossing=np.flatnonzero(right>=a)[0]
            self.crossing=int(crossing)
            self.toe_height=self.feet[:,1,2]+.029*torch.exp(-((torch.arange(scene.last+1,device=device)-(self.crossing-8))/11.)**2)

    def clearance(self,s):
        # Capsule-axis samples vs the obstacle cross section. Exact collision tests
        # for the whole body remain in the 1 ms CPU evaluation.
        a,b,h=self.scene.bar
        pos=s.geom_xpos.index_select(1,self.toes)
        axis=s.geom_xmat.index_select(1,self.toes)[...,:,2]
        forward=-pos[:,:,1,None]-axis[:,:,1,None]*self.offset
        z=pos[:,:,2,None]+axis[:,:,2,None]*self.offset
        dy=(torch.abs(forward-(a+b)*.5)-(b-a)*.5).clamp_min(0)
        dz=(z-h).clamp_min(0)
        dist=(dy.square()+dz.square()).amin(2).sqrt()-self.radius
        return dist.amin(1)

    def reward(self,s,i,oldfeet,prev):
        r,done,reach=super().reward(s,i,oldfeet,prev)
        key=self.scene.key
        delta=s.qpos[:,:3]-self.q[i,:3]
        dx,dy,dz=delta.unbind(-1)
        vel=s.qvel[:,:3]-self.v[i,:3]
        def cost(error,scale):
            x=(error/scale).square()
            return x/(1+x)
        if key=='obstacle':
            gap=self.clearance(s)
            # The large penalty starts before impact and tapers out beyond 35 mm.
            r-=2.8*((.035-gap)/.035).clamp(0.,1.)+2.4*(gap<.002).float()
            toe=self.actual_feet(s)[:,1]
            # Reward earlier lift and reduce forward drift before leaving the ground.
            phase=i-self.crossing
            early=((phase>=-21)&(phase<=1)).float()
            plant=((phase>=-120)&(phase<=-18)).float()
            low=(self.toe_height[i]-toe[:,2]).clamp_min(0)
            ahead=(self.feet[i,1,1]-toe[:,1]+.012).clamp_min(0)
            r-=early*(1.3*cost(low,.024)+1.0*cost(ahead,.021))+.32*plant*cost(ahead,.022)
        elif key=='stair_descent':
            # A late placement can leave the stance foot on the previous tread.
            feet=self.actual_feet(s)-self.feet[i]
            stance=self.flags[i].repeat_interleave(2,dim=1)
            drift=cost(feet[:,:,1],.065)+.65*cost(feet[:,:,2],.039)
            r-=.58*cost(dy,.085)+.29*cost(dx,.078)+.30*cost(vel[:,1],.26)
            r-=.30*(drift*(.5+.5*stance)).mean(1)
        elif key=='downhill':
            r-=.78*cost(dx,.08)+.30*cost(vel[:,0],.21)+.26*cost(dy,.11)
        elif key=='variable_speed':
            r-=.48*cost(dx,.09)+.47*cost(dy,.10)+.42*cost(vel[:,1],.16)
            r-=.43*(i>self.scene.last-120).float()*cost(dy,.066)
        if key in DESCENTS:
            # Penalize divergence before it becomes unrecoverable, relative to the
            # moving gait so normal lateral sway and forward pace stay intact.
            lateral=dx+.22*vel[:,0]
            longitudinal=dy+.22*vel[:,1]
            land=self.settle[i]
            r-=((.18 if key=='stair_descent' else .39)+.16*land)*cost(lateral,.095)
            r-=((.16 if key=='stair_descent' else .07)+.27*land)*cost(longitudinal,.105)
            r-=land*(.18*cost(dz,.055)+.12*cost(vel[:,2],.20))
        valid=r.isfinite()
        return torch.where(valid,r,torch.full_like(r,-2.)),done|~valid,reach&valid
