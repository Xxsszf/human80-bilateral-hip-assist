from context_hip import *
from sim_real_phase_runtime import SensorGaitTracking
import mujoco as mj
from training.tracking import Scene,Tracking,Actor,MARKERS
from training.evaluate import cpu_state,Contacts,assess
from motions import terrain
from model import xmlfile,lib
from functools import lru_cache
TASKS=('start_stop','variable_speed','uphill','downhill','stair_descent','backward','rough_terrain')
@lru_cache(maxsize=1)
def mounted():
    return SensorGaitTracking().model

def with_exo(sc):
    # Recompile motion-lab terrain with the rigid attached bodies of the mounted model.
    src=mounted()
    orig=sc.m
    objects=terrain(sc.ground)
    s=xmlfile.read_text(encoding='utf8')
    s=s.replace('../myo_sim/torso/', (lib/'legacy/torso').as_posix()+'/').replace('../myo_sim/',lib.as_posix()+'/')
    s='\n'.join(x for x in s.splitlines() if 'myosuite_scene.xml' not in x and 'name="terrain"' not in x)
    s=s.replace('<compiler meshdir=', '<option timestep="0.001"/><size memory="6M"/><compiler meshdir=').replace('<worldbody>','<worldbody>'+objects)
    s=s.replace('meshdir=\''+lib.as_posix()+'/',"meshdir='"+lib.as_posix()+'/')
    s=s.replace('<include file="'+(lib/'legacy/torso/assets/myotorso_rigid_chain.xml').as_posix()+'"/>','<frame euler="0 0 1.57"><include file="'+(lib/'legacy/torso/assets/myotorso_rigid_chain.xml').as_posix()+'"/></frame>')
    spec=mj.MjSpec.from_string(s,assets={'torso_lowpoly-v1.stl':(lib/'meshes/torso_lowpoly-v1.stl').read_bytes()})
    old={orig.body(i).name for i in range(orig.nbody)}
    add=[]
    for i in range(1,src.nbody):
        body=src.body(i)
        if body.name in old:continue
        assert body.jntnum[0]==0
        mask=(src.geom_bodyid==i)
        assert not np.any(src.geom_contype[mask]) and not np.any(src.geom_conaffinity[mask])
        par=src.body(int(body.parentid[0])).name
        b=spec.body(par).add_body(name=body.name,pos=body.pos,quat=body.quat,mass=float(body.mass[0]),
             ipos=body.ipos,iquat=body.iquat,inertia=body.inertia)
        b.explicitinertial=True
        add.append(body.name)
    site=src.site('exo_imu')
    spec.body(src.body(int(site.bodyid[0])).name).add_site(name='exo_imu',pos=site.pos,quat=site.quat,size=[.015,.015,.015])
    for n in ('exo_imu_accelerometer','exo_imu_gyro'):
        spec.add_sensor(name=n,type=int(src.sensor(n).type[0]),objtype=mj.mjtObj.mjOBJ_SITE,objname='exo_imu')
    m=spec.compile()
    assert len(add)==6 and np.isclose(m.body_mass.sum(),src.body_mass.sum())
    for kind,count in [('joint',m.njnt),('actuator',m.nu)]:
        for j in range(count):
            assert getattr(m,kind)(j).name==getattr(orig,kind)(j).name==getattr(src,kind)(j).name
    assert np.allclose(m.qpos0,orig.qpos0) and np.allclose(m.actuator_gainprm,orig.actuator_gainprm)
    assert m.nq==35 and m.nu==80 and m.nsensordata==10
    for n in add:
        for field in ('pos','quat','inertia','mass','ipos'):
            assert np.allclose(getattr(m.body(n),field),getattr(src.body(n),field))
    sc.m=m
    sc.sites=[m.site(n).id for n in MARKERS]
    return m

class Episode:
    def __init__(self,key):
        self.key=key
        sc=self.sc=Scene(key)
        actor=Actor(sc)
        self.path=LAB/key/('refined' if key in ('downhill','stair_descent') else 'run')/'best.pt'
        ck=torch.load(self.path,map_location='cpu',weights_only=True)
        assert ck['task']==key and ck['reference']==sc.fingerprint and ck['report']['passed']
        actor.load_state_dict(ck['actor'])
        self.m=m=with_exo(sc)
        self.tr=Tracking(sc,actor.eval(),'cpu')
        self.qa=[int(m.joint('hip_flexion_'+a).qposadr[0]) for a in ('r','l')]
        self.va=[int(m.joint('hip_flexion_'+a).dofadr[0]) for a in ('r','l')]
        assert self.qa==[7,21] and self.va==[6,20]
        self.ind=torch.arange(sc.last+1)
    def reset(self,case):
        start,x,v=case
        m=self.m
        d=self.d=mj.MjData(m)
        d.qpos[:]=self.sc.q[start];d.qpos[0]+=x
        d.qvel[:]=self.sc.v[start];d.qvel[1]+=v
        d.act[:]=d.ctrl[:]=.08
        mj.mj_forward(m,d)
        self.hits=Contacts(self.sc)
        self.hits.update(d,start)
        self.q=[d.qpos.copy()];self.v=[d.qvel.copy()]
        self.i=self.start=start
        self.end=None
        self.tau=np.zeros(2)
    def measure(self):
        d=self.d
        return np.concatenate([d.qpos[self.qa]-self.m.qpos0[self.qa],d.qvel[self.va],self.tau,d.sensordata[4:10]])
    @torch.inference_mode()
    def step(self,target):
        d=self.d;sc=self.sc
        assert np.isfinite(target).all() and np.abs(target).max()<=10.00001
        for _ in range(2):
            if self.i>=sc.last:break
            self.tau+=np.clip(target-self.tau,-.5,.5)
            d.qfrc_applied[:]=0;d.qfrc_applied[self.va]=self.tau
            obs=self.tr.obs(cpu_state(d),self.ind[self.i:self.i+1])
            d.ctrl[:]=self.tr.actor(obs)[0].clamp(0,1).numpy()
            mj.mj_step(self.m,d,10);mj.mj_forward(self.m,d)
            self.i+=1
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or any(w.number for w in d.warning):
                raise FloatingPointError('physics')
            self.hits.update(d,self.i)
            self.q.append(d.qpos.copy());self.v.append(d.qvel.copy())
            err=np.abs(d.qpos[:3]-sc.q[self.i,:3])
            angle=4*(1-float(d.qpos[3:7]@sc.q[self.i,3:7])**2)
            if err[2]>.27 or angle>.92:self.end='fall'
            elif err[0]>.32 or err[1]>.44:self.end='off_track'
            elif abs(d.qvel).max()>150:self.end='unstable'
            if self.end:break
        return self.end is not None or self.i>=sc.last
    def result(self):
        return assess(self.sc,self.start,np.asarray(self.q),np.asarray(self.v),self.d.site_xpos[self.sc.sites],self.hits,self.end)
    def collect(self,case):
        self.reset(case);x=[];y=[];index=[]
        while True:
            x.append(self.measure());index.append(self.i)
            y.append([*self.d.sensordata[:4],*self.d.qpos[:3],*self.d.qvel[:3],float(np.mean(self.d.act**2))])
            if self.step(np.zeros(2)):break
        return dict(x=np.asarray(x,'f'),privileged=np.asarray(y,'f'),index=np.asarray(index),case=np.asarray(case)),self.result()
