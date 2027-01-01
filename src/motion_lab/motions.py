from model import *
names=['variable_speed','backward','start_stop','stair_descent','uphill','downhill','rough_terrain','obstacle']
titles=['变速行走','倒退行走','起步与停止','下楼梯','上坡','下坡','崎岖地面行走','跨越障碍物']
def smooth(x):
    v=min(1,max(0,x))
    return v*v*(3-2*v)
def rx(x):
    s,c=math.sin(x),math.cos(x)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def plan(k):
    heights=None
    step=.34
    periods=[.66]*11
    spans=[step]*10
    holds={}
    ground=[[-12,15,0,0,0]]
    if k==0:
        spans=[.29]*3+[.355]*3+[.41]*5+[.33]*2+[.28]*2
        periods=[.78]*3+[.62]*3+[.48]*5+[.61]*2+[.77]*3
    if k==1:
        spans=[-.29]*10
    if k==2:
        spans=[.30,.34,.37,.37,.32,.27,0,.27,.35,.37,.33,.29]
        periods=[.69,.62,.6,.6,.64,.69,.62,.67,.64,.62,.62,.65,.69]
        holds={7:1.55}
    if k==3:
        spans=[.30]*10
        periods=[.71]*11
        ground=[[-12,.75,.5,.5,1]]+[[.75+.3*i,1.05+.3*i,.4-.1*i,.4-.1*i,1] for i in range(4)]+[[1.95,15,0,0,1]]
    if k in [4,5]:
        spans=[.34]*13
        periods=[.64]*14
        h=2.72*np.tan(np.deg2rad(7))
        a,b=(0,h) if k==4 else (h,0)
        ground=[[-12,.85,a,a,0],[.85,3.57,a,b,2],[3.57,15,b,b,0]]
    if k==6:
        spans=[.34]*12
        periods=[.68]*13
        levels=[0,0,.024,.007,.035,.053,.024,.042,.016,.036,.018,0,0]
        ground=[[-12 if i==0 else (i-.5)*.34,15 if i==12 else (i+.5)*.34,h,h,3] for i,h in enumerate(levels)]
    if k==7:
        spans=[.34]*4+[.46]+[.34]*5
        periods=[.64]*11
        periods[4:6]=[.88,.85]
    centers=np.r_[0,np.cumsum(spans),sum(spans)]
    times=np.r_[.74,np.cumsum(periods)+.74]
    for i,v in holds.items():times[i:]+=v
    contacts=[]
    for x in centers:
        for a,b,z,y,typ in ground:
            if a<=x<b:
                contacts.append((x,z+(x-a)*(y-z)/(b-a),-math.atan2(y-z,b-a)))
                break
    if k==7:ground.append([1.55,1.63,0.08,0.08,4])
    return contacts,periods,times,ground
def boxes(g):
    result=[]
    for i,(a,b,z,y,typ) in enumerate(g):
        pitch=-math.atan2(y-z,b-a)
        half=.05 if typ==4 else .42
        result.append([0,-.5*(a+b)+half*math.sin(pitch),.5*(z+y)-half*math.cos(pitch),
                       .56 if typ==4 else 1.08 if typ else 6,math.hypot(b-a,y-z)/2,half,pitch,typ])
    return np.array(result)
def terrain(g):
    return ''.join(f'<geom name="surface{i}" type="box" pos="{x} {y} {z}" size="{w} {l} {h}" euler="{p} 0 0"/>' for i,(x,y,z,w,l,h,p,typ) in enumerate(boxes(g)))
def create(k,fps=50,output=None):
    steps,periods,times,g=plan(k)
    m=build(terrain(g))
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    sole=[]
    for ii in range(m.ngeom):
        if 'foot_col' in m.geom(ii).name and m.geom(ii).name.endswith('_r') and m.geom_type[ii]==mj.mjtGeom.mjGEOM_CAPSULE:
            for sign in (-1,1):
                shift=d.geom_xpos[ii]+sign*d.geom_xmat[ii].reshape(3,3)[:,2]*m.geom_size[ii,1]-d.body('calcn_r').xpos
                vec=np.array([0,.127,.01988])+rx(-.01295)@np.array([[0,0,-1],[-1,0,0],[0,1,0]])@d.body('calcn_r').xmat.reshape(3,3).T@shift
                sole.append((vec[1],vec[2],m.geom_size[ii,0]))
    def toe(t):
        return max(0,max(rad-dy*math.sin(t)-dz*math.cos(t)+1.e-5 for dy,dz,rad in sole))
    track=np.arange(0,times[-1]+.82,1/fps)
    # Per-foot support, forward progression and lateral weight shift.
    frames=[]
    for t in track:
        i=max(0,min(len(periods)-1,np.searchsorted(times,t,side='right')-1))
        u=min(1,max(0,(t-times[i])/periods[i]))
        a=steps[max(0,i-1)]
        b=steps[i+1]
        x,z,p=steps[i]
        f0=(a[0]+x)/2
        f1=(b[0]+x)/2
        f=f0+(f1-f0)*u
        if i==0 or i==7 and k==2:f=f0+(f1-f0)*u*u*(2-u)
        if i==len(periods)-1 or (k==2 and i==6):f=f0+(f1-f0)*u*(1+u-u*u)
        side=(-1 if i%2==0 else 1)*.048*math.sin(math.pi*u)
        if i==0 and t<times[0]:side=-.029*smooth((t-times[0]+.44)/.36)
        if i==0:side-=.029*(1-smooth(u/.28))*smooth((t-times[0]+.44)/.36)
        v=max(0,min(1,(u-.06)/.86))
        dz=b[1]-a[1]
        peak=.065 if k!=1 else .056
        if k==7 and i in [4,5]:peak=.198
        if k in [3,6]:peak=.085
        h=max(a[1],b[1])+peak
        left=.44
        right=.56
        if k==7 and i==4:right=.81
        if k==7 and i==5:left=.31
        if k==3: right=.69
        if k==6:left=.32;right=.68
        if k==4:left=.34
        height=a[1]+(h-a[1])*smooth(v/left)+(b[1]-h)*smooth((v-right)/(1-right))
        stride=smooth((v-.075)/.85)
        xf=a[0]+(b[0]-a[0])*stride
        angle=a[2]+(b[2]-a[2])*stride
        # Plantar flexion in early swing, followed by heel-first approach.
        pitch=(.31 if k!=1 else .14)*smooth(v/.33)*smooth((.79-v)/.34)
        if k==3:pitch=.39*smooth(v/.31)*smooth((.88-v)/.42)
        if k==6:pitch=.35*smooth(v/.28)*smooth((.79-v)/.34)
        if k==4:pitch=(.405 if 4<=i<=11 else .31)*smooth(v/.31)*smooth((.79-v)/.34)
        if k==7 and i in [4,5]:pitch=(.61 if i==5 else .42)*smooth(v/.23)*smooth((.82-v)/.35)
        roll=.43*smooth((u-.57)/.33) if k==3 and 2<=i<=6 else 0

        if k==3 and 3<=i<=7:
            keep=1-smooth(v/.45)
            pitch+=.43*keep
            height+=toe(.43*keep)+.003*math.sin(math.pi*min(1,v/.35))**2
        if k in (4,7):
            low,high,gain=(3,10,.16) if k==4 else (4,4,.11)
            if low<=i<=high:roll=gain*smooth((u-.74)/.24)
            if low<i<=high+1:
                keep=1-smooth(v/.38)
                pitch+=gain*keep
                height+=toe(gain*keep)/math.cos(a[2])
        feet=[(x,z+toe(roll)/math.cos(p),p+roll,True),(xf,height,angle+pitch,v==0 or v==1)]
        if i%2:feet.reverse()
        frames.append((f,side,feet))
    y=gaussian_filter1d([v[0] for v in frames],fps*.077)
    lateral=gaussian_filter1d([v[1] for v in frames],fps*.063)
    fixed=np.array([[0,0,-1],[-1,0,0],[0,1,0]])
    eq=m.eq_type==mj.mjtEq.mjEQ_JOINT
    dst=m.jnt_qposadr[m.eq_obj1id[eq]]
    src=m.jnt_qposadr[m.eq_obj2id[eq]]
    coef=m.eq_data[eq,:5].T
    aims=[]
    for n,(_,_,feet) in enumerate(frames):
        these=[]
        for j,(f,z,p,st) in enumerate(feet):
            A=rx(p)
            goal=np.array([(.066 if j else -.066),-f,z])+A@np.array([0,.127,.01988])
            these.append((goal,A@rx(-.01295)@fixed))
        aims.append(these)
    limits=[]
    for n,targets in enumerate(aims):
        vals=[]
        for goal,R in targets:
            ankle=goal+R@np.array([.04877,.04195,-.00792])
            vals.append(.871+ankle[2]-.69*(y[n]+ankle[1]-.041)**2)
        limits.append(min(vals))
    pelvis=np.minimum(gaussian_filter1d(limits,fps*.082),np.array(limits)+.002)
    Q=[]; errors=[]; pen=[]; contacts=[]
    for n,(f,z) in enumerate(zip(y,pelvis)):
        d.qpos[:3]=[lateral[n],-f-(.002 if k==4 else .015),z]
        lean=.093 if k==4 else .052 if k in [1,3,5] else .088
        d.qpos[3:7]=(Rotation.from_rotvec([lean,0,0])*Rotation.from_euler('z',-np.pi/2)).as_quat()[[3,0,1,2]]
        for j,(goal,R) in enumerate(aims[n]):
            idx=np.array([7,8,9,12,15,16])+14*j
            foot=d.body('calcn_'+'rl'[j])
            def fun(q):
                d.qpos[idx]=q
                a=d.qpos[src]
                d.qpos[dst]=coef[0]+a*(coef[1]+a*(coef[2]+a*(coef[3]+a*coef[4])))
                d.qpos[[13,27]]=np.minimum(d.qpos[[13,27]],.0335354)
                mj.mj_kinematics(m,d)
                A=foot.xmat.reshape(3,3)@R.T
                return np.array([*(foot.xpos-goal),A[2,1],A[0,2],A[1,0]])
            sol=root(fun,[.48,0,0,.76,.23,0])
            errors.append(abs(fun(sol.x)).max())
        Q.append(d.qpos.copy())
        mj.mj_fwdPosition(m,d)
        contacts.append([s[3] for s in frames[n][2]])
        for c in d.contact:
            if min(c.geom)<len(g) and c.dist<-.0001:
                pen.append((round(float(c.dist*1000),2),n,m.geom(max(c.geom)).name,min(c.geom)))
    Q=np.array(Q)
    flags=[]
    for i in range(1,m.njnt):
        q=Q[:,m.jnt_qposadr[i]]
        lo,hi=m.jnt_range[i]
        if q.min()<lo-.0001 or q.max()>hi+.0001:flags.append((m.joint(i).name,round(float(q.min()),3),round(float(q.max()),3),int(q.argmax())))
    print(k,len(track),'err',round(max(errors),5),np.argmax(errors)//2,'pen',sorted(pen)[:1],flags[:6],flush=True)
    if output:
        v=np.empty((len(Q),m.nv))
        for i in range(len(Q)):mj.mj_differentiatePos(m,v[i],2/fps,Q[max(0,i-1)],Q[min(len(Q)-1,i+1)])
        output.mkdir(parents=True,exist_ok=True)
        np.savez(output/'reference.npz',qpos=Q,qvel=v,contacts=contacts,time=track,fps=fps,ground=g,boxes=boxes(g))
    return Q
if __name__=='__main__':
    for k in range(8):create(k,int(sys.argv[1]),here/names[k] if int(sys.argv[1])>=50 else None)






