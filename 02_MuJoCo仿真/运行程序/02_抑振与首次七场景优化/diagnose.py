from learn import *
def stats(x,n):
    d=abs(x[:n]-x[n:])
    a=d.amax(1)
    return round(float(a.max()),8),int((a>1e-4).sum()),int(a.argmax()),int(d[a.argmax()].argmax())
@torch.no_grad()
def main():
    key='stair_descent'
    init(7103+TASKS.index(key))
    torch.set_float32_matmul_precision('highest')
    e=build_env(key)
    n=2048
    env=Paired(e,n,500)
    s=env.s
    log('option',e.m.opt.iterations,e.m.opt.tolerance)
    log('initial',stats(s.qpos,n),stats(s.qvel,n),stats(s.actuator_force,n))
    for j in range(4):
        check(50)
        before=env.index.clone()
        env.step(torch.zeros_like(env.tau))
        d=(s.qpos[:n]-s.qpos[n:]).abs().amax(1)
        ix=d.argmax()
        log('diagnose',j,stats(s.qpos,n),stats(s.qvel,n),stats(s.ctrl,n),'phase',int(before[ix]),'q0',s.qpos[ix,:3].tolist(),'phases exceeding',before[d>1e-4][:15].tolist())
if __name__=='__main__':
    with exclusive():main()
