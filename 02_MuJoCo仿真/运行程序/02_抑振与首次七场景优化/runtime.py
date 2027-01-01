"""Simulation-only runtime for the third revision. Use the same observer in training and all tests."""
from release import FastGuard
import stress,transitions,coast,refine,paired_precise
for module in [stress,transitions,coast,refine,paired_precise]:
    module.Guard=FastGuard
from refine import *
from walk import ORDER,measure,full,validation_both
Guard=FastGuard
def regression(policy,label,seed=1130,n=36):
    pulse=stress.suite(policy,label,n,seed)
    off=transitions.switches(policy,label,seed=seed+182)
    inertia=coast.coasts(policy,label,seed=seed+182)
    s=dict(passive=pulse['legacy_pass']+pulse['extra_pass'],n=pulse['total'],
        switch=off['passed'],coast=inertia['passed'],settled=off['tail_settled']+inertia['tail_settled'],
        latest=max(off['latest_output'],inertia['latest_output']))
    put(ROOT/label/'regression.json',s)
    log('STABILITY',label,s)
    return s
if __name__=='__main__':
    if sys.argv[1]=='test':
        m=actor()
        coast.coasts(m,'fast',seed=853)
        transitions.switches(m,'fast',seed=853)
        stress.suite(m,'fast',36)
        transitions.active_motion(m,'fast')
        g=FastGuard(1,'cpu')
        for k in ORDER:
            v=validation_both(build_env(k),m,g,ROOT/'fast'/k)
            put(ROOT/'fast'/k/'score.json',dict(results=v,rank=metric(v)))
    elif sys.argv[1]=='train':
        with exclusive():train(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    else:raise ValueError('mode')
