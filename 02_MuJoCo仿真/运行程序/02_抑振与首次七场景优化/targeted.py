"""Follow-up GPU optimizer for the two motion-specific failure modes."""
from shared import *
import walk
from evaluation_fix import stable_measure
from stop_guard import CalibratedGuard,CALIBRATION
from runtime import refine,paired_precise,stress
from pathlib import Path
walk.measure=stable_measure
FOLLOW=CALIBRATION.parent
EXTRA=FOLLOW/'targeted'
EXTRA.mkdir(exist_ok=True)
def validate_policy(env,model,sensor,destination):
    values=walk.validation_both(env,model,sensor,destination)
    return values
def safer_rank(value):
    failures=sum(v['numerical_instability'] for v in value.values())
    return [int(failures==0),-failures,*metric(value)]
def launch(key,worlds,iterations,seed_shift='0'):
    if int(seed_shift):
        init_default=refine.init
        refine.init=lambda seed:init_default(seed+int(seed_shift))
    refine.Guard=CalibratedGuard
    paired_precise.Guard=CalibratedGuard
    refine.BATCH=EXTRA
    seed=FOLLOW/'diagnostic_rough'/'candidate.pt'
    refine.plan=lambda key: seed if key=='rough_terrain' and seed.exists() else BATCH/key/'candidate.pt'
    refine.metric=safer_rank
    refine.validation_both=validate_policy
    if key=='rough_terrain':
        # Retain a little more inertia margin without turning off active mobility.
        original=refine.Learner.__init__
        def quieter(self,*args,**kwargs):
            original(self,*args,**kwargs)
            self.noise=.075
        refine.Learner.__init__=quieter
    with exclusive():
        refine.train(key,int(worlds),int(iterations))
if __name__=='__main__':launch(*sys.argv[1:])
