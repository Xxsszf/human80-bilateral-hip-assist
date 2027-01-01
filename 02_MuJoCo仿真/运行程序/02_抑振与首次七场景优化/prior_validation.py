"""Prepare old-policy validation while the new policy trains on the GPU."""
from shared import *
from hashlib import sha256
def run():
    baseline={}
    paths={}
    g=OldInput(1,'cpu',500)
    root=ROOT/'ranking/prior_validation'
    root.mkdir(exist_ok=True,parents=True)
    for key in ORDER:
        check(160)
        path=teacher(key) if key=='rough_terrain' else PREV
        paths[key]=sha256(path.read_bytes()).hexdigest()
        baseline[key]=validation_both(build_env(key),actor(path),g,root/key)
    n,gain=aggregate_validation(baseline)
    put(root/'aggregate.json',dict(gait=n,mean_reduction_pct=gain))
    put(root/'ready.json',dict(results=baseline,sha256=paths))
    log('PRIOR VALIDATION COMPLETE',n,gain)
if __name__=='__main__':run()
