"""Evaluate available frozen checkpoints while the second GPU pass continues."""
from shared import *
def main():
    install_calibrated_observer()
    check(400)
    old=get(ROOT/'ranking/prior_validation/aggregate.json')
    g=Guard(1,'cpu')
    best=None
    for name,path in [('distilled',POOL/'distilled.pt'),('cycle_0_6',POOL/'cycle_0_6.pt'),('old_with_guard',PREV)]:
        check(280)
        d=score_shared(name,path,g,old['gait'],old['mean_reduction_pct'])
        log('PREVIEW',name,d['stable'],d['gait'],round(d['mean_reduction_pct'],3),
            'base',old['gait'],round(old['mean_reduction_pct'],3),d['stability'])
        if best is None or d['rank']>best['rank']:best=d
    put(ROOT/'ranking'/'preview.json',best)
if __name__=='__main__':main()
