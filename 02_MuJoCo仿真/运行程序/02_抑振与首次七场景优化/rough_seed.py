from shared import *
from stop_guard import CalibratedGuard,CALIBRATION
from calibrate_followup import rapid_tests
from evaluation_fix import stable_measure
def run():
    deadline=time.time()+500
    while not (CALIBRATION.parent/'calibration_done.json').exists():
        check(125)
        if time.time()>deadline:raise RuntimeError('calibration incomplete')
        time.sleep(10)
    key='rough_terrain'
    src=BATCH/key/'candidate.pt'
    env=build_env(key)
    s=CalibratedGuard(1,'cpu')
    dest=CALIBRATION.parent/'diagnostic_rough'
    dest.mkdir(exist_ok=True)
    best=None
    for scale in [.72,.56]:
        m=actor(src)
        with torch.no_grad():
            m.net[-1].weight.mul_(scale);m.net[-1].bias.mul_(scale)
        stress=rapid_tests(m,s,119)
        val={k:stable_measure(env,m,s,'val',k=='delay')['results'] for k in ['clean','delay']}
        n=sum(r['passed'] for r in stress);tail=sum(r['tail_settled'] for r in stress)
        report=dict(scale=scale,passing=n,tail=tail,validation=val,maximum_peak=max(r['extra_peak_rad'] for r in stress))
        rank=[int(n==42),tail,*metric(val),n,-report['maximum_peak']]
        log('ROUGH FALLBACK',scale,'passed',n,'peak',report['maximum_peak'],rank)
        put(dest/f'scale_{scale:.2f}.json',report)
        if best is None or rank>best:
            best=rank
            record(dest/'candidate.pt',m,key,0,0,'conservative stop calibration')
            put(dest/'selection.json',report)
        if n==42 and tail==42 and min(x['gait_ok'] for x in val.values())>=7:break
if __name__=='__main__':run()
