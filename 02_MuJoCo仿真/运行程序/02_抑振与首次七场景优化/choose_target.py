from shared import *
from evaluation_fix import stable_measure,run_case
from calibrate_followup import rapid_tests
from stop_guard import CalibratedGuard,CALIBRATION
from walk import validation_both
import walk
walk.measure=stable_measure
DIR=CALIBRATION.parent
def recover_uphill():
    out=DIR/'targeted/uphill/finished.json'
    if out.exists():return
    for worlds,shift in [(1024,29),(1024,931),(512,1901),(256,667)]:
        check(1000)
        log('UPHILL RECOVERY',worlds,shift)
        code=subprocess.run([sys.executable,'-B','-u','-X','utf8','targeted.py','uphill',str(worlds),'56',str(shift)],cwd=ROOT).returncode
        if code==0 and out.exists():
            log('UPHILL RECOVERED',worlds,shift)
            return
    log('UPHILL CPU VERIFIED CANDIDATES ONLY')
def choose():
    recover_uphill()
    chosen={}
    for key in ['uphill','rough_terrain']:
        base=BATCH/key/'candidate.pt'
        previous=teacher(key)
        new=DIR/'targeted'/key/'candidate.pt'
        env=build_env(key)
        g=CalibratedGuard(1,'cpu')
        best=None
        options=[('prior',previous),('initial',base)]
        if key=='rough_terrain':
            options.append(('conservative_seed',DIR/'diagnostic_rough'/'candidate.pt'))
        options.append(('targeted',new))
        latest=new.parent/'latest.pt'
        if latest.exists():options.append(('targeted_latest',latest))
        diagnostic=get(DIR/'uphill_before.json')
        known=[r for r in diagnostic['cases'] if r['assisted'].get('outcome')=='numerical_instability']
        for name,src in options:
            if not src.exists():continue
            ac=actor(src)
            start=DIR/'selection'/key/name
            v=validation_both(env,ac,g,start)
            stop=rapid_tests(ac,g,119)+rapid_tests(ac,g,1517)
            unstable=sum(o['numerical_instability'] for o in v.values())
            clean=sum(r['passed'] for r in stop)
            stable=sum(r['tail_settled'] for r in stop)
            overshoot=max(r['extra_peak_rad'] for r in stop)
            # The reported divergent uphill case is now a regression case. The fresh split stays held out.
            replay=[run_case(env,r['case'],g,ac,r['zero']) for r in known] if key=='uphill' else []
            replay_ok=sum(t['paired'] is not None and t['paired']['tracking_ok'] for t in replay)
            rank=[int(unstable==0),-unstable,replay_ok,int(stable==len(stop)),int(clean==len(stop)),*metric(v),clean,round(-overshoot,6)]
            put(start/'selection.json',dict(source=str(src),rank=rank,stop=stop,walk=v,known_regressions=replay))
            log('TARGET',key,name,rank)
            if best is None or rank>best[0]:best=(rank,src,name)
            if name==('targeted_latest' if latest.exists() else 'targeted' if new.exists() else 'initial') and best is not None:
                r=best[0]
                if (key=='rough_terrain' and not r[4]) or (key=='uphill' and (r[2]<len(known) or not r[0])):
                    nominal=actor(best[1])
                    for scale in [.88,.72,.56,.43]:
                        conservative=deepcopy(nominal)
                        with torch.no_grad():
                            conservative.net[-1].weight.mul_(scale)
                            conservative.net[-1].bias.mul_(scale)
                        f=DIR/'targeted'/key/f'conservative_{scale:.2f}.pt'
                        f.parent.mkdir(exist_ok=True,parents=True)
                        record(f,conservative,key,0,0,'simulated output scaling')
                        options.append((f.stem,f))
        rank,src,name=best
        ac=actor(src)
        stop=rapid_tests(ac,g,59187)
        a=stable_measure(env,ac,g,'test')
        b=stable_measure(env,ac,g,'fresh')
        chosen[key]=dict(path=str(src),name=name,rank=rank,heldout=a['results'],extra=b['results'],
            transitions=sum(r['passed'] for r in stop),transition_trials=len(stop),settled=sum(r['tail_settled'] for r in stop),
            worst_overshoot_rad=max(r['extra_peak_rad'] for r in stop))
        put(DIR/(key+'_verified.json'),dict(heldout=a,fresh=b,transitions=stop))
        put(DIR/'teachers.json',chosen)
        log('TARGET RECHECK',key,chosen[key])
if __name__=='__main__':choose()
