"""Pair calibration cases with active walking and stop transients before unified distillation."""
from shared import *
from stop_guard import make_guard,CALIBRATION
from evaluation_fix import stable_measure,run_case
TARGETS=('rough_terrain','uphill')
def config(eps=.05,offset=0.,taper=0.,rough=0.,uphill=0.):
    return dict(continuity_rad=eps,release_offset=offset,taper=taper,rough_attenuation=rough,uphill_attenuation=uphill)
def rapid_tests(policy,sensor,seed):
    source=list(ORDER)
    errors=[]
    for j,key in enumerate(source):
        x=np.load(rawref(key)/'standard.npz')['assisted'][:,:12].astype('f')
        for k,mode in enumerate(['settling','frozen','settling']):
            check(45)
            tick=int(len(x)*[.32,.48,.62][k])
            spec=SPEC[8].copy();spec['delay']=[.02,.04,.06][k]
            data=coast.coast(policy,sensor,spec,x[tick-48:tick],seed+j*3+k,mode)
            errors.append(dict(kind='coast',key=key,mode=mode,**data))
            row=transitions.switch(policy,sensor,spec,x[tick-48:tick],seed+j*3+k,mode)
            errors.append(dict(kind='switch',key=key,mode=mode,**row))
    return errors
def main():
    dest=CALIBRATION.parent
    dest.mkdir(exist_ok=True)
    envs={key:build_env(key) for key in TARGETS}
    candidates={key:actor(BATCH/key/'candidate.pt') for key in TARGETS}
    options=[
        config(),config(.035,-.60,1.05,.06,.08),config(.035,-1.35,1.25,.10,.13),
        config(.032,-1.85,1.7,.14,.19),config(.032,-2.4,1.6,.22,.25)]
    best=None;ranking=[]
    for ident,cfg in enumerate(options):
        check(120)
        gate=make_guard(cfg)
        observer=gate(1,'cpu')
        rough=rapid_tests(candidates['rough_terrain'],observer,119)
        uphill={}
        for key in TARGETS:
            for kind,noise in [('clean',False),('delay',True)]:
                e=envs[key]
                d=stable_measure(e,candidates[key],observer,noise=noise)
                uphill[key+'_'+kind]=d['results']
        ar=list(uphill.values())
        got=sum(v['gait_ok'] for v in ar)
        used=sum(v['active'] for v in ar)
        gain=-np.mean([v['mean_effort_change_pct'] or 0. for v in ar])
        settled=sum(v['tail_settled'] for v in rough)
        passed=sum(v['passed'] for v in rough)
        max_extra=max(v['extra_peak_rad'] for v in rough)
        rank=[int(settled==42),sum(v['std_success'] for v in ar),int(used>=28),int(passed==42),got,
              passed,round(gain-.5*max_extra,5)]
        trial=dict(id=ident,config=cfg,rank=rank,passing=passed,settled=settled,
            max_extra_peak_rad=max_extra,validation=uphill,transient=rough,mean_reduction_pct=gain)
        ranking.append(trial)
        put(dest/'calibration.json',ranking)
        log('CALIBRATION',ident,rank,'peak',max_extra,'active',used,'gain',gain)
        if best is None or rank>best['rank']:
            best=trial
            put(CALIBRATION,dict(config=cfg,id=ident,rank=rank,notes='Selected using stop calibration and active-motion validation only.'))
    gate=make_guard(best['config'])
    for key in TARGETS:
        e=envs[key]
        trials=stable_measure(e,candidates[key],gate(1,'cpu'),'test')
        log('RETEST',key,trials['results'])
        put(dest/(key+'_after.json'),trials)
    put(dest/'calibration_done.json',dict(best_id=best['id'],rank=best['rank'],sim_only=True))
if __name__=='__main__':main()
