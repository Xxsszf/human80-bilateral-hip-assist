"""Recheck known hill failure and examine the first 120 ms of difficult stop examples."""
from evaluation_fix import run_case
from stop_guard import *
from walk import ORDER,rawref
from coast import coast
from runtime import actor,BATCH
def run():
    exam=get(ROOT/'followup'/'uphill_before.json')
    known=[row for row in exam['cases'] if row['assisted'].get('outcome')=='numerical_instability']
    assert known
    env=build_env('uphill')
    up=actor(BATCH/'uphill'/'candidate.pt')
    down=actor(BATCH/'rough_terrain'/'candidate.pt')
    tab=[]
    cfg=get(CALIBRATION)['config']
    for scale in [1.,.94,.84,.72,.57,.42]:
        fixed=make_guard(cfg)
        sensor=fixed(1,'cpu')
        models=[deepcopy(a) for a in (up,down)]
        if scale!=1.:
            for model in models:
                with torch.no_grad():
                    model.net[-1].weight.mul_(scale)
                    model.net[-1].bias.mul_(scale)
        cases=[run_case(env,row['case'],sensor,models[0],row['zero']) for row in known]
        motions=[]
        for key,mode,portion,lag in [('variable_speed','frozen',.48,.04),('rough_terrain','settling',.32,.02),('rough_terrain','settling',.62,.06),('uphill','settling',.62,.06)]:
            selected=np.load(rawref(key)/'standard.npz')['assisted'][:,:12].astype('f')
            t=int(len(selected)*portion)
            spec=SPEC[8].copy()
            spec['delay']=lag
            res=coast(models[1],sensor,spec,selected[t-48:t],119+ORDER.index(key)*3+int(lag/.02)-1,mode)
            motions.append(dict(key=key,delay=lag,mode=mode,**res))
        answer=dict(scale=scale,uphill=cases,stop=motions)
        tab.append(answer)
        put(ROOT/'followup'/'regression_diagnostics.json',tab)
        log('REPRO SCALE',scale,[r['assisted'].get('outcome') for r in cases],[round(r['extra_peak_rad'],4) for r in motions])
if __name__=='__main__':run()
