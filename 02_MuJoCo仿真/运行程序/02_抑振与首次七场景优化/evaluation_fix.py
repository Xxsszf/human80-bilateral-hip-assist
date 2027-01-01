"""Per-episode bookkeeping for MuJoCo divergence during evaluation."""
from walk import *
from hip_controller import summary,simulate,compare
def run_case(env,case,observer,model,base=None,noisy=False):
    def failure(error):
        if str(error)!='physics':raise error
        return dict(success=False,outcome='numerical_instability',
            step=int(env.i),episode_time_s=float((env.i-env.start)*.01),rms=float(abs(env.tau).max()))
    if base is None:
        try:base=simulate(env,case,None,None)[0]
        except FloatingPointError as error:base=failure(error)
    try:other=simulate(env,case,observer,model,noisy)[0]
    except FloatingPointError as error:other=failure(error)
    paired=None
    if base['success']:
        if other.get('outcome')=='numerical_instability':
            paired=dict(complete=False,tracking_ok=False,effort_change_pct=None,active=other['rms']>.02,improved=False)
        else:paired=compare(base,other)
    return dict(case=case,zero=base,assisted=other,paired=paired)

def stable_measure(env,model,observer,split='val',noise=False):
    key=env.key
    origin={'val':rawref(key)/'delay_noise.json','test':rawref(key)/'test.json'}.get(split)
    baselines=get(origin)['cases'] if origin is not None else []
    rows=[]
    for index,case in enumerate(test_cases(split)):
        check(20)
        prior=baselines[index] if baselines else None
        if prior is not None:assert np.allclose(prior['case'],case,atol=1e-10,rtol=0.)
        rows.append(run_case(env,case,observer,model,prior['zero'] if prior else None,noise))
    result=score(env,rows)
    result.update(numerical_instability=sum(t['assisted'].get('outcome')=='numerical_instability' for t in rows),
        zero_numerical_instability=sum(t['zero'].get('outcome')=='numerical_instability' for t in rows))
    return dict(results=result,cases=rows)
