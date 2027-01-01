from runtime import *
from evaluation_fix import *
def diagnose():
    env=build_env('uphill')
    model=actor(BATCH/'uphill'/'candidate.pt')
    sensor=FastGuard(1,'cpu')
    rec=stable_measure(env,model,sensor,'test')
    failures=[x for x in rec['cases'] if x['assisted'].get('outcome')=='numerical_instability']
    for row in failures:
        log('UPHILL CASE',row['case'],row['assisted'],row['zero']['success'])
    dest=ROOT/'followup'
    dest.mkdir(exist_ok=True)
    put(dest/'uphill_before.json',rec)
    log('UPHILL BEFORE',rec['results'])
if __name__=='__main__':diagnose()
