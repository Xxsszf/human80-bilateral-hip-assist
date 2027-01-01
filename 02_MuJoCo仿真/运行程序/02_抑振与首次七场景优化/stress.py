from guard import *
def schedule(seed,n):
    rng=np.random.default_rng(seed)
    tests=[]
    for j in range(n):
        spec=passive_spec(float(rng.uniform(1.8,8)),float(rng.uniform(.32,.56)),float(rng.uniform(.12,1.75)),
            rng.uniform(-.22,.22,2),rng.uniform(-.48,.48,2),float(rng.choice([0.,.02,.04,.06,.08])))
        mode=['wobble','steady','freeze','wobble'][j%4]
        noise=0. if mode=='freeze' else float(rng.uniform(.5,1.85))
        tests.append((spec,noise,mode))
    return tests
def suite(policy,label,stress=36,seed=1130,classic=False):
    dest=ROOT/label
    dest.mkdir(exist_ok=True,parents=True)
    s=OldInput(1,'cpu',500) if classic else Guard(1,'cpu')
    e=Passive()
    out=[]
    for ix,(spec,noise,mode) in enumerate([(v,0.,'steady') for v in SPEC]+schedule(seed,stress)):
        check(25)
        a,_=passive_run(e,spec)
        b,info=passive_run(e,spec,policy,s,noise,seed+ix,mode)
        row=result(a,b)
        out.append(dict(id=ix+1,spec=spec,mode=mode,noise=noise,**row))
        if ix==8 or not row['passed']:
            np.savez_compressed(dest/f'case_{ix+1}.npz',baseline=a,assisted=b,observer=info)
        if ix==8 or not row['passed']:log('CASE',label,ix+1,row)
        if ix==11 or (ix+1)%12==0 or ix+1==12+stress:
            report=dict(legacy_pass=sum(r['passed'] for r in out[:12]),extra_pass=sum(r['passed'] for r in out[12:]),
                total=len(out),all_pass=all(r['passed'] for r in out),peak=max(r['peak_torque'] for r in out),
                worst_tail=max(r['torque_rms'] for r in out),simulation_only=True,cases=out)
            put(dest/'passive.json',report)
            log('PASSIVE',label,ix+1,report['legacy_pass'],report['extra_pass'],report['peak'])
    return report
if __name__=='__main__':
    suite(actor(),'guarded',36)
    suite(actor(),'original',36,classic=True)
