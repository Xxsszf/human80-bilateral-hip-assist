from guard import *
from stress import suite
ORDER=['stair_descent','rough_terrain','start_stop','variable_speed','backward','uphill','downhill']
def ref(key):
    return PRIOR/'assist'/'test'/'joint'/key
def rawref(key):
    return PRIOR/'assist'/'test'/'special'/key
def test_cases(split):
    if split not in ('extra','fresh'):return cases(split)
    rng=np.random.default_rng(45781 if split=='extra' else 48911)
    starts=[i for i in range(1,100,2) if i not in {c[0] for c in cases('test')}]
    return [(i,float(rng.uniform(-.012,.012)),float(rng.uniform(-.035,.035))) for i in starts[:8 if split=='extra' else 18]]
def score(e,rows):
    s=summary(rows)
    s['std_success']=bool(rows[0]['assisted']['success'])
    s['torque_rms_mean']=float(np.mean([r['assisted']['rms'] for r in rows]))
    return s
def measure(e,m,sensor,split='val',noise=False):
    key=e.key;rows=[]
    paths={'val':rawref(key)/'delay_noise.json','test':rawref(key)/'test.json'}
    orig=get(paths[split])['cases'] if split in paths else []
    for j,c in enumerate(test_cases(split)):
        check(20)
        if orig:
            assert np.allclose(orig[j]['case'],c,atol=1e-10,rtol=0.)
            z=orig[j]['zero']
        else:z=simulate(e,c,None,None)[0]
        rows.append(assess_pair(e,c,sensor,m,z,noisy=noise))
    return dict(results=score(e,rows),cases=rows)
def validation_both(e,model,sensor,dest):
    dest.mkdir(exist_ok=True,parents=True)
    results={}
    for kind in ['clean','delay']:
        d=measure(e,model,sensor,noise=(kind=='delay'))
        put(dest/(kind+'.json'),d)
        results[kind]=d['results']
        log('WALK',e.key,kind,results[kind])
    return results
def metric(v):
    a,b=v['clean'],v['delay']
    gain=lambda d:-d['mean_effort_change_pct'] if d['mean_effort_change_pct'] is not None else -100.
    # Rank within this task. Never select using the previous or new test split.
    good=lambda d:d['active']>=max(1,d['zero_success']-1) and gain(d)>0 and d['gait_ok']>=max(1,d['zero_success']-1)
    return [int(a['std_success'] and b['std_success']),int(good(a) and good(b)),
        min(a['gait_ok'],b['gait_ok']),a['gait_ok']+b['gait_ok'],a['both_complete']+b['both_complete'],
        round(.5*(gain(a)+gain(b))+.08*(a['improved']+b['improved']),6)]
def full(label,key,m,sensor,fresh=False):
    e=build_env(key)
    dest=ROOT/label/key
    dest.mkdir(exist_ok=True,parents=True)
    for split,noise,name in [('test',False,'test'),('val',True,'delay'),('fresh',False,'fresh')] if fresh else [('test',False,'test'),('val',True,'delay')]:
        d=measure(e,m,sensor,split,noise)
        put(dest/(name+'.json'),d)
        log(label,key,name,d['results'])
def start():
    m=actor();s=Guard(1,'cpu')
    for key in ORDER:
        e=build_env(key)
        dest=ROOT/'guarded'/key
        t=validation_both(e,m,s,dest)
        put(dest/'score.json',dict(results=t,rank=metric(t)))
    log('guarded validation complete')
if __name__=='__main__':start()
