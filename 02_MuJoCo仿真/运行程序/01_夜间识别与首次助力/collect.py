from mounted import *
DATA=RUN/'data'
DATA.mkdir(exist_ok=True)
def cases():
    # Keep whole initial phases separate, four perturbations per phase then extras.
    ids=np.random.default_rng(610).permutation(np.arange(2,100,2))
    groups={'train':[0]+ids[:33].tolist(),'val':ids[33:41].tolist(),'test':ids[41:].tolist()}
    rng=np.random.default_rng(821)
    out=[]
    for j in range(500):
        split=['train','train','train','val','test'][j%5]
        idx=groups[split][(j//5*3+j%5 if split=='train' else j//5)%len(groups[split])]
        x,v=(0.,0.) if j==0 else (float(rng.uniform(-.012,.012)),float(rng.uniform(-.035,.035)))
        out.append((split,(int(idx),x,v)))
    return out
def main():
    tasks={k:Episode(k) for k in TASKS}
    put(DATA/'contract.json',dict(simulation_only=True,hz=50,exo_extra_mass_kg=1.357563452,
        features='hipR,hipL,velR,velL,appliedR,appliedL,accXYZ,gyroXYZ',
        labels_only='4 foot forces,root xyz,root velocity xyz,activation squared mean',inputs_never_include='time,mode,reference,root,contact,phase',
        source={k:str(a.path.relative_to(LAB)) for k,a in tasks.items()}))
    stats={k:{sp:[0,0] for sp in ['train','val','test']} for k in tasks}
    for j,(sp,case) in enumerate(cases()):
        for k,a in tasks.items():
            check(4)
            dst=DATA/k
            dst.mkdir(exist_ok=True)
            meta=dst/f'{sp}_{j:04}.json'
            if meta.exists() and meta.with_suffix('.npz').exists():
                r=get(meta)
            else:
                arr,r=a.collect(case)
                assert np.isfinite(arr['x']).all() and np.max(abs(arr['x'][:,4:6]))==0
                tmp=meta.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**arr);tmp.replace(meta.with_suffix('.npz'))
                put(meta,r)
            row=stats[k][sp];row[0]+=int(r['success']);row[1]+=1
            if j==0:log('standard',k,r['outcome'],r['duration_s'])
        put(DATA/'status.json',dict(episodes_per_task=j+1,results=stats,updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        if j%10==9:log(j+1,stats)
    log('DATA COMPLETE')
if __name__=='__main__':
    try:main()
    except InterruptedError as e:log('stop',e)
