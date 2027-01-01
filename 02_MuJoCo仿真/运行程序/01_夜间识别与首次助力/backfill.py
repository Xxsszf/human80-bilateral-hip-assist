from collect import *
# Original collector progresses from the front, helpers claim complete trajectories from the end.
import msvcrt
def worker(slot):
    dst=RUN/'parallel'
    lock=dst/'claim.lock'
    jobs=cases()
    tasks={k:Episode(k) for k in TASKS}
    progress=dst/f'w{slot}.json'
    total=0;frames=0;start=time.monotonic()
    for j in range(499,0,-1):
        if j<count()+5:return
        split,case=jobs[j]
        for k,task in tasks.items():
            check(12)
            if (dst/f'pause{slot}').exists() or psutil.virtual_memory().available<710*1048576:return
            folder=DATA/k
            out=folder/f'{split}_{j:04}.json'
            token=dst/f'{k}_{j}.claim'
            if out.exists() or token.exists():continue
            try:token.touch(exist_ok=False)
            except FileExistsError:continue
            if j<count()+5 or out.exists():continue
            arr,res=task.collect(case)
            assert np.isfinite(arr['x']).all() and not arr['x'][:,4:6].any()
            if j<count()+3 or out.exists():continue
            tmp=dst/f'tmp{slot}.npz'
            np.savez_compressed(tmp,**arr)
            # Never replace another process's output (rename without overwrite on Windows).
            if out.with_suffix('.npz').exists():continue
            tmp.rename(out.with_suffix('.npz'))
            put(out,res)
            total+=1;frames+=len(arr['x'])
            put(progress,dict(pid=os.getpid(),total=total,frames=frames,rss=psutil.Process().memory_info().rss//1048576,
                 elapsed=time.monotonic()-start,at=time.time()))
            if total%100==0:log(slot,total,j)
    log('helper done',slot,total)
def count():return get(DATA/'status.json')['episodes_per_task']
if __name__=='__main__':
    try:worker(int(sys.argv[1]))
    except InterruptedError as e:log('stop',e)
