from integrate import *
def resume():
    phase('resuming matched final tests')
    p=HERE/'final/regression.json'
    stress=s.get(p) if p.exists() else s.regression(s.actor(s.POOL/'candidate.pt'),f'{HERE.name}/final',seed=295031,n=80)
    remaining=[k for k in s.ORDER if not (HERE/'final'/k/'done.json').exists()]
    live={}
    while remaining or live:
        s.check(100)
        while remaining and len(live)<3 and s.psutil.virtual_memory().available//1048576>1800:
            k=remaining.pop(0)
            live[k]=subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(HERE/'integrate.py'),'test',k],cwd=HERE)
        for k,p in list(live.items()):
            rc=p.poll()
            if rc is None:continue
            del live[k]
            if rc:raise RuntimeError('test failed '+k)
        time.sleep(2)
    s.put(HERE/'final/completed.json',dict(stability=stress,finished=time.strftime('%H:%M:%S')))
    phase('exporting replays')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(HERE/'export.py')],cwd=HERE,check=True)
    phase('complete')
if __name__=='__main__':resume()
