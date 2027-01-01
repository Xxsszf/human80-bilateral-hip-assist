from shared import *
def test():
    src=BATCH/'stair_descent'/'candidate.pt'
    dest=ROOT/'stairs_snapshot'
    dest.mkdir(exist_ok=True)
    m=actor(src)
    step=torch.load(src,weights_only=True,map_location='cpu')['step']
    assert step==56
    pack(src,dest/'stair_only.pt','stair_descent_step56')
    d=torch.load(dest/'stair_only.pt',map_location='cpu',weights_only=True)
    d.update(training_tasks=['stair_descent'],step=56);save_pt(dest/'stair_only.pt',d)
    # Freeze the snapshot. These reports are never read by the selection pipeline.
    g=Guard(1,'cpu')
    e=build_env('stair_descent')
    validation_both(e,m,g,dest)
    d=measure(e,m,g,'test')
    put(dest/'test.json',d)
    log('stair snapshot test',d['results'])
    regression(m,'stairs_snapshot',seed=3617,n=36)
if __name__=='__main__':test()
