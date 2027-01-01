from integrate import *
def main():
    old=s.actor(OLD)
    manifest=[]
    for n in ('joint_4','joint_2','distilled_16'):
        source=s.POOL/(n+'.pt')
        if not source.exists():continue
        new=s.actor(source)
        for ratio in (.22,.4,.6,.82):
            mixed=deepcopy(old)
            with torch.no_grad():
                for w,p,q in zip(mixed.parameters(),old.parameters(),new.parameters()):
                    w.copy_(torch.lerp(p,q,ratio))
            g=CalibratedGuard(1,'cpu')
            result={}
            for k in KEYS:
                e=s.build_env(k)
                d=run_case(e,known(k),g,mixed)
                result[k]=d
            name=f'blend_{n}_{ratio:.2f}'
            row=dict(name=name,result=result,complete=sum(x['assisted']['success'] for x in result.values()),gait=sum(bool(x['paired'] and x['paired']['tracking_ok']) for x in result.values()),
                     cost=sum(x['assisted'].get('final_error_m',1.) for x in result.values()))
            manifest.append(row)
            if row['complete']==2:
                s.record(s.POOL/(name+'.pt'),mixed,'shared',0,0,'interpolated unified actor')
            s.put(HERE/'blend_diagnostics.json',manifest)
            s.log('BLEND',name,row['complete'],row['gait'],row['cost'])
    valid=[q for q in manifest if q['complete']==2]
    picked=sorted(valid,key=lambda r:(-r['gait'],r['cost']))[:2]
    for q in picked:
        name=q['name']
        score=rank_one(name,s.POOL/(name+'.pt'))
        s.log('BLEND VERIFIED',name,score['rank'])
if __name__=='__main__':main()
