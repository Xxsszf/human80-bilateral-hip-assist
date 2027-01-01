from pathlib import Path
import sys,json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
R=HERE.parent/'replay_export_20270101'/'export_saved_replays.py'
source=R.read_text(encoding='utf8')
source=source.replace("零助力","优化前").replace("统一双髋助力","专项优化后")
source=source.replace("七场景统一双髋策略 · 同一起点配对回放","双髋助力专项优化 · 同一起点配对回放")
source=source.replace("此起点整段激活变化","相对优化前的激活变化")
NS={'__name__':'focus_render_backend','__file__':str(R)}
exec(compile(source,str(R),'exec'),NS)
keys={'stair_descent':'下楼梯','backward':'倒退行走'}
def get(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def read_pair(k,tag):
    a=HERE/k/f'{tag}.npz'
    with np.load(a,allow_pickle=False) as z, np.load(HERE.parent.parent/k/'reference.npz',allow_pickle=False) as g:
        qa=z['qpos_old'][::2];qb=z['qpos_new'][::2];old=z['old'];new=z['new'];ground=g['ground']
    n=min(len(qa),len(qb),len(old),len(new))
    assert n>0 and np.array_equal(qa[0],qb[0])
    return qa[:n],qb[:n],old[:n],new[:n],ground
def video(k,tag,number):
    backend=NS.copy()
    draw=backend['clip_frames']
    import types
    local=types.FunctionType(draw.__code__,backend,argdefs=draw.__defaults__)
    backend['load_pair']=lambda _key: read_pair(k,tag)
    suffix='标准起点' if tag=='standard' else '旧版偏差较大的起点'
    backend['TASKS']={k:keys[k]+' · '+suffix}
    backend['index']=lambda _key:number
    result=backend['encode'](HERE/f'{number:02d}_{keys[k]}_{suffix}_新旧对照.mp4',local(k))
    print('REPLAY',result,flush=True)
def report():
    a=['# 下楼梯和倒退行走专项复测','',
       '每项沿用旧统一策略为对照。常规 32 组和新增 18 组均使用相同的仿真起点。激活变化只比较新旧与零助力都完成的配对。','',
       '| 动作 | 工况 | 完成 旧 → 新 | 步态保持 旧 → 新 | 激活变化 旧 → 新 |',
       '|---|---|---:|---:|---:|']
    for k,title in keys.items():
        folder=HERE/k
        for split,name in [('test','原起点'),('fresh','新增起点'),('val','延迟加噪验证')]:
            x=get(folder/f'{split}_old.json');y=get(folder/f'{split}_new.json')
            assert all(b['case']==c['case'] for b,c in zip(x['cases'],y['cases']))
            p,q=x['results'],y['results']
            d=[(b['paired']['effort_change_pct'],c['paired']['effort_change_pct']) for b,c in zip(x['cases'],y['cases']) if b['paired'] and c['paired'] and b['paired']['complete'] and c['paired']['complete']]
            av='无' if not d else ' → '.join(f'{v:+.2f}%' for v in np.mean(d,axis=0))
            a.append(f"| {title} | {name} | {p['assisted_success']} → {q['assisted_success']} / {q['trials']} | {p['gait_ok']} → {q['gait_ok']} / {q['trials']} | {av} |")
    for k,title in keys.items():
        z=get(HERE/k/'pressure_final/regression.json')
        sel=get(HERE/k/'selection.json')['name']
        a.extend(['',f"{title}选中的候选为 {sel}。独立被动扰动 {z['passive']}/{z['n']}，突变切换 {z['switch']}/21，连续惯性切换 {z['coast']}/21，末段稳定 {z['settled']}/42。"])
    a.extend(['','回放左侧为优化前统一模型，右侧为专项候选。两侧共享起点与时间刻度，下方曲线为优化后的实际双髋力矩。'])
    (HERE/'专项复测.md').write_text('\n'.join(a)+'\n',encoding='utf-8-sig')
if __name__=='__main__':
    report()
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(video,k,tag,n) for n,(k,tag) in enumerate(((k,t) for k in keys for t in ['standard','challenge']),1)]
        for task in tasks:task.result()
