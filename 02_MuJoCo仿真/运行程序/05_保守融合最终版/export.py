from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import subprocess,types,json,sys,os
import numpy as np
import imageio_ffmpeg as ff
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
R=BASE/'replay_export_20270101'/'export_saved_replays.py'
source=R.read_text(encoding='utf8')
source=source.replace('零助力','旧统一模型').replace('统一双髋助力','新统一模型')
source=source.replace('七场景统一双髋策略 · 同一起点配对回放','七场景统一模型 · 同一起点新旧对照')
source=source.replace('此起点整段激活变化','相对旧统一模型的激活变化')
ns={'__file__':str(R),'__name__':'paired_render'}
exec(compile(source,str(R),'exec'),ns)
TASKS=ns['TASKS']
JOBS=[(k,'standard',i) for i,k in enumerate(TASKS,1)]+[('stair_descent','challenge',8),('backward','challenge',9)]
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def arrays(key,tag):
    with np.load(HERE/'final'/key/f'{tag}.npz',allow_pickle=False) as z, np.load(BASE.parent/key/'reference.npz',allow_pickle=False) as g:
        a=z['qpos_old'][::2];b=z['qpos_new'][::2];c=z['old'];d=z['new'];e=g['ground']
    n=min(map(len,(a,b,c,d)))
    assert np.array_equal(a[0],b[0]) and n>0
    return a[:n],b[:n],c[:n],d[:n],e

def clip(args):
    key,tag,num=args
    backend=ns.copy()
    source=backend['clip_frames']
    render=types.FunctionType(source.__code__,backend,argdefs=source.__defaults__)
    label=TASKS[key]+(' · 难例' if tag=='challenge' else '')
    backend['TASKS']={key:label}
    backend['load_pair']=lambda _:arrays(key,tag)
    backend['index']=lambda _:num
    base=f'{num:02d}_{TASKS[key]}'+('_难例' if tag=='challenge' else '')+'_统一模型新旧对照.mp4'
    result=backend['encode'](HERE/base,render(key))
    return num,result

def aggregate():
    selection=read(HERE/'joint'/'selection.json')
    new=read(HERE/'final/completed.json')
    v=new['stability']
    body=['# 七场景统一模型合并复测','',
          f"统一候选采用 {selection['name']}。两项专项权重用作七场景联合训练的教师策略。最终评估对照合并前的统一模型。全部结果来自仿真。",'',
          f"被动扰动 {v['passive']}/{v['n']}，突变切换 {v['switch']}/21，连续惯性切换 {v['coast']}/21，末段稳定 {v['settled']}/42。",'']
    for split,heading in [('test','原有起点'),('fresh','额外起点'),('delay','延迟加噪验证')]:
        body+=['## '+heading,'','| 动作 | 完成 旧 → 新 | 步态保持 旧 → 新 | 共同完成的激活变化 旧 → 新 | 新策略数值失稳 |','|---|---:|---:|---:|---:|']
        tot=[0]*5; effort=[]
        for key,title in TASKS.items():
            q=HERE/'final'/key
            a=read(q/f'{split}_old.json');b=read(q/f'{split}_new.json')
            x,y=a['results'],b['results'];count=y['trials']
            match=[(r['paired']['effort_change_pct'],t['paired']['effort_change_pct']) for r,t in zip(a['cases'],b['cases']) if r['paired'] and t['paired'] and r['paired']['complete'] and t['paired']['complete']]
            effort.extend(match)
            e=' → '.join(f'{u:+.2f}%' for u in np.mean(match,axis=0)) if match else '—'
            body.append(f"| {title} | {x['assisted_success']} → {y['assisted_success']} / {count} | {x['gait_ok']} → {y['gait_ok']} / {count} | {e} | {y.get('numerical_instability',0)} |")
            for j,t in enumerate([count,x['assisted_success'],y['assisted_success'],x['gait_ok'],y['gait_ok']]):tot[j]+=t
        q,r=np.mean(effort,axis=0)
        body+=['',f"合计完成 {tot[1]} → {tot[2]} / {tot[0]}，步态保持 {tot[3]} → {tot[4]} / {tot[0]}。共同完成 {len(effort)} 组的激活变化为 {q:+.2f}% → {r:+.2f}%。",'']
    body+=['## 指定难例','',
        '| 动作 | 工况 | 步态保持 旧 → 新 | 路径均方根误差 旧 → 新 | 终点误差 旧 → 新 |',
        '|---|---|---:|---:|---:|']
    def cm(a,b,k):
        return f"{a[k]*100:.2f} → {b[k]*100:.2f} cm" if k in a and k in b else '—'
    for key in ['stair_descent','backward']:
        for tag,title in [('challenge','原专项回放难例'),('extra_challenge','额外偏差较大的起点')]:
            f=HERE/'final'/key/(tag+'_compare.json')
            if not f.exists():continue
            z=read(f);a,b=[z[k]['assisted'] for k in ['old','new']]
            track=' → '.join('通过' if z[k]['paired'] and z[k]['paired']['tracking_ok'] else '未通过' for k in ['old','new'])
            body.append(f"| {TASKS[key]} | {title} | {track} | {cm(a,b,'path_rmse_m')} | {cm(a,b,'final_error_m')} |")
    body+=['','原专项回放难例也用于候选筛选。额外起点由旧模型的步态偏差挑选。新旧镜头同起点、同时间，回放截取双方共有的时段。','']
    (HERE/'完整复测.md').write_text('\n'.join(body),encoding='utf-8-sig')

def main():
    aggregate()
    manifest={}
    with ProcessPoolExecutor(max_workers=4) as p:
        for job in as_completed([p.submit(clip,q) for q in JOBS]):
            i,res=job.result();manifest[i]=res;print('REPLAY',i,res,flush=True)
    concat=HERE/'concat.ffconcat'
    order=[manifest[i]['file'] for i in range(1,10)]
    concat.write_text('ffconcat version 1.0\n'+''.join("file '"+name+"'\n" for name in order),encoding='utf-8')
    path=HERE/'00_七场景与难例_统一模型新旧总览.mp4'
    tmp=HERE/'overview.part.mp4'
    subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-y','-f','concat','-safe','0','-i',str(concat),'-c','copy','-movflags','+faststart',str(tmp)],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    n,_=ff.count_frames_and_secs(str(tmp))
    assert n==sum(x['frames'] for x in manifest.values())
    os.replace(tmp,path)
    (HERE/'回放清单.json').write_text(json.dumps(dict(overview=path.name,duration_s=n/50,clips=manifest),ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
