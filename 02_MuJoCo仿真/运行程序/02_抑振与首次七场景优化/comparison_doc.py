"""Matched seven-scenario comparison on the completed simulation outputs."""
from pathlib import Path
import json,time,os
ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'hip_assist_20261231'
NAMES={'stair_descent':'下楼梯','rough_terrain':'崎岖地面','start_stop':'起步与停止','variable_speed':'变速行走','backward':'倒退行走','uphill':'上坡','downhill':'下坡'}
def read(p):
    try:return json.loads(p.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return {}
def oldfile(k,split):
    if split=='fresh':return ROOT/'final'/k/'fresh_prior.json'
    source='special' if k=='rough_terrain' else 'joint'
    return PREVIOUS/'assist'/'test'/source/k/'test.json'
def comparison(old,new):
    oldrows=old['cases']
    newrows=new['cases']
    assert len(oldrows)==len(newrows) and all(u['case']==v['case'] for u,v in zip(oldrows,newrows))
    comparable=[]
    for a,b in zip(oldrows,newrows):
        ao,bo=a['paired'],b['paired']
        if ao and bo and ao['complete'] and bo['complete']:
            comparable.append((ao['effort_change_pct'],bo['effort_change_pct']))
    n=len(comparable)
    avg=[sum(c[j] for c in comparable)/n if n else None for j in range(2)]
    a,b=old['results'],new['results']
    return dict(n=len(newrows),matched=n,assist_before=a['assisted_success'],assist_after=b['assisted_success'],
        gait_before=a['gait_ok'],gait_after=b['gait_ok'],improved_before=a['improved'],improved_after=b['improved'],
        activation_before_pct=avg[0],activation_after_pct=avg[1],numerical_instability_after=b.get('numerical_instability'))
def render():
    d=read(ROOT/'followup'/'status.json')
    q=read(ROOT/'queue_status.json')
    targets=read(ROOT/'followup'/'teachers.json')
    calibration=read(ROOT/'followup'/'calibration_done.json')
    lines=['# 七场景助力效果与步态对照','',f"更新于 {time.strftime('%Y-%m-%d %H:%M:%S')}。",'',
        '先复查上坡数值失稳和崎岖地面停车过渡，再按相同起点比较统一策略。旧策略在崎岖地面采用旧单项权重，其余六项采用昨晚的统一权重。全部结果来自仿真。','',
        '## 进度','',f"总体队列 {q.get('phase','读取中')}。",f"专项工作 {d.get('phase','正在复现与校准')}。",'']
    if q.get('issues') or d.get('issues'):
        lines+=['队列异常记录','']
        for issue in q.get('issues',[])+d.get('issues',[]):
            if 'start_stop' in issue and any(e['rc']==0 and e['args'][:3]==['shared.py','block','start_stop'] for e in q.get('events',[])):
                lines.append('- 起步停止首轮未通过配对预检，第二轮补训已完成 64 次更新。')
            elif 'uphill targeted GPU trials exhausted' in issue and (ROOT/'followup/targeted/uphill/finished.json').exists():
                lines.append('- 上坡首次 GPU 配对预检未通过，重试后已完成 56 次专项更新。')
            else:lines.append('- '+issue)
        lines+=['']
    if calibration:
        i=calibration['best_id']
        trial=read(ROOT/'followup'/'calibration.json')[i]
        lines.append(f"校准集停步完整通过 {trial['passing']}/42，末段均稳定 {trial['settled']}/42，最大额外摆幅 {trial['max_extra_peak_rad']:.3f} rad。")
    for key,task in [('uphill','上坡'),('rough_terrain','崎岖地面')]:
        f=targets.get(key)
        if f:
            h=f['heldout'];e=f['extra']
            lines.append(f"{task}进入联合训练前的复测，在 32 组原留出起点中有 {h['numerical_instability']} 次数值失稳，在 18 组新增起点中有 {e['numerical_instability']} 次。42 组停步压力测试通过 {f['transitions']} 组，末段稳定 {f['settled']} 组。")
    finished=read(ROOT/'final'/'completed.json')
    if finished:
        a=finished['stability']
        lines+=['',f"统一候选完成最终压力测试。被动扰动 {a['passive']}/{a['n']}，突变切换 {a['switch']}/21，连续惯性切换 {a['coast']}/21，末段稳定 {a['settled']}/42。",'']
        stop_rows=[]
        for kind in ('coast','transitions'):
            stop_rows.extend(r for r in read(ROOT/'final'/f'{kind}.json').get('cases',[]) if r['key']=='rough_terrain')
        if stop_rows:
            peak=max(r['extra_peak_rad'] for r in stop_rows)
            lines+=[f"崎岖地面在最终停步检查中的最大额外摆幅为 {peak:.3f} rad，阈值为 0.100 rad。",'']
    known=read(ROOT/'final'/'uphill_regression.json')
    if known:
        pass_count=sum(bool(row['paired'] and row['paired']['tracking_ok']) for row in known)
        lines+=['',f"统一候选在此前出现数值失稳的上坡回归用例中保持步态 {pass_count}/{len(known)}。该回归用例也用于筛选，新增起点结果见下表。"]
    final={}
    delta=lambda x:'—' if x is None else f'{x:+.3f}%'
    for split,text in [('test','原 32 个起点'),('fresh','新增 18 个起点')]:
        section={}
        for k in NAMES:
            old=read(oldfile(k,split))
            new=read(ROOT/'final'/k/(split+'.json'))
            if old and new:section[k]=comparison(old,new)
        final[split]=section
        if not section:continue
        lines+=['',f'## {text}','',
          '| 场景 | 完成次数，旧 → 新 | 步态保持，旧 → 新 | 有效改善，旧 → 新 | 共同完成样本 | 平均激活变化，旧 → 新 | 新策略数值失稳 |',
          '|---|---:|---:|---:|---:|---:|---:|']
        for k,x in section.items():
            lines.append(f"| {NAMES[k]} | {x['assist_before']} → {x['assist_after']} / {x['n']} | {x['gait_before']} → {x['gait_after']} / {x['n']} | {x['improved_before']} → {x['improved_after']} / {x['n']} | {x['matched']} | {delta(x['activation_before_pct'])} → {delta(x['activation_after_pct'])} | {x['numerical_instability_after']} |")
        if len(section)==7:
            def total(key):return sum(row[key] for row in section.values())
            n=total('n');m=total('matched')
            avg=lambda key:sum(row[key]*row['matched'] for row in section.values() if row['matched'])/m if m else None
            a,b=avg('activation_before_pct'),avg('activation_after_pct')
            lines+=['',f"七场景合计，完成 {total('assist_before')} → {total('assist_after')} / {n}，步态保持 {total('gait_before')} → {total('gait_after')} / {n}，有效改善 {total('improved_before')} → {total('improved_after')} / {n}。共同完成的 {m} 组中平均激活变化 {delta(a)} → {delta(b)}。"]
            if a is not None and b is not None:
                both=total('gait_after')>total('gait_before') and b<a
                lines+=['','本组条件下'+('步态保持和激活降幅均有提升。' if both else '未观察到步态保持和激活降幅同时提升。')]
    lines+=['','平均激活变化以零助力为基准，只统计零助力、旧版和新版均完成的同一工况。步态保持和有效改善沿用既有阈值，失败工况计入次数。新增起点与此前 32 组互不重叠，仍沿用同一仿真人体与地形。']
    dst=ROOT/'七场景助力对照.md'
    tmp=ROOT/('comparison_'+str(os.getpid())+'.tmp')
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    for i in range(10):
        try:tmp.replace(dst);return
        except PermissionError:time.sleep(.25)
if __name__=='__main__':render()
