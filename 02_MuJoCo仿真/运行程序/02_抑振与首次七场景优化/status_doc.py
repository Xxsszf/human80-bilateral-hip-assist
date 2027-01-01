"""Read-only aggregation of simulation results, refreshed by the local queue."""
import json,time,os
from pathlib import Path
R=Path(__file__).resolve().parent
OLD=R.parent/'hip_assist_20261231'
names={'stair_descent':'下楼梯','rough_terrain':'崎岖地面','start_stop':'起步与停止','variable_speed':'变速行走','backward':'倒退行走','uphill':'上坡','downhill':'下坡'}
def read(p):
    try:return json.loads((R/p).read_text(encoding='utf-8-sig'))
    except (ValueError,OSError):return {}
def pct(x):return '待测' if x is None else f'{x:+.3f}%'
def row(label,s):
    if not s:return ''
    n=s['trials']
    return f"| {label} | {s['zero_success']}/{n} | {s['assisted_success']}/{n} | {s['gait_ok']}/{n} | {s['improved']}/{n} | {pct(s.get('mean_effort_change_pct'))} |"
def header():
    return ['| 模型或场景 | 零助力完成 | 开启后完成 | 保持步态 | 有效改善 | 激活变化 |','|---|---:|---:|---:|---:|---:|']
def render():
    q=read('queue_status.json')
    stage=q.get('phase','stair_descent in progress')
    show={'stair_descent in progress':'正在优化下楼梯','all tests complete':'全部复测完成','tests complete with exceptions':'已复测，详见异常记录','incomplete':'队列未完整结束'}.get(stage,stage)
    a=['# 双髋助力抑振与强化学习','',time.strftime('更新于 %Y-%m-%d %H:%M:%S')+'，'+show+'。','',
       '本轮仅在仿真中训练左右髋关节屈伸助力。沿用上轮的动作识别器与人体模型，加入主动运动判断、传感器连续性检查和快速停止识别。各次试验输出独立保存。最晚于 2027 年 1 月 1 日 18 点停止。','',
       '## 振荡复测','',
       '| 版本 | 被动扰动 | 突变切换 | 连续惯性切换 | 惯性切换时末段稳定 | 最后超出 0.1 N·m |','|---|---:|---:|---:|---:|---:|']
    for title,k in [('旧统一模型','original'),('加运动判断','guarded'),('再加连续性检查','verified'),('再加快速停止','fast'),('下楼梯第 56 次更新','stairs_snapshot'),('本轮统一候选','final')]:
        p=read(k+'/passive.json');s=read(k+'/transitions.json');c=read(k+'/coast.json')
        if not p and not s and not c:continue
        pas=str(p['legacy_pass']+p['extra_pass'])+'/'+str(p['total']) if p else '待测'
        val=lambda d,f='passed':f"{d[f]}/{d['total']}" if d else '—'
        t=f"{c['latest_output']:.2f} 秒" if c else '—'
        a.append(f"| {title} | {pas} | {val(s)} | {val(c)} | {val(c,'tail_settled')} | {t} |")
    a+=['','旧模型在原第 9 组被动实验中将摆动判为下坡，40 ms 延迟下出现持续输出。原 12 组被动实验另加随机扰动。切换实验将已有行走历史分别接到突变和连续初始角度、速度及施力的被动腿模型。它们是合成压力测试，未涉及真人。各版本的随机扩展集可能不同。','',
    '原阈值要求额外峰值不超过 0.1 rad，末段额外角速度均方根不超过 0.05 rad/s，末段施力均方根不超过 0.1 N·m。持续 8 秒，末段为最后 2 秒。最后输出时间取连续惯性切换中绝对力矩高于 0.1 N·m 的最晚记录。','',
    '## 下楼梯阶段复测','']+header()
    for name,p in [('旧单项',OLD/'assist/test/special/stair_descent/test.json'),('旧统一',OLD/'assist/test/joint/stair_descent/test.json'),('第 56 次更新与快速停止','stairs_snapshot/test.json'),('第 56 次更新与快速停止，延迟加噪验证','stairs_snapshot/delay.json')]:
        s=read(p).get('results')
        if s:a.append(row(name,s))
    a+=['','## 分动作再训练','',
       '| 场景 | 状态 | 更新 | 仿真配对步 | 最近每秒配对步 | 入选候选 | 常规验证激活变化 | 20 ms 延迟加噪激活变化 |','|---|---|---:|---:|---:|---|---:|---:|']
    for k,n in names.items():
        f=R/'checkpoints'/k
        u={}
        try:u=json.loads((f/'progress.jsonl').read_text().splitlines()[-1])
        except (OSError,IndexError,ValueError):pass
        d=read(f/'selection.json')
        m=d.get('metrics',{})
        val=lambda kind:pct(m.get(kind,{}).get('mean_effort_change_pct'))
        state='已完成' if (f/'finished.json').exists() else '已记录更新' if u else '待运行'
        a.append(f"| {n} | {state} | {u.get('step',0)} | {u.get('steps',0):,} | {u.get('fps','—')} | {d.get('label','—')} | {val('clean')} | {val('delay')} |")
    a+=['','配对步数含传感器历史预热。下楼梯首轮采用初版运动判断。组合复测和统一训练启用了新增的连续性检查与快速停止判断。','',
       '## 七场景统一候选','']
    sel=read('joint/selection.json')
    if sel:
        a+=[f"当前入选版本为 {sel['name']}，筛选使用验证集。稳定性整套通过情况为 "+('已通过。' if sel['stable'] else '未全部通过。'),'']
    else:a+=['待分动作优化及联合训练后筛选。','']
    for split,title in [('test','原有 32 个起点'),('fresh','额外 18 个起点'),('delay','加噪与 20 ms 延迟验证')]:
        rows=[]
        for k,n in names.items():
            d=read('final/'+k+'/'+split+'.json').get('results')
            if d:rows.append(row(n,d))
        if rows:a+=['### '+title,'']+header()+rows+['']
    a+=['平均激活变化只统计双方都完成的配对，负值为肌肉激活平方均值下降。有效改善还要求助力均方根大于 0.02 N·m、路径误差增加不超过 1.5 厘米且终点误差增加不超过 3 厘米。模拟肌肉激活下降不能直接等同于人体省力。','',
        '## 本轮记录','',
        '初始复现见 reproduction.json。快速停止模块的对照数据在 fast，分动作候选在 checkpoints，联合训练与筛选在 joint 和 ranking，最终独立测试在 final。guarded_baseline.pt 仅包含旧统一策略和本轮抑振模块的组合。所有模型均仅供使用对应仿真代码复测，不支持直接上机。','']
    if q.get('issues'):a+=['以下阶段未按原计划完成。','']+['- '+str(t) for t in q['issues']]
    tmp=R/('summary_'+str(os.getpid())+'.tmp')
    tmp.write_text('\n'.join(a)+'\n',encoding='utf-8-sig')
    for i in range(10):
        try:tmp.replace(R/'抑振训练进度与结果.md');return
        except PermissionError:time.sleep(.23)
if __name__=='__main__':render()
