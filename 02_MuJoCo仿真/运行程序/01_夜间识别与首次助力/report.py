"""Live summary for this simulation run. No model imports or training."""
import os,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LABELS=dict(start_stop='起步与停止',variable_speed='变速行走',uphill='上坡',downhill='下坡',stair_descent='下楼梯',backward='倒退行走',rough_terrain='崎岖地面')
def read(p):
    try:return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
    except (ValueError,OSError):return {}
def pct(x):
    return '待测' if x is None else f'{x:+.3f}%'
def render():
    data=read('data/status.json')
    status=read('night_status.json')
    base=read('original_eval/results.json')
    flat=read('flat_ppo/test.json')
    stage=status.get('stage','队列准备中')
    for en,zh in [('waiting for benchmark','等待硬件测试'),('waiting for final recognition model','等待完整版动作识别模型'),('queue complete','队列已结束'),('queue ended with skipped or failed stages','队列已结束，部分阶段跳过或失败'),('stopped by time, power or STOP.request','已触发定时或供电等停止条件')]:
        if stage==en:stage=zh
    lines=['# 下肢外骨骼双髋助力仿真记录','',f"更新于 {time.strftime('%Y-%m-%d %H:%M:%S')}，计划最晚于 2027 年 1 月 1 日 08:00 停止。",'',f'当前阶段为 {stage}。','',
        '本轮仅输出左右髋屈伸两个力矩。模型仅供仿真研究，未接入电机，未做人体试验，不能直接用于穿戴。','',
        '## 动作识别、速度与双侧步态相位','']
    n=sum(len(list((ROOT/'data'/k).glob('*.json'))) for k in LABELS)
    lines+=[f"已写入 {n}/3500 条仿真轨迹记录，每项连续核对至 {data.get('episodes_per_task',0)}/500。识别训练只用成功轨迹，输入为髋角、角速度和模拟惯性传感器数据。",'',
        '| 数据与模型 | 宏平均 F1 | 准确率 | 相位平均误差占周期 | 速度平均误差 |','|---|---:|---:|---:|---:|']
    for version,split,tag in [(60,'validation','小样本验证'),(500,'validation','完整验证'),(500,'test','留出测试')]:
        for net in ['mlp','tcn']:
            d=read(f'recognition/{version}/{net}_{split}.json')
            if not d:continue
            phase='无有效样本' if d['phase_mae_cycle'] is None else f"{d['phase_mae_cycle']:.2%}"
            lines.append(f"| {tag} {net.upper()} | {d['macro_f1']:.2%} | {d['accuracy']:.2%} | {phase} | {d['speed_mae']:.4f} m/s |")
    lines+=['','静止、起步、停止、前行、倒退、上坡、下坡、下楼梯及崎岖地面共九类。变速通过连续速度估计表示。各次测试沿用同一模拟人体与地形，分数不能说明对不同穿戴者或真实传感器的泛化效果。','']
    if status.get('sensor_model'):lines+=['助力策略使用每项采集 '+str(status['sensor_model'])+' 条时训练的 TCN。','']
    lines+=['## 平地行走与静止工况','']
    for name,run in [('原始第五轮权重',base),('本轮平地候选',flat)]:
        s=run.get('summary')
        if not s:continue
        gate=run.get('decision',{}).get('eligible_simulation_candidate')
        lines.append(f"- {name}在 {s['cases']} 个工况中完成 {s['completed']} 个，步态保持通过 {s['gait_pass']} 个，全部行走指标通过 {s['all_pass']} 个。肌肉激活指标变化 {pct(s.get('activation_change_pct'))}。原仿真筛选条件{'通过' if gate else '未通过'}。")
    if not flat:
        it=sum(len(f.read_bytes().splitlines()) for f in (ROOT/'flat_ppo').glob('seed*/training.jsonl'))
        lines.append(f'- 平地 PPO 已记下 {it}/896 次更新，最终留出测试待完成。')
    lines+=['','## 穿戴后零助力的步态适配','']
    for k in LABELS:
        a=read('zero_adapt/'+k+'/test.json')
        if a:lines.append(f"- {LABELS[k]}在 {len(a['rows'])} 个零助力测试中成功 {a['rank'][1]} 次。")
    lines+=['','这一步验证模拟人体带着外骨骼质量能否完成动作。助力效果由下方配对对照检验。','',
        '## 分动作助力训练','',
        '| 动作 | 状态 | 更新次数 | 候选在验证集保持步态 | 其中激活下降且有输出 | 平均激活变化 |','|---|---|---:|---:|---:|---:|']
    for k,title in LABELS.items():
        source=read('assist/sources.json').get(k,'special')
        p='assist/'+source+'/'+k+'/'
        c=read(p+'candidate.json')
        s=c.get('results',{})
        r=read(p+'result.json')
        f=ROOT/p/'progress.jsonl'
        it=r.get('updates',0)
        if not it and f.exists():
            try:it=json.loads(f.read_bytes().splitlines()[-1])['it']
            except (ValueError,KeyError,IndexError):pass
        state={'finished':'训练完成','zero_baseline_unstable':'零助力不稳定，跳过'}.get(r.get('status'),'已有进度' if it else '待跑')
        if source=='retry':state+='，采用复训'
        score=f"{s['gait_ok']}/{s['trials']}" if s else '待测'
        lines.append(f"| {title} | {state} | {it} | {score} | {s.get('improved','待测')} | {pct(s.get('mean_effort_change_pct'))} |")
    joint=read('assist/unified/candidate.json')
    lines+=['','统一训练要求至少两项入选。入选须通过被动扰动、标准起点成功、多数工况步态保持、至少六个工况有输出且配对平均激活下降。'+('当前候选包含'+'、'.join(LABELS[k] for k in joint['tasks'])+'。' if joint else '当前尚无统一候选。'),'',
        '## 留出起点的双髋助力配对测试','',
        '| 候选 | 零助力完成 | 助力完成 | 保持步态 | 有输出且改善 | 平均激活变化 | 被动扰动通过 | 加噪与延迟后保持步态 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g,name in [('special','单项'),('joint','统一')]:
        for k,title in LABELS.items():
            p=f'assist/test/{g}/{k}/'
            s=read(p+'test.json').get('results')
            if not s:continue
            n=s['trials']
            a=read(p+'passive.json')
            v=read(p+'delay_noise.json').get('results')
            noisy=f"{v['gait_ok']}/{v['trials']}" if v else '待测'
            lines.append(f"| {name} {title} | {s['zero_success']}/{n} | {s['assisted_success']}/{n} | {s['gait_ok']}/{n} | {s['improved']}/{n} | {pct(s.get('mean_effort_change_pct'))} | {a.get('passed','?')}/{a.get('total','?')} | {noisy} |")
    lines+=['','配对条件相同。步态保持要求双方都完成，助力时路径均方根误差增加不超过 1.5 cm，终点误差增加不超过 3 cm。改善还要求力矩均方根高于 0.02 N·m 且肌肉激活平方均值下降。平均变化只统计双方都完成的配对，负值表示下降。该指标不能直接换算为人体省力百分比。','',
        '被动扰动使用模拟被动腿及理想静止惯性信号。加噪测试额外引入 20 ms 延迟，采用验证工况。两类结果都只用于仿真筛选。','',
        '## 性能与记录','']
    perf=read('assist/performance.json')
    for x in perf.get('tested',[]):
        if x.get('usable'):
            lines.append(f"- {x['worlds']} 个环境，{x['pairs']} 对，短测每秒 {x['pair_steps_per_s']:,} 个配对步。")
    lines+=['','完整记录见 night.log、night.err 和 night_status.json。识别模型在 recognition，平地模型在 flat_ppo，单项及统一候选在 assist/special、assist/retry 和 assist/unified，选中的单项版本见 assist/sources.json，配对测试数据在 assist/test。','']
    errors=[x for x in status.get('commands',[]) if x['exit']]
    if errors:
        lines+=['以下尝试返回错误，后续可能已自动降档重试。','']
        for c in errors:lines.append('- '+' '.join(c['cmd'])+'，退出码 '+str(c['exit']))
    path=ROOT/'训练进度与结果.md'
    tmp=ROOT/('report_'+str(os.getpid())+'.part')
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    for j in range(12):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.2)
    raise PermissionError(str(path))
if __name__=='__main__':render()
