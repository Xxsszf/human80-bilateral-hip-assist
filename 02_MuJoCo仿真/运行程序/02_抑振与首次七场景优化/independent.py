"""Independent CPU evaluation. None of these scores feed model selection."""
from pathlib import Path
import time,json,sys,os,subprocess,psutil
from datetime import datetime
ROOT=Path(__file__).resolve().parent
OUTDIR=ROOT/'individual_tests'
OUTDIR.mkdir(exist_ok=True)
ORDER={'stair_descent':'下楼梯','rough_terrain':'崎岖地面','start_stop':'起步与停止','variable_speed':'变速行走','backward':'倒退行走','uphill':'上坡','downhill':'下坡'}
def read(p):
    try:return json.loads(p.read_text(encoding='utf8'))
    except (OSError,ValueError):return {}
def evaluate(key):
    import shared as s
    s.check(210)
    src=s.BATCH/key/'candidate.pt'
    m=s.actor(src)
    relative='individual_tests/'+key
    dest=ROOT/relative
    dest.mkdir(exist_ok=True,parents=True)
    g=s.Guard(1,'cpu')
    e=s.build_env(key)
    d=s.measure(e,m,g,'test')
    s.put(dest/'test.json',d)
    noisy=s.measure(e,m,g,'val',True)
    s.put(dest/'delay.json',noisy)
    old=s.get(s.rawref(key)/'test.json')['results']
    stress=s.regression(m,relative,seed=9114+list(ORDER).index(key),n=36)
    s.put(dest/'done.json',dict(selection=s.get(src.parent/'selection.json')['label'],source=str(src),
        new=d['results'],previous=old,delay=noisy['results'],stress=stress,deployable=False))
    s.log('INDIVIDUAL TEST',key,d['results'],stress)
def render():
    lines=['# 七项双髋助力独立复测','',time.strftime('更新于 %Y-%m-%d %H:%M:%S。')+'各单项训练结束后，以冻结的候选配合快速停止模块复测。这里的分数不参与候选选择。','',
        '| 动作 | 版本 | 完成 | 步态保持 | 有效改善 | 相对零助力激活变化 | 延迟加噪步态保持 | 被动扰动 | 突变及连续切换 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in ORDER.items():
        data=read(OUTDIR/k/'done.json')
        if not data:
            lines.append(f'| {v} | 等待训练或复测 | — | — | — | — | — | — | — |')
            continue
        for key,version in [('previous','旧单项'),('new','本轮 '+data['selection'])]:
            x=data[key]
            if key=='new':
                y=data['stress']
                other=f"{data['delay']['gait_ok']}/8 | {y['passive']}/{y['n']} | {y['switch']+y['coast']}/42"
            else:other='— | — | —'
            val=x['mean_effort_change_pct']
            change=f'{val:+.3f}%' if val is not None else '无可比样本'
            lines.append(f"| {v} | {version} | {x['assisted_success']}/32 | {x['gait_ok']}/32 | {x['improved']}/32 | {change} | {other} |")
    lines+=['','每项使用相同的 32 个行走起点。肌肉激活平方均值的变化只计算零助力和助力都完成的配对。有效改善要求非零输出超过测量阈值、保持步态并降低激活。压力测试以合成被动腿和行走历史切换进行，旧版空白项未按这套扩展工况复测。仅供仿真，不可直接穿戴。','',
        '主队列进度与统一策略见[抑振训练进度与结果](抑振训练进度与结果.md)。']
    tmp=OUTDIR/'summary.tmp'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    for i in range(10):
        try:tmp.replace(ROOT/'七项单独复测.md');return
        except PermissionError:time.sleep(.2)
def monitor():
    print('Waiting for frozen individual candidates',flush=True)
    render()
    end=datetime(2027,1,1,18).timestamp()
    attempts={k:0 for k in ORDER}
    while time.time()<end-240:
        b=psutil.sensors_battery()
        if (ROOT/'STOP.request').exists() or (b and not b.power_plugged) or psutil.disk_usage(str(ROOT)).free<5*1024**3:break
        pending=[k for k in ORDER if attempts[k]<2 and not (OUTDIR/k/'done.json').exists()]
        if not pending:break
        ready=[k for k in pending if (ROOT/'checkpoints'/k/'finished.json').exists()]
        if ready and psutil.virtual_memory().available>2200*1048576:
            k=ready[0]
            attempts[k]+=1
            print('Independent check',k,flush=True)
            rc=subprocess.run([sys.executable,'-B','-X','utf8','-u',str(Path(__file__).resolve()),k],cwd=ROOT).returncode
            print('exit',k,rc,flush=True)
            render()
        elif not ready and read(ROOT/'queue_status.json').get('phase','').startswith(('all tests complete','tests complete','incomplete','error','stopped')):break
        else:time.sleep(30)
    render()
    print('Independent evaluation ended')
if __name__=='__main__':
    if len(sys.argv)==1:monitor()
    else:evaluate(sys.argv[1])
