from pathlib import Path
import os,sys,json,time
LAB=Path(os.environ.get('HIP_MOTION_LAB',r'D:\MyoSuite\work\motion_lab'))
SRC=Path(os.environ.get('HIP_ORIGINAL_RUNTIME','external_exoskeleton_runtime'))
RUN=LAB/'hip_assist_20261231'
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
sys.path[:0]=[str(SRC),str(LAB)]
import numpy as np,torch,psutil
torch.set_num_threads(1)
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
def put(path,data):
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for attempt in range(30):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt==29:raise
            time.sleep(.05+attempt*.01)
def get(path):return json.loads(path.read_text(encoding='utf-8-sig'))
SOURCE=SRC.parents[1]/'01_最终训练模型/01_当前助力PPO/助力PPO_第五轮_400毫秒历史_部署选中.pt'
def log(*args):
    print(time.strftime('%H:%M:%S'),*args,flush=True)

from datetime import datetime
END=datetime(2027,1,1,8,0).timestamp()
STOP=RUN/'STOP.request'
def check(margin=0):
    if time.time()+margin>=END or STOP.exists():raise InterruptedError('scheduled stop')
    b=psutil.sensors_battery()
    if b and not b.power_plugged:raise InterruptedError('unplugged')
    if psutil.disk_usage(str(RUN)).free < 5*1024**3:raise InterruptedError('disk space')
def save_pt(path,data):
    tmp=path.with_suffix('.part')
    torch.save(data,tmp);tmp.replace(path)
