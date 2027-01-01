"""Shared configuration, probe artifact validation and queue state (no torch or CUDA)."""
import json
import os
from pathlib import Path
from contextlib import contextmanager
import math
import time

ROOT = Path(__file__).resolve().parents[1]
REFINE_ORDER = ('obstacle','stair_descent','downhill','variable_speed')
TASKS = ('rough_terrain', 'obstacle', 'stair_descent', 'backward',
         'start_stop', 'variable_speed', 'uphill', 'downhill')


def read(path):
    return path.read_text(encoding="utf-8-sig")


def get(path):
    return json.loads(read(path))


def put(path, obj):
    scratch = path.with_suffix(path.suffix + ".part")
    scratch.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                       encoding="utf-8")
    os.replace(scratch, path)


def plan():
    cfg = get(ROOT / "training_plan.json")
    if len(cfg['order']) != len(TASKS) or set(cfg['order']) != set(TASKS):
        raise ValueError("训练队列必须刚好包含全部八项，各一次")
    if not 1 <= cfg['pass_count'] <= cfg['max_validation_trials'] <= 8:
        raise ValueError("验证门槛无效")
    for name in ('minutes_per_task', 'validate_every_seconds',
                 'checkpoint_every_seconds', 'heldout_trials'):
        if not math.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f"参数无效 {name}")
    return cfg


def check_profile(key, profile):
    if key not in TASKS or profile['task'] != key:
        raise ValueError(f"硬件记录与任务不符 {key}")
    n = profile['recommended_envs']
    if type(n) is not int or not 1 <= n <= profile['max_safe_tested'] <= 16384:
        raise ValueError(f"推荐并行数无效 {key}")
    if (profile['rollout'], profile['minibatch'], profile['ppo_epochs']) != (32, 8192, 4):
        raise ValueError(f"探测配置与训练配置不一致 {key}")
    good = [x['envs'] for x in profile['measurements']
            if x.get('usable') and x.get('free_mib', 0) >= 1024 and x.get('sps', 0) > 0]
    if n not in good or max(good) != profile['max_safe_tested']:
        raise ValueError(f"没有匹配的通过记录 {key}")
    return n


def all_profiles(base=ROOT):
    if not (base/'results.json').is_file():
        raise ValueError("硬件探测尚未完成，缺少 results.json。未启动训练。")
    table = get(base/'results.json')
    by_name = {row['task']: row for row in table}
    if len(table) != 8 or set(by_name) != set(TASKS):
        raise ValueError("硬件探测汇总未包含全部八项")
    for k in TASKS:
        row = get(base/k/'hardware.json')
        if row != by_name[k]:
            raise ValueError(f"探测结果与汇总不一致 {k}")
        check_profile(k, row)
    return by_name


def settings(key):
    cfg = get(ROOT / key / "task.json")
    if (cfg['task'], cfg['reference'], cfg['physics_hz'], cfg['control_hz'],
        cfg['reference_hz']) != (key, "reference.npz", 1000, 100, 50):
        raise ValueError(f"动作配置或频率有误 {key}")
    return cfg


def status():
    cfg = plan()
    try:
        profiles = all_profiles()
    except (OSError, KeyError, ValueError, TypeError) as e:
        print("未就绪", str(e))
        profiles = {}
    for pos, key in enumerate(cfg['order'], 1):
        folder = ROOT / key
        report = folder / 'run' / 'summary.json'
        state = (get(report)['state'] if report.exists() else
                 '已有断点' if (folder/'run'/'latest.pt').exists() else '未开始')
        second=folder/'refined'/'summary.json'
        if second.exists():state+='  优化 '+get(second)['state']
        cap = profiles[key]['recommended_envs'] if profiles else '待探测'
        print(f"{pos:02d}  {settings(key)['title']}  {key:<16}  {cap}  {state}")
    return bool(profiles)


@contextmanager
def exclusive():
    """Use the same byte-range lock as probe.sweep and exclude duplicate launches."""
    import msvcrt
    with (ROOT / 'probe.lock').open('a+b') as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            raise RuntimeError("已有探测或训练正在使用这个工作区") from e
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def log(folder, obj):
    entry = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), **obj)
    with (folder/'metrics.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + '\n')

