from context_hip import *
from history_torque_ppo import *
from angle_torque_ppo_train import COLUMNS
policy=HistoryPolicy()
policy.load_state_dict(torch.load(SOURCE,map_location='cpu',weights_only=True)['model_state_dict'])
policy.eval()
walk=HistoryEnvironment(Walking())
report=RUN/'original_eval'
report.mkdir(parents=True,exist_ok=True)
log('model',walk.env.correction_metadata,walk.qa,walk.va)
put(report/'setup.json',dict(model=walk.env.correction_metadata,columns=COLUMNS,hip_qpos=walk.qa.tolist(),hip_dofs=walk.va.tolist(),hardware=False))
for phase in TEST_PHASES:
    b=walk.baseline(phase)
    log('zero',phase,b['completed'],b['pelvis_rmse_m'],b['activation_sq'])
    np.savez_compressed(report/f'zero_{phase}.npz',trace=walk.baselines[phase]['trace'])
r=evaluate(walk,policy,TEST_PHASES,report,'original',heldout=True)
put(report/'results.json',r)
log('ORIGINAL',r['summary'],r['decision'])
