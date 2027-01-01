from shared import *
from evaluation_fix import stable_measure
from stop_guard import CALIBRATION,CalibratedGuard
def main():
    install_calibrated_observer()
    key='rough_terrain'
    m=actor(CALIBRATION.parent/'diagnostic_rough'/'candidate.pt')
    e=build_env(key)
    sensor=CalibratedGuard(1,'cpu')
    folder='followup/rough_seed_holdout'
    out=ROOT/folder
    out.mkdir(exist_ok=True,parents=True)
    result=stable_measure(e,m,sensor,'test')
    put(out/'walking.json',result)
    log('ROUGH WALK',result['results'])
    trial=regression(m,folder,seed=421002,n=36)
    log('ROUGH FRESH STOP',trial)
if __name__=='__main__':main()
