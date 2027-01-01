from pathlib import Path
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import numpy as np, mujoco as mj, math, os, sys
from scipy.spatial.transform import Rotation
from scipy.optimize import root
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
here=Path(__file__).resolve().parent
lib=Path(r'D:\MyoSuite\.venv\Lib\site-packages\myo_sim\models')
xmlfile=Path(r'D:\MyoSuite\src\myosuite\myosuite\envs\myo\assets\leg\myolegs_with_torso.xml')
def build(objects=''):
    s=xmlfile.read_text(encoding='utf8')
    s=s.replace('../myo_sim/torso/', (lib/'legacy/torso').as_posix()+'/').replace('../myo_sim/',lib.as_posix()+'/')
    s='\n'.join(x for x in s.splitlines() if 'myosuite_scene.xml' not in x and 'name="terrain"' not in x)
    s=s.replace('<compiler meshdir=', '<option timestep="0.001"/><size memory="6M"/><compiler meshdir=').replace('<worldbody>','<worldbody>'+objects)
    s=s.replace('meshdir=\''+lib.as_posix()+'/',"meshdir='"+lib.as_posix()+'/')
    s=s.replace('<include file="'+(lib/'legacy/torso/assets/myotorso_rigid_chain.xml').as_posix()+'"/>','<frame euler="0 0 1.57"><include file="'+(lib/'legacy/torso/assets/myotorso_rigid_chain.xml').as_posix()+'"/></frame>')
    return mj.MjModel.from_xml_string(s,assets={'torso_lowpoly-v1.stl':(lib/'meshes/torso_lowpoly-v1.stl').read_bytes()})
if __name__=='__main__':
    m=build()
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    print(m.nq,m.nu,m.nmesh,m.mesh_facenum,d.body('calcn_r').xpos,d.body('calcn_r').xmat,d.ten_wrapadr.shape,d.wrap_xpos.shape)
    for j in range(15):print(m.joint(j).name,m.joint(j).range)
    for i in range(m.ngeom):
        if m.geom_type[i]==5+2:print(m.geom(i).name,d.geom(i).xpos)


