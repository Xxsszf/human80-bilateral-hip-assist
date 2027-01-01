"""Only encode saved CPU rollouts; never run a controller or write a reference file."""
import os
import subprocess
import numpy as np
from .plan import ROOT, settings


def draw_frames(key,poses,velocities,ground,outcome):
    from render import build, mj, gaussian_filter1d, libc, ptr, tex, Image, ImageDraw, bold, regular, small
    from motions import terrain
    from training.plan import TASKS
    model=build(terrain(ground))
    d=mj.MjData(model)
    geometry=[]
    offset=0
    faces=[]
    for i in range(model.ngeom):
        if model.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH:continue
        mesh=model.geom_dataid[i]
        a,b=model.mesh_vertadr[mesh],model.mesh_faceadr[mesh]
        verts=model.mesh_vert[a:a+model.mesh_vertnum[mesh]]
        geometry.append((i,verts))
        faces.append(model.mesh_face[b:b+model.mesh_facenum[mesh]]+offset)
        offset+=len(verts)
    faces=np.ascontiguousarray(np.concatenate(faces),dtype=np.int32)
    track=gaussian_filter1d(poses[:,:3],12,axis=0)
    speed=gaussian_filter1d(-velocities[:,1],5)
    surface=ground.astype(np.float32)
    surface[:,3]=(surface[:,3]-surface[:,2])/(surface[:,1]-surface[:,0])
    output=np.empty((576,1024,3),np.uint8)
    title=settings(key)['title']
    for n,q in enumerate(poses):
        d.qpos[:]=q
        mj.mj_fwdPosition(model,d)
        camera=np.float32([0,track[n,1]+(.19 if key=='backward' else -.18),track[n,2]-.045,
                           -.30 if key=='stair_descent' else .37 if key in ('uphill','downhill') else .30,
                           .225,4.25,1070])
        feet=np.float32([(d.body('calcn_'+s).xpos+d.body('toes_'+s).xpos)*.5 for s in 'rl'])
        libc.background(ptr(output),ptr(tex),ptr(camera),ptr(feet),ptr(surface),len(surface))
        points=np.ascontiguousarray(np.concatenate([
            verts@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i] for i,verts in geometry]),dtype=np.float32)
        libc.bones(ptr(points),len(points),ptr(faces),len(faces))
        paths=np.ascontiguousarray(d.wrap_xpos,dtype=np.float32)
        libc.muscle(ptr(paths),ptr(d.ten_wrapadr),ptr(d.ten_wrapnum),model.ntendon)
        im=Image.fromarray(output)
        ui=ImageDraw.Draw(im,'RGBA')
        ui.rounded_rectangle((23,22,365,143),radius=9,fill=(8,20,34,228))
        ui.text((40,32),f'{TASKS.index(key)+1:02d}   {title}',font=bold,fill='#f3f7fc')
        ui.text((40,69),f'策略回放   ·   CPU MuJoCo   ·   {n/50:.2f} s',font=regular,fill='#e8c898')
        ui.text((40,101),f'前向速度  {speed[n]:+.2f} m/s    骨盆高度  {q[2]:.2f} m',font=small,fill='#cbdae6')
        ui.rectangle((41,131,345,133),fill='#364858')
        ui.rectangle((41,131,41+304*n/max(1,len(poses)-1),133),fill='#55d7c7')
        ui.rounded_rectangle((776,22,1002,64),radius=6,fill=(8,20,34,215))
        ui.text((790,33),'标准起点  ·  '+outcome,font=small,fill='#d0f1eb')
        yield im.tobytes()


def export(key,refine=False):
    import imageio_ffmpeg as ff
    folder=ROOT/key/('refined' if refine else 'run')
    tmp=folder/'replay.part.mp4'
    with np.load(folder/'rollout.npz',allow_pickle=False) as data:
        assert data['task'].item()==key and int(data['fps'])==50
        q,v,g=data['qpos'],data['qvel'],data['ground']
        result=data['outcome'].item()
    if not np.allclose(g,settings(key)['terrain']) or not len(q) or len(q)!=len(v):
        raise ValueError('回放轨迹与场景不符')
    cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s','1024x576','-r','50','-i','-','-an','-c:v','libx264','-preset','veryfast',
         '-crf','17','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for frame in draw_frames(key,q,v,g,result):
            p.stdin.write(frame)
        p.stdin.close()
        if p.wait()!=0:raise RuntimeError('视频编码失败')
    if ff.count_frames_and_secs(str(tmp))[0]!=len(q):raise RuntimeError('编码帧数不完整')
    os.replace(tmp,folder/'replay.mp4')
    print('策略回放',folder/'replay.mp4')

