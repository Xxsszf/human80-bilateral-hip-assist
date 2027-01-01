"""Render existing synchronized pose recordings without running a policy."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
LAB = RUN.parent
PRIOR = LAB / 'hip_assist_20261231'
sys.path.insert(0, str(LAB))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from scipy.ndimage import gaussian_filter1d
from render import build, libc, mj, ptr, tex
from motions import terrain

TASKS = {
    'start_stop': '起步与停止',
    'variable_speed': '变速行走',
    'backward': '倒退行走',
    'stair_descent': '下楼梯',
    'uphill': '上坡',
    'downhill': '下坡',
    'rough_terrain': '崎岖地面',
}
W, H, FPS = 1600, 900, 50
NAVY, PANEL, LINE = '#0e1826', '#142438', '#34485d'
WHITE, MUTED, GOLD, BLUE = '#edf4fb', '#a6b9ca', '#ffbd72', '#72d8e8'

@lru_cache(maxsize=None)
def font(size, bold=False):
    path = 'C:/Windows/Fonts/msyh' + ('bd' if bold else '') + '.ttc'
    return ImageFont.truetype(path, size)

def label(draw, xy, text, size=24, color=WHITE, bold=False, anchor=None):
    draw.text(xy, text, font=font(size,bold), fill=color, anchor=anchor)

def index(key):
    return list(TASKS).index(key) + 1

def clip_path(key):
    return HERE / f'{index(key):02d}_{TASKS[key]}.mp4'

class SceneView:
    def __init__(self, key, surface):
        self.key = key
        self.model = build(terrain(surface))
        self.state = mj.MjData(self.model)
        self.image = np.empty((576, 1024, 3), np.uint8)
        self.geometry = []
        faces = []
        offset = 0
        for geom in range(self.model.ngeom):
            if self.model.geom_type[geom] != mj.mjtGeom.mjGEOM_MESH:
                continue
            mesh = self.model.geom_dataid[geom]
            v = self.model.mesh_vertadr[mesh]
            f = self.model.mesh_faceadr[mesh]
            vertices = self.model.mesh_vert[v:v + self.model.mesh_vertnum[mesh]]
            self.geometry.append((geom, vertices))
            faces.append(self.model.mesh_face[f:f + self.model.mesh_facenum[mesh]] + offset)
            offset += len(vertices)
        self.faces = np.ascontiguousarray(np.concatenate(faces), dtype=np.int32)
        self.surface = np.ascontiguousarray(surface, dtype=np.float32)
        self.surface[:,3] = (self.surface[:,3]-self.surface[:,2]) / (self.surface[:,1]-self.surface[:,0])

    def draw(self, pose, track):
        self.state.qpos[:] = pose
        mj.mj_fwdPosition(self.model, self.state)
        az = -.30 if self.key == 'stair_descent' else .37 if self.key in ('uphill','downhill') else .30
        offset = .19 if self.key == 'backward' else -.18
        camera = np.float32([0, track[1]+offset, track[2]-.045, az, .225, 4.25, 1070])
        feet = np.float32([(self.state.body('calcn_'+s).xpos+self.state.body('toes_'+s).xpos)*.5 for s in 'rl'])
        libc.background(ptr(self.image), ptr(tex), ptr(camera), ptr(feet), ptr(self.surface), len(self.surface))
        points = np.ascontiguousarray(np.concatenate([
            verts @ self.state.geom_xmat[geom].reshape(3,3).T + self.state.geom_xpos[geom]
            for geom,verts in self.geometry
        ]), dtype=np.float32)
        libc.bones(ptr(points), len(points), ptr(self.faces), len(self.faces))
        wraps = np.ascontiguousarray(self.state.wrap_xpos, dtype=np.float32)
        libc.muscle(ptr(wraps), ptr(self.state.ten_wrapadr), ptr(self.state.ten_wrapnum), self.model.ntendon)
        return Image.fromarray(self.image).resize((758,426), Image.Resampling.BILINEAR)

def load_pair(key):
    new = RUN/'final'/key/'standard.npz'
    old = PRIOR/'assist'/'test'/'special'/key/'standard.npz'
    with np.load(new,allow_pickle=False) as a, np.load(old,allow_pickle=False) as b, np.load(LAB/key/'reference.npz',allow_pickle=False) as g:
        assert int(a['hz'])==int(b['hz'])==FPS and int(a['pose_hz'])==int(b['pose_hz'])==2*FPS
        n = len(a['assisted'])
        left, right = b['qpos_zero'][0:2*n:2], a['qpos_assist'][0:2*n:2]
        control, assist = b['zero'], a['assisted']
        surface = g['ground'].copy()
    assert n==len(left)==len(right)==len(control) and np.array_equal(left[0],right[0])
    assert np.all(control[:,4:6]==0) and np.isfinite(assist).all()
    return left, right, control, assist, surface

def clip_frames(key, indices=None):
    q0,q1,zero,assist,surface=load_pair(key)
    n=len(q0)
    # Use one camera path for the two views, so relative differences remain visible.
    track=gaussian_filter1d((q0[:,:3]+q1[:,:3])*.5,12,axis=0)
    view=SceneView(key,surface)
    wave=assist[:,4:6]
    effort=(assist[:,14].mean()/zero[:,14].mean()-1.)*100
    background=Image.new('RGB',(W,H),NAVY)
    d=ImageDraw.Draw(background)
    label(d,(32,24),f'{index(key):02d}  {TASKS[key]}',38,bold=True)
    label(d,(34,80),'七场景统一双髋策略 · 同一起点配对回放',21,MUTED)
    label(d,(1568,46),'MuJoCo 仿真',24,BLUE,bold=True,anchor='ra')
    d.line((32,120,1568,120),fill=LINE,width=2)
    for x,title,color in [(32,'零助力',MUTED),(810,'统一双髋助力',BLUE)]:
        d.rounded_rectangle((x,135,x+758,622),radius=14,fill=PANEL,outline=LINE,width=2)
        label(d,(x+18,150),title,24,color,bold=True)
    ytop,ymid,ybot=687,744,801
    x0,x1=115,1120
    d.rounded_rectangle((32,643,1150,864),radius=14,fill=PANEL)
    label(d,(52,657),'已施加的髋屈伸力矩',21,bold=True)
    for y,value in [(ytop,'+3'),(ymid,'0'),(ybot,'−3')]:
        d.line((x0,y,x1,y),fill=LINE,width=2 if y==ymid else 1)
        label(d,(100,y),value,15,MUTED,anchor='rm')
    for j,color in enumerate((GOLD,BLUE)):
        xs=np.linspace(x0,x1,n)
        ys=ymid-np.clip(wave[:,j],-3.,3.)*(ymid-ytop)/3.
        d.line(list(zip(xs,ys)),fill=color,width=2)
    label(d,(x0,816),'0 秒',16,MUTED)
    label(d,(x1,816),f'{n/FPS:.2f} 秒',16,MUTED,anchor='ra')
    label(d,(54,833),'符号表示力矩方向',16,MUTED)
    d.rounded_rectangle((1167,643,1568,864),radius=14,fill=PANEL)
    label(d,(1192,659),'当前助力',21,bold=True)
    label(d,(1192,699),'右髋',21,GOLD)
    label(d,(1192,737),'左髋',21,BLUE)
    label(d,(1192,815),f'此起点整段激活变化  {effort:+.2f}%',18,MUTED)
    for i in range(n) if indices is None else indices:
        a,b,center=q0[i],q1[i],track[i]
        frame=background.copy()
        frame.paste(view.draw(a,center),(32,195))
        frame.paste(view.draw(b,center),(810,195))
        draw=ImageDraw.Draw(frame)
        label(draw,(770,155),f'{-zero[i,19]:+.2f} m/s',19,MUTED,anchor='ra')
        label(draw,(1547,155),f'{-assist[i,19]:+.2f} m/s',19,MUTED,anchor='ra')
        label(draw,(1568,84),f'{i/FPS:05.2f} / {n/FPS:.2f} 秒',20,MUTED,anchor='ra')
        cursor=x0+(x1-x0)*i/max(1,n-1)
        draw.line((cursor,ytop,cursor,ybot),fill=WHITE,width=2)
        for j,color in enumerate((GOLD,BLUE)):
            y=ymid-wave[i,j]*(ymid-ytop)/3.
            draw.ellipse((cursor-4,y-4,cursor+4,y+4),fill=color,outline=NAVY,width=1)
            label(draw,(1539,697+j*38),f'{wave[i,j]:+.2f} N·m',23,color,anchor='ra')
        draw.rectangle((32,879,32+1536*i/max(1,n-1),882),fill=BLUE)
        yield frame

def encode(path,frames):
    tmp=path.with_name(path.stem+'.part.mp4')
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','rawvideo',
        '-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264',
        '-preset','veryfast','-crf','18','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    count=0
    with subprocess.Popen(command,stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW) as process:
        for frame in frames:
            process.stdin.write(frame.tobytes())
            count+=1
        process.stdin.close()
        if process.wait()!=0:raise RuntimeError(f'encoding failed for {path.name}')
    actual,seconds=imageio_ffmpeg.count_frames_and_secs(str(tmp))
    if actual!=count or not count:raise RuntimeError(f'frame verification failed for {path.name}: {actual}/{count}')
    os.replace(tmp,path)
    return dict(file=path.name,frames=count,duration_s=round(count/FPS,2),bytes=path.stat().st_size)

def render_clip(key):
    return key,encode(clip_path(key),clip_frames(key))

def export_all():
    import psutil
    jobs=4 if psutil.virtual_memory().available>=3600*1024**2 else 2
    completed={}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(render_clip,key) for key in TASKS]
        for future in as_completed(futures):
            key,result=future.result()
            completed[key]=result
            print(key,result,flush=True)
    rows=[completed[key] for key in TASKS]
    manifest=HERE/'clips.ffconcat'
    manifest.write_text('ffconcat version 1.0\n'+''.join("file '"+r['file']+"'\n" for r in rows),encoding='utf-8')
    total=HERE/'00_七场景双髋助力对照.mp4'
    tmp=HERE/'overview.part.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0',
        '-i',str(manifest),'-map','0:v:0','-c','copy','-movflags','+faststart',str(tmp)],
        check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    count,seconds=imageio_ffmpeg.count_frames_and_secs(str(tmp))
    assert count==sum(r['frames'] for r in rows)
    os.replace(tmp,total)
    stamp=0
    for key,row in zip(TASKS,rows):
        row.update(task=key,title=TASKS[key],start_s=round(stamp/FPS,2))
        stamp+=row['frames']
    (HERE/'回放索引.json').write_text(json.dumps(dict(overview=total.name,frames=count,duration_s=stamp/FPS,
        resolution=[W,H],fps=FPS,clips=rows),ensure_ascii=False,indent=2),encoding='utf-8')
    print('OVERVIEW',total.name,count,round(count/FPS,2),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='preview':
        frame=next(clip_frames('stair_descent',[205]))
        frame.save(HERE/'预览_下楼梯.jpg',quality=93)
    else:export_all()
