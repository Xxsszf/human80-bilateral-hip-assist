from motions import *
import ctypes as ct
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
import time,subprocess
libc=ct.CDLL(str(here/'raster.dll'))
def ptr(a):return ct.c_void_p(a.ctypes.data)
for fn in (libc.background,libc.bones,libc.muscle):fn.restype=None
tex=np.array(Image.open(lib/'scene/floor0.png').convert('RGB').resize((512,512)))
def font(n,bold=False):return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',n)
bold,regular,small=font(23,True),font(16),font(14)
tag=['慢行   →   加速   →   减速','面朝右侧  ·  连续后退','静止   →   行走   →   停稳   →   再起步','5 级  ·  级高 10 cm  ·  踏深 30 cm','平地接坡道  ·  坡度 +7°','坡道接平地  ·  坡度 −7°','不等高落脚面  ·  高差 1.5–2.9 cm','单个横杆  ·  高 8 cm  ·  厚 8 cm']
def main(k,test=False):
    t0=time.time()
    folder=here/names[k]
    arr=np.load(folder/'reference.npz')
    Q=arr['qpos'];V=arr['qvel']
    m=build()
    d=mj.MjData(m)
    faces=[]; vv=[]; ii=[]; off=0
    for i in range(m.ngeom):
        if m.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH:continue
        mid=m.geom_dataid[i]
        a=m.mesh_vertadr[mid];b=m.mesh_faceadr[mid]
        pts=m.mesh_vert[a:a+m.mesh_vertnum[mid]]
        vv.append(pts)
        ii.append(i)
        faces.append(m.mesh_face[b:b+m.mesh_facenum[mid]]+off);off+=len(pts)
    faces=np.ascontiguousarray(np.concatenate(faces),dtype=np.int32)
    target=gaussian_filter1d(Q[:,:3],12,axis=0)
    speed=gaussian_filter1d(-V[:,1],5)
    ground=arr['ground'].astype(np.float32)
    ground[:,3]=(ground[:,3]-ground[:,2])/(ground[:,1]-ground[:,0])
    out=np.empty((576,1024,3),np.uint8)
    def draw(n):
        d.qpos[:]=Q[n]
        mj.mj_fwdPosition(m,d)
        cam=np.float32([0,target[n,1]+(.19 if k==1 else -.18),target[n,2]-.045,(-.30 if k==3 else .37 if k in [4,5] else .30),.225,4.25,1070])
        feet=np.float32([(d.body('calcn_'+s).xpos+d.body('toes_'+s).xpos)*.5 for s in 'rl'])
        libc.background(ptr(out),ptr(tex),ptr(cam),ptr(feet),ptr(ground),len(ground))
        points=np.ascontiguousarray(np.concatenate([v@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i] for i,v in zip(ii,vv)]),dtype=np.float32)
        libc.bones(ptr(points),len(points),ptr(faces),len(faces))
        paths=np.ascontiguousarray(d.wrap_xpos,dtype=np.float32)
        libc.muscle(ptr(paths),ptr(d.ten_wrapadr),ptr(d.ten_wrapnum),m.ntendon)
        img=Image.fromarray(out)
        draw=ImageDraw.Draw(img,'RGBA')
        draw.rounded_rectangle((23,22,357,146),radius=9,fill=(8,20,34,228))
        draw.text((40,34),f'{k+1:02d}   {titles[k]}',font=bold,fill='#f3f7fc')
        draw.text((40,71),tag[k],font=regular,fill='#e8c898')
        draw.text((40,104),f'前向速度  {speed[n]+0.00001:+.2f} m/s    骨盆高度  {Q[n,2]:.2f} m',font=small,fill='#cbdae6')
        draw.rectangle((41,134,338,136),fill='#364858')
        draw.rectangle((41,134,41+297*n/(len(Q)-1),136),fill='#55d7c7')
        draw.rounded_rectangle((803,23,998,62),radius=6,fill=(8,20,34,210))
        draw.text((816,32),f'运动学参考    {n/50:05.2f} / {len(Q)/50:.2f} s',font=small,fill='#d0f1eb')
        return img
    if test:
        draw(int(len(Q)*(.49 if k!=7 else .432))).save(here/f'p{k}.png')
        return
    prog=[ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1024x576','-r','50','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'reference.mp4')]
    p=subprocess.Popen(prog,stdin=subprocess.PIPE,creationflags=0x00004000)
    for n in range(len(Q)):p.stdin.write(draw(n).tobytes())
    p.stdin.close()
    assert p.wait()==0
    print(names[k],len(Q),round(time.time()-t0,1),'seconds',flush=True)
if __name__=='__main__':
    for k in range(8) if len(sys.argv)==1 else map(int,sys.argv[1:]):main(k,'TEST' in os.environ)


