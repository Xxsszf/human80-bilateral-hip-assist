"""Visualize the recorded two-hinge passive disturbance. No simulation is rerun."""
import math
import numpy as np
from PIL import Image, ImageDraw
from export_saved_replays import HERE,RUN,W,H,FPS,NAVY,PANEL,LINE,MUTED,WHITE,GOLD,BLUE,label,encode

def read_case():
    with np.load(RUN/'repro_09.npz',allow_pickle=False) as old, np.load(RUN/'final'/'case_9.npz',allow_pickle=False) as new:
        orig=old['legacy']
        now=new['assisted']
        assert np.array_equal(orig[:,0],now[:,0])
        assert np.array_equal(old['zero'],new['baseline'])
    assert len(orig)==len(now)==8*FPS
    return orig,now

def leg(draw,x,y,angle,color):
    length=246
    end=(x-length*math.sin(angle),y+length*math.cos(angle))
    draw.line((x,y,x,y+length),fill='#466078',width=2)
    draw.line((x,y,*end),fill=color,width=15)
    draw.ellipse((x-12,y-12,x+12,y+12),fill=WHITE,outline=color,width=4)
    draw.ellipse((end[0]-13,end[1]-13,end[0]+13,end[1]+13),fill=color,outline=NAVY,width=3)

def frames():
    original,final=read_case()
    n=len(original)
    canvas=Image.new('RGB',(W,H),NAVY)
    d=ImageDraw.Draw(canvas)
    label(d,(32,24),'08  原振荡工况复测',38,bold=True)
    label(d,(33,80),'被动腿模型示意 · 工况 9 · 传感器延迟 40 ms · 同一初始扰动',21,MUTED)
    label(d,(1568,50),'MuJoCo 仿真',24,BLUE,bold=True,anchor='ra')
    d.line((32,120,1568,120),fill=LINE,width=2)
    configs=[(32,original,'原统一策略'),(810,final,'本轮统一模型')]
    for x,data,title in configs:
        d.rounded_rectangle((x,137,x+758,570),radius=15,fill=PANEL,outline=LINE,width=2)
        d.rounded_rectangle((x,590,x+758,864),radius=15,fill=PANEL)
        label(d,(x+20,155),title,25,bold=True)
        label(d,(x+202,209),'右髋',19,GOLD,anchor='ma')
        label(d,(x+551,209),'左髋',19,BLUE,anchor='ma')
        label(d,(x+21,606),'实际髋力矩  N·m',21,bold=True)
        ymid=718
        for y,text in [(650,'+3'),(718,'0'),(786,'−3')]:
            d.line((x+61,y,x+728,y),fill=LINE,width=2 if y==ymid else 1)
            label(d,(x+45,y),text,15,MUTED,anchor='rm')
        ids=np.arange(n)
        for j,color in enumerate((GOLD,BLUE)):
            t=x+61+667*ids/(n-1)
            y=ymid-data[:,7+j]*(68/3)
            d.line(list(zip(t,y)),fill=color,width=2)
        rms=float(np.sqrt(np.mean(data[-100:,7:9]**2)))
        label(d,(x+22,820),f'最后两秒力矩均方根  {rms:.3f} N·m',18,MUTED)
    for i in range(n):
        image=canvas.copy()
        draw=ImageDraw.Draw(image)
        label(draw,(1568,85),f'{original[i,0]:05.2f} / 8.00 秒',20,MUTED,anchor='ra')
        for x,data,_ in configs:
            leg(draw,x+202,266,data[i,1],GOLD)
            leg(draw,x+551,266,data[i,2],BLUE)
            now=x+61+667*i/(n-1)
            draw.line((now,650,now,786),fill=WHITE,width=2)
            for j,color in enumerate((GOLD,BLUE)):
                y=718-data[i,7+j]*(68/3)
                draw.ellipse((now-4,y-4,now+4,y+4),fill=color,outline=NAVY,width=1)
            label(draw,(x+731,608),f'{data[i,7]:+.2f}  /  {data[i,8]:+.2f}',20,MUTED,anchor='ra')
        draw.rectangle((32,879,32+1536*i/(n-1),882),fill=BLUE)
        yield image

if __name__=='__main__':
    print(encode(HERE/'08_振荡工况新旧对照.mp4',frames()),flush=True)
