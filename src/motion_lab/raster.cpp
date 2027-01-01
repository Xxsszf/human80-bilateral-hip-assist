#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
using namespace std;
struct V{
 float x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(float a)const{return {x*a,y*a,z*a};}
 float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 V unit()const{return *this*(1.f/sqrtf(max(1e-13f,dot(*this))));}
};
const int W=1024,H=576;
static V C,F,R,U;
static float focal;
static const V light=V{-.65f,.22f,1}.unit();
static unsigned char* rgb;
static const unsigned char *tex;
static float depth[H][W];
static V feet[2];
static V project(V a){
 V b=a-C; float d=b.dot(F);return {W*.5f+focal*b.dot(R)/d,H*.5f-focal*b.dot(U)/d,1.f/d};
}
static void put(int x,int y,V v){
 auto p=rgb+3*(y*W+x); p[0]=(unsigned char)min(255.f,max(0.f,v.x));
 p[1]=(unsigned char)min(255.f,max(0.f,v.y));p[2]=(unsigned char)min(255.f,max(0.f,v.z));
}
static void triangle(V a,V b,V c,V col){
 int xmin=max(0,(int)ceilf(min({a.x,b.x,c.x}))),xmax=min(W-1,(int)max({a.x,b.x,c.x}));
 int ymin=max(0,(int)ceilf(min({a.y,b.y,c.y}))),ymax=min(H-1,(int)max({a.y,b.y,c.y}));
 if(xmin>xmax||ymin>ymax)return;
 V u=b-a,v=c-a; float det=u.x*v.y-v.x*u.y;
 if(fabsf(det)<.0001f)return;
 float r=1.f/det;
 for(int y=ymin;y<=ymax;y++)for(int x=xmin;x<=xmax;x++){
 float s=((x-a.x)*v.y-(y-a.y)*v.x)*r,t=((y-a.y)*u.x-(x-a.x)*u.y)*r;
 if(s>=-.0001f&&t>=-.0001f&&s+t<=1.0001f){
 float d=a.z+u.z*s+v.z*t;
 if(d>depth[y][x]){depth[y][x]=d;put(x,y,col);}
 }}
}
extern "C" __declspec(dllexport) void background(unsigned char* out,unsigned char* texture,float *cam,V* foot,float* g,int n){
 rgb=out;tex=texture;feet[0]=foot[0];feet[1]=foot[1];
 float az=cam[3],el=cam[4];
 F={cosf(az)*cosf(el),-sinf(az)*cosf(el),-sinf(el)};
 R={-sinf(az),-cosf(az),0};U=R.cross(F);
 C=V{cam[0],cam[1],cam[2]}-F*cam[5];focal=cam[6];
 memset(depth,0,sizeof(depth));
 for(int y=0;y<H;y++){
 V base=F+U*((H*.5f-y)/focal);
 for(int x=0;x<W;x++){
 V ray=base+R*((x-W*.5f)/focal);
 V color=V{12,19,25};
 float near=60;int id=-1;bool face=false,side=false;
 bool deck=g[4]==1||g[4]==3||n==3;
 if(deck && ray.z<0){float t=(-.26f-C.z)/ray.z; if(t>0&&t<60){near=t;color=V{43,56,67}*min(1.f,7.f/t);depth[y][x]=1.f/t;}}
 float along=-C.y,dir=-ray.y;
 for(int i=0;i<n;i++){
 float* s=g+5*i;float a=s[0],b=s[1],z=s[2],slope=s[3];
 float t=(z+(along-a)*slope-C.z)/(ray.z-dir*slope);
 float f=along+t*dir;
 float limit=s[4]==4?.56f:deck?1.08f:100.f;
 if(t>.15f&&t<near&&f>=a&&f<=b&&fabsf(C.x+t*ray.x)<limit){near=t;id=i;face=side=false;}
 if(deck||s[4]==4){
 float tx=(-limit-C.x)/ray.x,fx=along+tx*dir,ht=C.z+tx*ray.z;
 if(tx>.15f&&tx<near&&fx>=a&&fx<=b&&ht<z+(fx-a)*slope&&ht>=(deck?-.26f:0.f)){near=tx;id=i;face=side=true;}
 }
 if(i>0){
 float prev=g[(i-1)*5+2]+g[(i-1)*5+3]*(g[(i-1)*5+1]-g[(i-1)*5]);
 if(s[4]==4)prev=0;
 if(fabsf(prev-z)>.0005f){
 float tv=(a-along)/dir,hh=C.z+tv*ray.z;
 if(tv>.15f&&tv<near&&hh>=min(prev,z)&&hh<=max(prev,z)&&fabsf(C.x+tv*ray.x)<limit){near=tv;id=i;face=true;side=false;}
 }}
 }
 if(id>=0){
 V p=C+ray*near;
 depth[y][x]=1.f/near;
 float *s=g+5*id;
 int i=(int)(p.x*182-p.y*51+20000)&511;
 int j=(int)(-p.y*182-p.x*51+20000)&511;
 auto pixel=tex+3*(j*512+i);
 color={float(pixel[0]),float(pixel[1]),float(pixel[2])};
 if(s[4]==3)color=color*(id%2?.86f:1.08f);
 color={color.x*.85f,color.y*.69f,color.z*.58f};if(face)color=color*(side?.49f:.64f);
 float edge=-p.y-s[0];
 if(s[4]>=1&&!face&&edge<.012f&&fabsf(p.x)<1.08f)color={227,185,119};
 if(s[4]==4)color=face?V{187,80,30}:V{255,169,68};
 if(deck&&!face&&fabsf(fabsf(p.x)-1.08f)<.014f)color={235,187,114};
 float shadow=0;
 for(auto foot:feet){
 float dx=p.x-foot.x,dy=p.y-foot.y;
 float h=max(0.f,foot.z-p.z);
 shadow+=.55f/(1+dx*dx*225+dy*dy*48+h*h*95);
 }
 color=color*(min(1.1f,1.06f/(1+max(0.f,near-4)*.061f))*(1.f-min(.76f,shadow)));
 if(near>11)color=color*max(.03f,1-(near-11)*.068f);
 }
 put(x,y,color);
 }}
}
extern "C" __declspec(dllexport) void bones(V* verts,int nv,int* faces,int nf){
 static vector<V> scr;scr.resize(nv);
 for(int i=0;i<nv;i++)scr[i]=project(verts[i]);
 for(int i=0;i<nf;i++){
 int a=faces[3*i],b=faces[3*i+1],c=faces[3*i+2];
 V e=scr[b]-scr[a],f=scr[c]-scr[a];
 if(e.x*f.y-e.y*f.x>=0)continue;
 V normal=(verts[b]-verts[a]).cross(verts[c]-verts[a]).unit();
 float k=.39f+.41f*max(0.f,light.dot(normal))+.34f*max(0.f,-F.dot(normal));
 triangle(scr[a],scr[b],scr[c],V{248,244,221}*k);
 }}
extern "C" __declspec(dllexport) void muscle(V* paths,int* index,int* count,int n){
 for(int j=0;j<n;j++)for(int s=1;s<count[j];s++){
 V a=project(paths[index[j]+s-1]),b=project(paths[index[j]+s]),v=b-a;
 float r=max(1.f,.0056f*focal*a.z),len=1.f/max(.00001f,v.x*v.x+v.y*v.y);
 for(int y=max(0,int(min(a.y,b.y)-r-1));y<=min(H-1,int(max(a.y,b.y)+r+1));y++)
 for(int x=max(0,int(min(a.x,b.x)-r-1));x<=min(W-1,int(max(a.x,b.x)+r+1));x++){
 float t=min(1.f,max(0.f,((x-a.x)*v.x+(y-a.y)*v.y)*len));
 float dx=x-a.x-v.x*t,dy=y-a.y-v.y*t;
 float l=(dx*dx+dy*dy)/(r*r);
 if(l>1)continue;
 float d=a.z+v.z*t+.0056f*sqrtf(1-l)*a.z*a.z;
 if(d>depth[y][x]){
 depth[y][x]=d;
 float k=.50f+.55f*sqrtf(1-l)-.18f*dy/r;
 put(x,y,V{236,60,66}*k+V{14,19,15}*(k*k));
 }
 }
 }}


