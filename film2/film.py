"""film5.py: timed to the narration (cues.json). From the whole Earth down to the waves in the eye of Typhoon Ampil, 16 August 2024, and up again while the storm passes.
Himawari-9 (Earth at 23:10 GMT; storm every 2.5 to 5 minutes, 22:18 to 05:30 GMT) and Sentinel-2A (10 m, 01:16:51 GMT). One clock runs the whole way. The sharp Sentinel
picture is turned about the eye at the speed measured from Himawari, so it agrees with the clock. Swell: deep-water wave physics, direction measured between Sentinel's bands.
  python film5.py --part I N | --at t t ... [--scale .5]"""
import json,os,sys
from functools import lru_cache
import cv2,numpy as np
from pyproj import Transformer
D=os.environ.get('EYE_KIT') or os.path.join(os.path.dirname(os.path.abspath(__file__)),'kit');W,H,FPS,DUR=1080,1920,30,0.;f32=np.float32
def sm(x,a,b):t=np.clip((np.asarray(x,dtype=np.float64)-a)/(b-a),0,1);return t*t*(3-2*t)
Z_=np.load(f'{D}/field.npz');J=int(Z_['j']);CK=json.load(open(f'{D}/clock.json'));T=np.array(CK['t']);C=np.array(CK['c']);CR=C[J];HF=Z_['h'].astype(f32);FL=Z_['fl'].astype(f32);LEAN=.807;T0=T[J]
P=np.array([464460.-470000,-(3731740.-3735000)])/1000+np.array([.25,-.35]);EYE=np.array([.2,12.4])
# ---- one clock (minutes of storm a second of film) and one zoom (log of the view height in km), both smooth
Q=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'cues.json')));A_,B_,L_,G_,S_,X_,C_,W_,I_,END_=[Q[k] for k in('ampil','britain','hole','around','inside','house','stops','other','quiet','card')];DUR=END_+.6;XF=.55;TL=S_+1.75;L_+=1.1;X_-=.5;O_=X_+9
tt=np.arange(0,DUR+2.2,1/240)
def keys(k):from scipy.interpolate import PchipInterpolator as I;a=np.array(k);return I(a[:,0],a[:,1])(np.clip(tt,a[0,0],a[-1,0]))
lk=lambda K:keys([(a,np.log(b)) for a,b in K])
RATE=np.exp(lk([(0,12.2),(L_-1.2,12.2),(L_+.8,5.),(S_-.3,5.),(S_+1.2,.35),(S_+1.7,.083),(O_,.083),(O_+.7,1.5),(O_+1.6,16),(DUR+2,16)]))
HR=np.r_[0,np.cumsum(RATE)[:-1]]/240/60;HR+=T0-np.interp(TL,tt,HR)
LV=lk([(0,14800),(.9,12500),(A_+.9,4700),(A_+3.4,4100),(B_-.9,3850),(B_+1.6,3600),(L_-1.2,3400),(L_+.9,212),(G_,204),(S_-.35,192),(S_+1.35,5.9),(S_+2.2,5.3),(O_+.05,5.),(O_+1.75,215),(DUR+2,262)])
SYK=keys([(0,330),(.9,360),(A_+1.2,455),(B_-.8,470),(B_+1.,455),(L_-1.2,440),(L_-.1,60),(DUR+2,0)])                  # how far down the frame the storm sits, so Japan clears the words
g=np.exp(-.5*(np.arange(-240,241)/60.)**2);g/=g.sum();SM=lambda q,w:np.convolve(np.pad(q,240,'edge'),(lambda z:z/z.sum())(np.exp(-.5*(np.arange(-240,241)/w)**2)),'valid');LV=SM(LV,45.);SYK=SM(SYK,60.)
# ---- the explainer: one fixed place that the eye passes almost straight over, from the start of the pictures
import threading
class Seg(threading.local):
    v='A'
    def __getitem__(s,i):return s.v
    def __setitem__(s,i,v):s.v=v
SEG=Seg();HB=keys([(X_,22.6),(C_-.75,23.5),(C_+.45,24.75),(W_-.2,27.4),(W_+.7,28.),(I_,28.75),(DUR+2,30.4)]);HB=SM(HB,32.)
simh=lambda t:float(min(np.interp(t,tt,HR if SEG[0]=='A' else HB),T[-1]-.01))
def hv(t):return float(np.exp(np.interp(t,tt,LV))) if SEG[0]=='A' else 300.-10*float(sm(t,X_,DUR))
def rel_(h):return np.array([np.interp(h,T,C[:,i]) for i in(0,1)])
SPOT=EYE+rel_(25.7)-CR
def cam(t):
    v=hv(t)
    if SEG[0]=='B':return SPOT+np.array([2.,-.040*v]),v,0.
    r=rel_(simh(t));w=float(sm(np.log(v),np.log(24),np.log(125)));up=float(sm(t,O_-.2,O_+1.5));e=EYE+(r-CR);c=P+(e*(1-up)+(P+(EYE-P)*.55)*up-P)*w                     # going up it stays over the landing place
    return c+np.array([0,-.058*min(v,2600)*float(sm(np.log(v),np.log(40),np.log(130)))*(1-.6*up)]),v,np.radians(24*float(sm(t,S_-.7,S_+1.9)*(1-sm(t,O_-.1,O_+1.9))))
# ---- the storm's turn, degrees a minute against distance from the eye (km), measured from Himawari
TR=np.array([0,5,11,17,23.5,31,42,60,85,125,185,400.]);TW=np.array([2.0,1.96,1.84,1.59,1.23,1.05,.88,.64,.46,.42,.26,.1])
def turn(x,y,r,dt):
    """Where the piece of cloud now at x, y was in the Sentinel picture dt minutes away."""
    dx,dy=x-f32(EYE[0]+r[0]-CR[0]),y-f32(EYE[1]+r[1]-CR[1]);th=np.interp(np.hypot(dx,dy),TR,np.radians(TW)*dt).astype(f32);c,s=np.cos(th),np.sin(th);return dx*c-dy*s+f32(EYE[0]),dx*s+dy*c+f32(EYE[1])
@lru_cache(None)
def HFA():
    y,x=np.mgrid[0:HF.shape[0],0:HF.shape[1]].astype(f32);q=np.hypot(x*.5+HX-(EYE[0]-CR[0]),y*.5+HY-(EYE[1]-CR[1]));i=np.minimum((q/2).astype(int),199);m=np.bincount(i.ravel(),HF.ravel(),200)/np.maximum(np.bincount(i.ravel(),minlength=200),1);return np.interp(q,np.arange(200)*2+1,m).astype(f32)
F=H*.91
@lru_cache(None)
def img(n,flag=cv2.IMREAD_UNCHANGED):return cv2.imread(f'{D}/{n}',flag)
S={ 's40':(300+40*.04-470,-(3900-1400*.04-3735),.04),'s20':(399.96+900*.02-470,-(3800.04-2000*.02-3735),.02),'s10':(399.96+(6450-1250)*.01-470,-(3800.04-(6830-1800)*.01-3735),.01)}
S['s40']=(300+1000*.04-470,-(3900-1400*.04-3735),.04)
def samp(a,x,y,x0,y0,d,b=0,i=cv2.INTER_CUBIC):return cv2.remap(a,((x-x0)/d-.5).astype(f32),((y-y0)/d-.5).astype(f32),i,borderMode=cv2.BORDER_REPLICATE if b is None else cv2.BORDER_CONSTANT,borderValue=0 if b is None else b)
@lru_cache(None)
def pyr(n):
    a=img(n+'.png').astype(f32);o=[a]
    for _ in range(3):o.append(cv2.resize(o[-1],(o[-1].shape[1]//2,o[-1].shape[0]//2),interpolation=cv2.INTER_AREA))
    m=cv2.erode((a>0).astype('u1'),np.ones((9,9)));m[:2]=m[-2:]=0;m[:,:2]=m[:,-2:]=0;q=max(1,int(round(.32/S[n][2])));m=cv2.resize(m.astype(f32),None,fx=1/q,fy=1/q,interpolation=cv2.INTER_AREA);m=np.pad(m,1)[:,:];d=cv2.distanceTransform((m>.98).astype('u1'),cv2.DIST_L2,5)[1:-1,1:-1]*S[n][2]*q
    return o,d,S[n][2]*q
def tex(n,x,y,fp,a0=None):
    o,_,_=pyr(n);x0,y0,d=S[n];l=float(np.clip(np.log2(max(np.median(fp)/d,1e-3)),0,3));i=int(l);u=l-i;v=samp(o[i] if a0 is None or i else a0,x,y,x0,y0,d*2**i)
    if u>.01 and i<3:v=v*(1-u)+samp(o[i+1],x,y,x0,y0,d*2**(i+1))*u
    return v
@lru_cache(None)
def clmask():return cv2.GaussianBlur(sm(pyr('s40')[0][2],2600,5200).astype(f32),(0,0),2.2)
def cover(n,x,y,feather):_,d,q=pyr(n);x0,y0,_=S[n];return sm(samp(d,x,y,x0,y0,q,i=cv2.INTER_LINEAR),0,feather).astype(f32)
# ---- himawari, storm-relative half-kilometre grid
HX,HY=-420+160*.5,-720+160*.5
def g2(a,x,y,i=cv2.INTER_LINEAR):return cv2.remap(a,((x-HX)/.5).astype(f32),((y-HY)/.5).astype(f32),i,borderMode=cv2.BORDER_REPLICATE)
@lru_cache(4)
def him(i):return img(f'h{i:02d}.jpg')
@lru_cache(3)
def flow(i):
    a,b=[cv2.createCLAHE(2.5,(10,10)).apply(him(k)) for k in(i,i+1)];d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setFinestScale(1)
    y,x=np.mgrid[0:a.shape[0],0:a.shape[1]].astype(f32);r=np.hypot(x-680,y-1280)*.5;w=np.where(r<30,r/30,(30/np.maximum(r,30))**.62)*2.0/np.maximum(r,1)*(T[i+1]-T[i])*60*.75    # first guess: a storm turning anticlockwise
    ini=np.dstack([(y-1280)*w,-(x-680)*w]).astype(f32);f=lambda p,q,s:np.dstack([cv2.GaussianBlur(k,(0,0),2.5) for k in cv2.split(d.calc(p,q,ini*s))]);return f(a,b,1),f(b,a,-1)
def himawari(h,x,y):
    i=int(np.clip(np.searchsorted(T,h,'right')-1,0,len(T)-2));u=float(np.clip((h-T[i])/(T[i+1]-T[i]),0,1));fa,fb=flow(i);X,Y=(x-HX)/.5,(y-HY)/.5;rm=lambda a,p,q:cv2.remap(a,p.astype(f32),q.astype(f32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(f32)
    A=cv2.remap(fa,X.astype(f32),Y.astype(f32),1);B=cv2.remap(fb,X.astype(f32),Y.astype(f32),1);a,b=rm(him(i),X-A[...,0]*u,Y-A[...,1]*u),rm(him(i+1),X-B[...,0]*(1-u),Y-B[...,1]*(1-u));e=(a*(1-u)+b*u)/255;return e*e*16500
# ---- the sea at the landing: 10.24 km square of the 10 m picture, its swell set moving
@lru_cache(None)
def sea():
    a=img('s10.png').astype(f32);n=1024;y0,x0=a.shape[0]//2-n//2,a.shape[1]//2-n//2;c=a[y0:y0+n,x0:x0+n];m=(1-sm(cv2.GaussianBlur(c,(0,0),3),2350,3000)).astype(f32);m=cv2.GaussianBlur(cv2.erode(m,np.ones((5,5))),(0,0),4)
    g=lambda s:cv2.GaussianBlur(np.minimum(c,2900)*m,(0,0),s)/np.maximum(cv2.GaussianBlur(m,(0,0),s),1e-3);hi=np.clip(c-g(14),-260,170)*m;w=np.hanning(n)**.12;hi=hi*np.outer(w,w)
    ky,kx=np.meshgrid(np.fft.fftfreq(n,10)*2*np.pi,np.fft.rfftfreq(n,10)*2*np.pi,indexing='ij');k=np.hypot(kx,ky);L=2*np.pi/np.maximum(k,1e-6);band=sm(L,38,60)*(1-sm(L,520,800));az=np.radians(135);s=np.sign(kx*np.sin(az)-ky*np.cos(az));return c,m,np.fft.rfft2(hi)*band,s*np.sqrt(9.81*k),y0,x0
def seaat(sec):
    """The 10 m picture with its swell moved on by sec seconds, and the swell's contrast lifted so a phone can show it."""
    c,m,Q,w,y0,x0=sea();g=lambda s:np.fft.irfft2(Q*np.exp(-1j*w*s),s=c.shape).astype(f32);o=img('s10.png').astype(f32).copy();d=(g(sec)-g(0))*m;n=c.shape[0];e=np.minimum(np.arange(n),n-1-np.arange(n));t=sm(e,0,90)
    o[y0:y0+n,x0:x0+n]=c+(d+g(sec)*m*1.2)*np.outer(t,t).astype(f32)
    return o
# ---- the whole Earth
EM=json.load(open(f'{D}/earth.json'));R0=6371.;T2=Transformer.from_crs(32654,4326,always_xy=True);T3=Transformer.from_crs(4326,32654,always_xy=True)
def ll(x,y):return T2.transform(470000+np.asarray(x)*1000,3735000-np.asarray(y)*1000)
def km(lon,lat):x,y=T3.transform(lon,lat);return (np.asarray(x)-470000)/1000,(3735000-np.asarray(y))/1000
@lru_cache(None)
def epyr():
    o=[cv2.imread(f'{D}/earth.jpg').astype(f32)/255];o[0]=o[0]*o[0]*1.3
    for _ in range(3):o.append(cv2.resize(o[-1],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
    a=cv2.imread(f'{D}/earth1.jpg').astype(f32)/255;return o,a*a*1.3
def geos(lon,lat):                                                       # degrees -> 1 km pixel of the full disc (from 0)
    ph=np.arctan(.99330562*np.tan(np.radians(lat)));r=6356.7523/np.sqrt(1-.00669438*np.cos(ph)**2);d=np.radians(lon-140.7);a=42164-r*np.cos(ph)*np.cos(d);b=-r*np.cos(ph)*np.sin(d);c=r*np.sin(ph);n=np.sqrt(a*a+b*b+c*c)
    return EM['co']+np.degrees(np.arctan(-b/a))*2**-16*EM['cf']-1,EM['lo']+np.degrees(np.arcsin(-c/n))*2**-16*EM['lf']-1
def gcam(t):
    """Earth camera: straight above lon, lat at Z km. Far out it keeps to where Himawari can see."""
    c,v,a=cam(t);Z=v*.91;lon,lat=ll(*c);cap=np.degrees(np.arccos(R0/(R0+Z)));m=79.3-cap;lat=float(-4*np.log(np.exp(-lat/4)+np.exp(-m/4)));sy=float(np.interp(t,tt,SYK));return float(lon),lat,Z,a,sy
def axes(lon,lat):
    o,p=np.radians(lon),np.radians(lat);n=np.array([np.cos(p)*np.cos(o),np.cos(p)*np.sin(o),np.sin(p)]);e=np.array([-np.sin(o),np.cos(o),0]);return n,e,np.cross(n,e)
wglobe=lambda v:float(sm(np.log(v),np.log(800),np.log(1130)))
def px(t,x,y,h=0.):
    """Screen place of a point x, y km on the flat map, h km up."""
    c,v,a=cam(t);Z=v*.91;k=F/(Z-h);X,Y=(np.asarray(x)-c[0])*k,(np.asarray(y)-c[1])*k;w=wglobe(v);ca,sa=np.cos(a),np.sin(a);X,Y=X*ca+Y*sa,-X*sa+Y*ca
    if w>0:
        lo,la,Z,_,sy=gcam(t);n,e,u=axes(lo,la);q=np.stack(axes_pts(*ll(x,y)),-1)*(R0+h);d=(R0+Z)-q@n;gx,gy=q@e/d*F,-(q@u)/d*F+sy;X,Y=X*(1-w)+gx*w,Y*(1-w)+gy*w
    return X+W/2,Y+H/2
def axes_pts(lo,la):o,p=np.radians(lo),np.radians(la);return np.cos(p)*np.cos(o),np.cos(p)*np.sin(o),np.sin(p)
def globe(t,X,Y,k):
    lo,la,Z,a,sy=gcam(t);n,e,u=axes(lo,la);h=simh(t);X,Y=X.astype('f8'),Y.astype('f8')-sy;S=R0+Z;q=qq=X*X+Y*Y+F*F;b=S*F/q;disc=b*b-(S*S-R0*R0)/q;hit=disc>0;s=np.where(hit,b-np.sqrt(np.maximum(disc,0)),b)
    A,B,N=s*X,-s*Y,S-s*F;p=[A*e[i]+B*u[i]+N*n[i] for i in range(3)];r=np.sqrt(p[0]**2+p[1]**2+p[2]**2);lat=np.degrees(np.arcsin(np.clip(p[2]/r,-1,1)));lon=np.degrees(np.arctan2(p[1],p[0]))
    # sun, moving with the clock
    dec=np.radians(13.7);sl=np.radians((12+.07-h)*15);mu=(p[0]*np.cos(dec)*np.cos(sl)+p[1]*np.cos(dec)*np.sin(sl)+p[2]*np.sin(dec))/r;fx,fy=geos(lon,lat);fp=max(Z/F*k,.05);o,near=epyr();l=float(np.clip(np.log2(max(fp/2,1e-3)),0,3));i=int(l);w=l-i
    sc=lambda im,d,x0=0,y0=0:cv2.remap(im,((fx+.5-x0)/d-.5).astype(f32),((fy+.5-y0)/d-.5).astype(f32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
    E=sc(o[i],2**(i+1))
    if w>.01 and i<3:E=E*(1-w)+sc(o[i+1],2**(i+2))*w
    g=float(1-sm(fp,1.4,2.4))
    if g>0:x_,y_=fx-EM['x0'],fy-EM['y0'];m=(sm(np.minimum(np.minimum(x_,3599-x_),np.minimum(y_,3499-y_)),5,200)*g).astype(f32)[...,None];E=E*(1-m)+sc(near,1,EM['x0'],EM['y0'])*m
    E=np.clip(E,0,1.3);lum=np.interp(E[...,2],HPX,HPY).astype(f32)
    # the storm itself, from the moving pictures
    r_=rel_(h);n0=np.stack(axes_pts(*ll(*(r_+EYE-CR))));near_=(p[0]*n0[0]+p[1]*n0[1]+p[2]*n0[2])/r>np.cos(1100/R0);sw=np.zeros_like(lum)
    ys,xs=np.where(near_&hit)
    if len(ys):
        y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1;q=8;sl_=np.s_[y0:y1,x0:x1];yy,xx=np.r_[y0:y1:q,y1-1],np.r_[x0:x1:q,x1-1];ix=np.ix_(yy,xx);x,y=km(lon[ix],lat[ix]);gx,gy=np.meshgrid(np.interp(np.arange(x0,x1),xx,np.arange(len(xx))),np.interp(np.arange(y0,y1),yy,np.arange(len(yy))));x,y=[cv2.remap(np.nan_to_num(v_,posinf=9e4,neginf=-9e4).astype(f32),gx.astype(f32),gy.astype(f32),cv2.INTER_LINEAR) for v_ in(x,y)];x,y=x-f32(r_[0]),y-f32(r_[1])
        st=max(1,int(round(fp/.55)));gxx,gyy=np.meshgrid(np.arange(-340,340,.5)+.25,np.arange(-640,640,.5)+.25);full=himawari(h,gxx.astype(f32),gyy.astype(f32)) if st>1 else None
        if full is None:v_=himawari(h,x,y)
        else:full=cv2.resize(full,(full.shape[1]//st,full.shape[0]//st),interpolation=cv2.INTER_AREA);v_=cv2.remap(full,((x+340)/(.5*st)-.5).astype(f32),((y+640)/(.5*st)-.5).astype(f32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        ed=np.minimum(332-abs(x),626-abs(y));sw[sl_]=sm(ed,0,110)*near_[sl_];lum[sl_]=lum[sl_]*(1-sw[sl_])+v_*sw[sl_]
    return lum,E,sw,mu,hit,r,np.where(hit,np.sqrt(np.maximum(disc,0)*qq)/R0,0)
Q_=np.load(f'{D}/match.npz');HPX=np.r_[0,.02,.03,Q_['hp'],1.35];HPY=np.r_[1500,1650,1750,Q_['sp'],Q_['sp'][-1]+(1.35-Q_['hp'][-1])*7000]
CX=[1300,1750,2300,3000,4500,7000,9500,11500,13000,14500,16500];C1=[.012,.05,.105,.175,.29,.46,.62,.755,.85,.935,1.];C2=[.0,.06,.30,.41,.56,.73,.86,.93,.97,.99,1.]
from scipy.interpolate import PchipInterpolator as PI
GR=np.array([[2,7,20],[5,27,56],[22,68,106],[92,130,158],[174,190,202],[226,231,233],[255,252,246]],f32)/255;GP=[0,.13,.29,.5,.70,.86,1.]
CB=[PI(CX,c)(np.linspace(1300,16500,4096)).astype(f32) for c in(C1,C2)];GL=np.stack([PI(GP,GR[:,i])(np.linspace(0,1,4096)) for i in range(3)],-1).astype(f32)
def grade(out,b,r,k=.42):
    q=((np.clip(out,1300,16500)-1300)/15200*4095).astype(f32);i=np.arange(4096,dtype=f32);y=np.interp(q,i,CB[0]*(1-b)+CB[1]*b).astype(f32)
    if r>0:y=np.clip(y+k*(y-cv2.GaussianBlur(y,(0,0),r)),0,1)
    return np.stack([np.interp(y*4095,i,GL[:,j]) for j in range(3)],-1).astype(f32)
def flat(t,X,Y,k,scale,ss):
    c,v,a=cam(t);h,w=X.shape;ca,sa=np.cos(a),np.sin(a);dx,dy=((X*ca-Y*sa)/F).astype(f32),((X*sa+Y*ca)/F).astype(f32);Zc=v*.91;hr=simh(t);rel=rel_(hr);dt=(hr-T0)*60;wh=float(1-sm(np.log(v),np.log(420),np.log(800)));ax=float(sm(abs(dt),18,55));r0,cr=[q.astype(f32) for q in(rel,CR)]
    def hm(x,y):
        o=0
        if ax<1:p,q=turn(x,y,rel,dt);o=g2(HF,p-cr[0],q-cr[1])*(1-ax)
        if ax>0:o=o+g2(HFA(),x-r0[0],y-r0[1])*ax
        return o*f32(wh)
    top=min(16.8,Zc-.25);N=26
    if v<700:                                                                    # walk each ray down until it meets the cloud
        q=max(1,int(round(3*scale*ss)));dxs,dys=dx[::q,::q],dy[::q,::q];done=np.zeros(dxs.shape,bool);A_=np.full(dxs.shape,top,f32);B_=np.zeros(dxs.shape,f32)
        for i in range(1,N+1):
            zz=top*(1-i/N);d=f32(Zc-zz);hit=(~done)&(hm(f32(c[0])+dxs*d,f32(c[1])+dys*d)>=zz);B_[hit]=zz;A_[hit]=top*(1-(i-1)/N);done|=hit
        for _ in range(6):M_=(A_+B_)/2;d=f32(Zc)-M_;u=hm(f32(c[0])+dxs*d,f32(c[1])+dys*d)>=M_;B_=np.where(u,M_,B_);A_=np.where(u,A_,M_)
        z=cv2.resize(cv2.GaussianBlur(B_,(0,0),1.2),(w,h),interpolation=cv2.INTER_CUBIC)
    else:z=hm((c[0]+dx*Zc).astype(f32),(c[1]+dy*Zc).astype(f32))
    z=np.clip(z,0,max(Zc-.3,.1)).astype(f32);x,y=(c[0]+dx*(Zc-z)).astype(f32),(c[1]+dy*(Zc-z)).astype(f32);fp=(Zc-z)/F*k;w2=float(1-sm(np.log(v),np.log(170),np.log(300)))
    if SEG[0]=='B':w2=0.
    elif t>TL:w2=float(1-sm(np.log(v),np.log(60),np.log(170)))
    out=0;xq,yq=turn(x,y,rel,dt)
    if w2<1 or v>45:
        u=wh*float(np.exp(-(dt/9)**2));x1,y1=x-r0[0],y-r0[1];hh=hm(x,y);fl=g2(FL,xq-cr[0],yq-cr[1])*f32(.5*u);out=himawari(hr,x1+fl[...,0],y1+fl[...,1]-hh*f32(LEAN))
    if w2>0:
        sec=dt*60;al=float(sm(abs(dt),2.5,6));cl=samp(clmask(),xq,yq,*S['s40'][:2],.16,i=cv2.INTER_LINEAR);cl=cl*(1-al)+al;xs,ys=x+(xq-x)*cl,y+(yq-y)*cl
        s=tex('s40',xs,ys,fp);cov=cover('s40',xs,ys,14.);px_=float(np.median(fp))
        for n,p in(('s20',.045),('s10',.021)):
            g=float(1-sm(np.log(px_),np.log(p*.55),np.log(p)))
            if g>0:m=cover(n,xs,ys,3. if n=='s20' else 1.5)*g;s=s*(1-m)+tex(n,xs,ys,fp,seaat(sec) if n=='s10' and v<45 and abs(dt)<8 else None)*m
        m=cov*w2;out=out*(1-m)+s*m
    b=float(1-sm(np.log(v),np.log(13),np.log(48)));return grade(out,b,36*scale*ss,.42 if v>40 else .42-.22*b)
# ---- the house scene: the same storm in three dimensions, seen from the north looking south, the wind drawn as streaks
EX=2.3;PITCH=np.radians(33.);SX=1
def ocam(t):
    """Camera for the house scene: distance to the house (km) and where the house's ground sits on the screen."""
    u=float(sm(t,X_-.1,X_+2.4));D=62+(128-62)*u-10*float(sm(t,X_+2.4,DUR));sy=1290.;b=PITCH+np.arctan((sy-H/2)/F);return D,b,D*np.sin(b),D*np.cos(b)
def prof(r):
    """Cloud top height (km) against distance from the eye: the mean of Himawari's own heights."""
    p=PROF();return np.interp(r,np.arange(len(p))*2+1,p).astype(f32)
@lru_cache(None)
def PROF():
    y,x=np.mgrid[0:HF.shape[0],0:HF.shape[1]].astype(f32);q=np.hypot(x*.5+HX-(EYE[0]-CR[0]),y*.5+HY-(EYE[1]-CR[1]));i=np.minimum((q/2).astype(int),199);m=np.bincount(i.ravel(),HF.ravel(),200)/np.maximum(np.bincount(i.ravel(),minlength=200),1);r=np.arange(200)*2+1.;m=np.interp(np.where(r<44,np.clip(31+(r-31)*1.75,1,r+9),r),r,m);return cv2.GaussianBlur(m.astype(f32)[None],(0,0),.8)[0]
def opx(t,x,y,h):
    """Screen place and depth of a point: x, y km from the house (east, south), h km up."""
    D,b,Zc,back=ocam(t);dy=np.asarray(y)+back;dz=np.asarray(h)*EX-Zc;cp,sp=np.cos(PITCH),np.sin(PITCH);d=dy*cp-dz*sp;u=dy*sp+dz*cp;return W/2-np.asarray(x)*F/d,H/2-u*F/d,d
def light(t):
    """How far the eye's daylight has reached the house, 0 to 1."""
    h=simh(t);e=EYE+rel_(h)-CR;return float(1-sm(np.hypot(*(SPOT-e)),17,27))
def oblique(t,scale,ss):
    SEG[0]='B';w,h=int(W*scale*ss),int(H*scale*ss);k=1/(scale*ss);X,Y=np.meshgrid((np.arange(w)+.5)*k-W/2,(np.arange(h)+.5)*k-H/2);X,Y=X.astype(f32),Y.astype(f32);D,b,Zc,back=ocam(t);cp,sp=np.cos(PITCH),np.sin(PITCH);hr=simh(t);e=EYE+rel_(hr)-CR;ex,ey=[f32(v) for v in(e-SPOT)]
    dz=(-sp*F-Y*cp).astype(f32);dy=(cp*F-Y*sp).astype(f32);dx=-X;dz=np.minimum(dz,-F*.045)                                     # ray: east, south, up
    dx,dy=dx/-dz,dy/-dz;hh=lambda x,y:prof(np.hypot(x-ex,y-ey));q=max(1,int(round(3*scale*ss)));a,c=dx[::q,::q],dy[::q,::q];top=17.2;N=64;done=np.zeros(a.shape,bool);A=np.full(a.shape,top,f32);B=np.zeros(a.shape,f32)
    for i in range(1,N+1):
        z=top*(1-i/N);s=f32(Zc-z*EX);hit=(~done)&(hh(a*s,c*s-f32(back))>=z);B[hit]=z;A[hit]=top*(1-(i-1)/N);done|=hit
    for _ in range(7):M_=(A+B)/2;s=f32(Zc)-M_*EX;u=hh(a*s,c*s-f32(back))>=M_;B=np.where(u,M_,B);A=np.where(u,A,M_)
    z=cv2.resize(cv2.GaussianBlur(B,(0,0),1.),(w,h),interpolation=cv2.INTER_CUBIC);s=f32(Zc)-z*EX;x,y=dx*s,dy*s-f32(back);dist=np.sqrt(x*x+(y+back)**2+(Zc-z*EX)**2)
    r=np.hypot(x-ex,y-ey);v=himawari(hr,x+f32(SPOT[0]-0),y+f32(SPOT[1]-0)) if 0 else himawari(hr,x-ex+f32(EYE[0]-CR[0]),y-ey+f32(EYE[1]-CR[1])-z*f32(LEAN))
    g=((np.clip(v,1300,16500)-1300)/15200)**.62;g=np.clip(g+.75*(g-cv2.GaussianBlur(g,(0,0),30*scale*ss)),0,1.1)
    # light: a low key from the left, and the bowl's own shade
    dr=(prof(r+1.5)-prof(r-1.5))/3*EX;nx,ny=-(x-ex)/np.maximum(r,1)*dr,-(y-ey)/np.maximum(r,1)*dr;nn=np.sqrt(nx*nx+ny*ny+1);kx,ky,kz=.62,-.30,.72;lam=np.clip((nx*kx+ny*ky+kz)/nn,0,1.2);L_=light(t);deep=np.clip(z/13,0,1);eyein=1-sm(r,24,40)
    f=g*(.14+1.0*lam)*(.5+.5*deep)*(.50+.48*np.exp(-(np.maximum(r-36,0)/42)**2));f=f*(1+.55*L_*eyein);y_=np.clip(f,0,1);i=(y_*4095).astype(f32);R=np.stack([np.interp(i,np.arange(4096),DK[:,j]) for j in range(3)],-1).astype(f32)
    warm=(L_*eyein*np.clip(lam*1.1,0,1)*g)[...,None];R=R*(1-.5*warm)+np.array([1.,.80,.52],f32)*warm*.46
    fog=(sm(dist,190,520))[...,None].astype(f32);R=R*(1-fog)+np.array([.020,.050,.098],f32)*fog;return R,cv2.resize(dist,(W//4,H//4),interpolation=cv2.INTER_AREA)
DK=np.stack([PI([0,.12,.3,.5,.72,1.],np.array(c)/255)(np.linspace(0,1,4096)) for c in([3,8,24,62,120,214],[10,26,56,104,164,232],[24,52,92,146,200,248])],-1).astype(f32)
RS=np.random.default_rng(11);NP=1150;PA=RS.uniform(0,2*np.pi,NP);PR=RS.uniform(0,1,NP);PL=RS.uniform(0,1,NP);PV=RS.uniform(.8,1.25,NP);PH=RS.uniform(0,1,NP)
def spd(r):return np.interp(r,[0,16,22,29,38,50,75,120,190],[0,.0,.08,.75,1.,.9,.66,.45,.3])
def streaks(t):
    """Wind streaks: seeded, so any frame can be drawn alone. Anticlockwise, leaning 22 degrees in, fastest in the eye wall, none in the eye. Returns x, y from the eye (east, south), radius, age."""
    life=1.5;u=(t/life+PL);n=np.floor(u);a=u-n;g=np.modf(np.sin((np.arange(NP)+1)*12.9898+n*78.233)*43758.5453)[0];g=np.abs(g);r0=27+(PR+g)%1.*1.0*0;r0=27+125*((PR+g)%1.)**1.7;th=PA+g*6.283;K=14;o=[]
    for j in range(K):
        q=np.maximum(a-j*.018,0)*life;w=spd(r0)*PV*62/r0;ph=w*q;lo=np.minimum(r0,28+(r0-28)*.72);r=lo+(r0-lo)*np.exp(-np.tan(np.radians(22))*ph*1.6);an=th+ph;o.append((r*np.cos(an),-r*np.sin(an),r))
    return o,np.sin(np.pi*np.clip(a,0,1))**.8*np.clip(spd(r0)*1.3,0,1),r0
def drawstreaks(t,dist,proj):
    o,al,r0=streaks(t);m=np.zeros((H,W,2),f32);lay=[np.zeros((H,W),'u1') for _ in range(4)];P_=[proj(x,y,prof(r)+.5) for x,y,r in o];X=np.stack([p[0] for p in P_]);Y=np.stack([p[1] for p in P_]);Dp=np.stack([p[2] for p in P_])
    ok=np.ones(NP,bool)
    if dist is not None:
        ix=np.clip((X[0]/4).astype(int),0,dist.shape[1]-1);iy=np.clip((Y[0]/4).astype(int),0,dist.shape[0]-1);ok=(np.nan_to_num(P_[0][3])<dist[iy,ix]+5) if len(P_[0])>3 else ok
    K=len(o)
    for i in np.where(ok&(al>.03)&(X[0]>-200)&(X[0]<W+200)&(Y[0]>-100)&(Y[0]<H+100))[0]:
        hot=0 if r0[i]<62 else 1;wd=1
        for j in range(K-1):
            c=int(255*al[i]*(1-j/(K-1))**1.3)
            if c>4:cv2.line(lay[hot],(int(X[j,i]*16),int(Y[j,i]*16)),(int(X[j+1,i]*16),int(Y[j+1,i]*16)),c,wd+(j<4 and Dp[0,i]<150),cv2.LINE_AA,4)
    return lay[0].astype(f32)/255,lay[1].astype(f32)/255
def addstreaks(R,t,dist,proj,a=1.):
    h,c=drawstreaks(t,dist,proj);rp=(.12+.88*sm(np.arange(H),500,660)).astype(f32)[:,None];h,c=h*rp,c*rp                          # faint behind the words
    for m,col in((h,(1.,.60,.26)),(c,(.55,.80,1.))):
        gl=cv2.GaussianBlur(m,(0,0),8)*1.1+cv2.GaussianBlur(m,(0,0),2.)*.55;q=np.array(col,f32);R=R*(1-.35*np.clip(gl,0,1)[...,None]*a);R=R+(np.clip(m,0,1)[...,None]*(q*.55+.45)*.62+gl[...,None]*q*.42)*a
    return R
def nproj(t):
    c=EYE+rel_(simh(t))-CR
    def p(x,y,h):X,Y=px(t,c[0]+x,c[1]+y,h);return X,Y,np.full(np.shape(X),100.)
    return p
gustk=lambda t:float(sm(t,G_-.45,G_+.25)*(1-sm(t,S_-.05,S_+.75)))
def oproj(t):
    e=EYE+rel_(simh(t))-CR-SPOT
    def p(x,y,h):
        X,Y,d=opx(t,x+e[0],y+e[1],h);D,b,Zc,back=ocam(t);return X,Y,d,np.sqrt((x+e[0])**2+(y+e[1]+back)**2+(Zc-h*EX)**2)
    return p
def house(t,scale=1.,ss=1.5):
    SEG[0]='B';R,dist=oblique(t,scale,ss);R=cv2.resize(R,(W,H),interpolation=cv2.INTER_AREA if scale*ss>=1 else cv2.INTER_CUBIC);R=addstreaks(R,t,dist,oproj(t));n=np.random.default_rng(int(t*1000)).normal(0,1,R.shape[:2]).astype(f32);R=np.clip(R*255+(n*1.5)[...,None]+.5,0,255).astype('u1');return R if scale==1 else cv2.resize(R,(int(W*scale),int(H*scale)),interpolation=cv2.INTER_AREA)
def render(t,scale=1.,ss=1.5):
    if t<X_:
        SEG[0]='A';o=shot(t,scale,ss);a=gustk(t)
        if a>0:
            R=cv2.resize(o,(W,H),interpolation=cv2.INTER_LINEAR).astype(f32)/255;y=R.mean(-1);i=(np.clip(y*y*.80,0,1)*4095);N=np.stack([np.interp(i,np.arange(4096),DK[:,j]) for j in range(3)],-1).astype(f32);R=addstreaks(R*(1-a)+N*a,t,None,nproj(t),a);o=np.clip(R*255+.5,0,255).astype('u1');o=o if scale==1 else cv2.resize(o,(int(W*scale),int(H*scale)),interpolation=cv2.INTER_AREA)
        return o
    if t>=X_+XF:return house(t,scale,ss)
    SEG[0]='A';a=shot(t,scale,ss).astype(f32);b=house(t,scale,ss).astype(f32);k=f32(sm(t,X_,X_+XF));return np.clip(a*(1-k)+b*k+.5,0,255).astype('u1')
def shot(t,scale=1.,ss=1.5):
    v=hv(t);w,h=int(W*scale*ss),int(H*scale*ss);k=1/(scale*ss);X,Y=np.meshgrid((np.arange(w)+.5)*k-W/2,(np.arange(h)+.5)*k-H/2);X=X.astype(f32);Y=Y.astype(f32);g=wglobe(v);o=0
    if g<1:o=flat(t,X,Y,k,scale,ss)
    if g>0:
        lum,E,sw,mu,hit,r,cv=globe(t,X,Y,k);A=grade(lum,0.,36*scale*ss,.42*float(1-sm(np.log(v),np.log(1500),np.log(5000)))+.10);rgb=E[...,::-1];grey=rgb.mean(-1,keepdims=True)
        # land keeps its own colour; sea and cloud take the film's
        land=np.clip((np.maximum(rgb[...,0],rgb[...,1])-rgb[...,2])*15+.02,0,1)*(1-sw)*(grey[...,0]<.5);T_=np.clip(rgb*1.9,0,1)**(1/1.8);T_=np.clip(T_+(T_-T_.mean(-1,keepdims=True))*.7,0,1);A=A*(1-land[...,None])+T_*land[...,None]
        w_=float(sm(np.log(v),np.log(1000),np.log(6000)));day=sm(mu,-.09,.26)[...,None];A=A+(1-A)*np.array([.012,.085,.215],f32)*(w_*.9)*(1-sm(grey,.10,.45)).astype(f32);A=A*(.012+.988*day);haze=((1-np.clip(cv,0,1))**2.6)[...,None]*w_*day;A=A*(1-.72*haze)+np.array([.36,.62,1.],f32)*haze*.92*(.25+.75*day)
        al=r-R0;gl=np.exp(-np.clip(al,0,None)/np.maximum(75.,1))*.62*sm(mu,-.18,.30);sky=np.array([.22,.50,1.],f32)*gl[...,None]+np.array([.004,.007,.015],f32);aa=hit[...,None];A=np.where(aa,A,sky).astype(f32);o=A*g+o*(1-g)
    vg=1-.20*((X/W*2)**2+(Y/H*2)**2)/2*float(1-sm(np.log(v),np.log(2000),np.log(9000)));o=o*vg[...,None]
    o=cv2.resize(o.astype(f32),(int(W*scale),int(H*scale)),interpolation=cv2.INTER_AREA);n=np.random.default_rng(int(t*1000)).normal(0,1,o.shape[:2]).astype(f32);return np.clip(o*255+(n*1.5)[...,None]+.5,0,255).astype('u1')
if __name__=='__main__':
    A=sys.argv;sc=float(A[A.index('--scale')+1]) if '--scale' in A else 1.
    if '--at' in A:
        for s in A[A.index('--at')+1:]:
            if s.startswith('--'):break
            cv2.imwrite(f'at_{float(s):05.2f}.jpg',render(float(s),sc)[...,::-1],[1,93]);print(s,'view %.1f km, %.2f h'%(hv(float(s)),simh(float(s))),flush=True)
    else:
        i=A.index('--part');p,n=int(A[i+1]),int(A[i+2]);tot=int(DUR*FPS);os.makedirs('out',exist_ok=True)
        for f in range(p*tot//n,(p+1)*tot//n):cv2.imwrite(f'out/f{f:04d}.jpg',render(f/FPS,sc)[...,::-1],[1,96])
