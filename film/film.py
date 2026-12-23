"""film.py: one unbroken fall into the eye of Typhoon Ampil, 16 August 2024.
Himawari-9 (0.5 km, a picture every 2.5 to 5 minutes) hands over to Sentinel-2A (10 m, 01:16:51 GMT). Heights from Himawari's 10.4 um temperatures.
The swell is moved forward with deep-water wave physics, in the direction measured between Sentinel's blue and red pictures, five times real speed.
  python film.py --part I N | --at t t ... [--scale .5]"""
import json,os,sys
from functools import lru_cache
import cv2,numpy as np
D=os.environ.get('EYE_KIT') or os.path.join(os.path.dirname(os.path.abspath(__file__)),'kit');W,H,FPS,DUR=1080,1920,30,22.;f32=np.float32
def sm(x,a,b):t=np.clip((np.asarray(x,dtype=np.float64)-a)/(b-a),0,1);return t*t*(3-2*t)
Z_=np.load(f'{D}/field.npz');T=Z_['t'];J=int(Z_['j']);C=np.array(json.load(open(f'{D}/cen.json')));CR=C[J];HF=Z_['h'].astype(f32);FL=Z_['fl'].astype(f32);DV=Z_['v'].astype(f32);LEAN=.807
# ---- the fall. zoom speed (in e-folds a second), picked by hand, then scaled to land exactly
HV0,HV1=1180.,6.1;tt=np.arange(0,DUR+.1,1/240);vel=.16+.40*sm(tt,.6,5.2);vel=vel*(1-sm(tt,10.8,15.6))+.034*sm(tt,10.8,15.6);cum=np.r_[0,np.cumsum(vel)[:-1]]/240;cum*=np.log(HV0/HV1)/cum[-1]
def hv(t):return HV0*np.exp(-np.interp(t,tt,cum))
P=np.array([464460.-470000,-(3731740.-3735000)])/1000+np.array([.25,-.35]);EYE=np.array([.2,12.4]);TH=6.6;SPAN=200/60.
def simh(t):return T[J]-SPAN*max(0,1-t/TH)**2                                     # hours; reaches the Sentinel moment at TH
def cam(t):
    v=hv(t);w=float(sm(np.log(v),np.log(26),np.log(260)));st=np.array([np.interp(simh(t),T,C[:,i]) for i in(0,1)]);c=P+(EYE-P)*w+(st-CR)*1.;c=c+np.array([0,.035*v*sm(v,200,900)]);return c,v,np.radians(-58*float(sm(t,3.,14.8)))-np.radians(.35*max(0,t-14))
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
    c,m,Q,w,y0,x0=sea();g=lambda s:np.fft.irfft2(Q*np.exp(-1j*w*s),s=c.shape).astype(f32);o=img('s10.png').astype(f32).copy();d=(g(sec)-g(0))*m;n=c.shape[0];e=np.minimum(np.arange(n),n-1-np.arange(n));t=sm(e,0,90);o[y0:y0+n,x0:x0+n]=c+(d+g(sec)*m*.9)*np.outer(t,t).astype(f32)   # and its contrast lifted, so a phone can show it;return o
CX=[1300,1750,2300,3000,4500,7000,9500,11500,13000,14500,16500];C1=[.012,.05,.105,.175,.29,.46,.62,.755,.85,.935,1.];C2=[.0,.06,.30,.41,.56,.73,.86,.93,.97,.99,1.]
from scipy.interpolate import PchipInterpolator as PI
GR=np.array([[3,7,13],[9,28,42],[34,66,84],[104,128,143],[176,188,195],[226,229,228],[255,251,243]],f32)/255;GP=[0,.13,.29,.5,.70,.86,1.]
CB=[PI(CX,c)(np.linspace(1300,16500,4096)).astype(f32) for c in(C1,C2)];GL=np.stack([PI(GP,GR[:,i])(np.linspace(0,1,4096)) for i in range(3)],-1).astype(f32)
def render(t,scale=1.,ss=1.5):
    c,v,a=cam(t);w,h=int(W*scale*ss),int(H*scale*ss);k=1/(scale*ss);X,Y=np.meshgrid((np.arange(w)+.5)*k-W/2,(np.arange(h)+.5)*k-H/2);X=X.astype(f32);Y=Y.astype(f32);ca,sa=np.cos(a),np.sin(a);dx,dy=(X*ca-Y*sa)/F,(X*sa+Y*ca)/F
    Zc=v*.91;hr=simh(t);rel=np.array([np.interp(hr,T,C[:,i]) for i in(0,1)]);wh=float(sm(t,2.5,TH-1.2)) # heights hold only near the Sentinel moment
    hm=lambda x,y:g2(HF,x-rel[0],y-rel[1])*wh
    top=min(16.8,Zc-.25);z=np.full(dx.shape,top,f32);N=26
    if v<700:                                                                    # walk each ray down until it meets the cloud
        lo=np.full(dx.shape,0,f32);done=np.zeros(dx.shape,bool);prev=z.copy();q=max(1,int(round(3*scale*ss)));dxs,dys=dx[::q,::q],dy[::q,::q];done=np.zeros(dxs.shape,bool);A_=np.full(dxs.shape,top,f32);B_=np.zeros(dxs.shape,f32)
        for i in range(1,N+1):
            zz=top*(1-i/N);d=Zc-zz;hit=(~done)&(hm(c[0]+dxs*d,c[1]+dys*d)>=zz);B_[hit]=zz;A_[hit]=top*(1-(i-1)/N);done|=hit
        for _ in range(6):M_=(A_+B_)/2;d=Zc-M_;u=hm(c[0]+dxs*d,c[1]+dys*d)>=M_;B_=np.where(u,M_,B_);A_=np.where(u,A_,M_)
        z=cv2.resize(cv2.GaussianBlur(B_,(0,0),1.2),(w,h),interpolation=cv2.INTER_CUBIC)
    else:z=hm(c[0]+dx*Zc,c[1]+dy*Zc)
    z=np.clip(z,0,max(Zc-.3,.1));x,y=c[0]+dx*(Zc-z),c[1]+dy*(Zc-z);fp=(Zc-z)/F*k;w2=float(1-sm(np.log(v),np.log(175),np.log(330)))   # how much Sentinel
    out=0
    x1,y1=x-rel[0],y-rel[1]
    if w2<1 or v>90:
        u=float(sm(t,2.5,TH-1.0));fl=g2(FL,x1,y1)*.5*u;out=himawari(hr,x1+fl[...,0],y1+fl[...,1]-g2(HF,x1,y1)*LEAN*u)
    if w2>0:
        sec=(t-15.5)*5.;dr=g2(DV,x-CR[0],y-CR[1]);cl=samp(clmask(),x,y,*S['s40'][:2],.16,i=cv2.INTER_LINEAR);xs,ys=x-dr[...,0]*sec/60*cl,y-dr[...,1]*sec/60*cl
        s=tex('s40',xs,ys,fp);cov=cover('s40',x,y,14.);px=float(np.median(fp))
        for n,p in(('s20',.045),('s10',.021)):
            g=float(1-sm(np.log(px),np.log(p*.55),np.log(p)))
            if g>0:m=cover(n,x,y,3. if n=='s20' else 1.5)*g;s=s*(1-m)+tex(n,xs,ys,fp,seaat(sec) if n=='s10' and v<45 else None)*m
        m=cov*w2;out=out*(1-m)+s*m
    b=float(1-sm(np.log(v),np.log(13),np.log(48)));q=((np.clip(out,1300,16500)-1300)/15200*4095).astype(f32);i=np.arange(4096,dtype=f32)
    lut=CB[0]*(1-b)+CB[1]*b;y_=np.interp(q,i,lut).astype(f32);r=36*scale*ss;y_=y_+(.42 if v>40 else .42-.22*b)*(y_-cv2.GaussianBlur(y_,(0,0),r));y_=np.clip(y_,0,1)
    vg=1-.20*((X/W*2)**2+(Y/H*2)**2)/2;o=np.stack([np.interp(y_*4095,i,GL[:,j]) for j in range(3)],-1).astype(f32)*vg[...,None]
    o=cv2.resize(o,(int(W*scale),int(H*scale)),interpolation=cv2.INTER_AREA);g=np.random.default_rng(int(t*1000)).normal(0,1,o.shape[:2]).astype(f32);return np.clip(o*255+(g*1.5)[...,None]+.5,0,255).astype('u1')
if __name__=='__main__':
    A=sys.argv;sc=float(A[A.index('--scale')+1]) if '--scale' in A else 1.
    if '--at' in A:
        for s in A[A.index('--at')+1:]:
            if s.startswith('--'):break
            cv2.imwrite(f'at_{float(s):05.2f}.jpg',render(float(s),sc)[...,::-1],[1,93]);print(s,'view %.0f km'%hv(float(s)),flush=True)
    else:
        i=A.index('--part');p,n=int(A[i+1]),int(A[i+2]);tot=int(DUR*FPS);os.makedirs('out',exist_ok=True)
        for f in range(p*tot//n,(p+1)*tot//n):cv2.imwrite(f'out/f{f:04d}.jpg',render(f/FPS,sc)[...,::-1],[1,96])
