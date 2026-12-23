# Puts the storm behind the cottage: a real photograph of an eyewall from the inside, cloud deck, haze by distance, rain, leaves, light.
# usage: python sky.py EXRDIR OUTDIR    (needs assets/wall.jpg: see fetch())
import os,sys,glob,math,json,urllib.request,urllib.parse,numpy as np,cv2
HERE=os.path.dirname(os.path.abspath(__file__));A=os.path.join(HERE,'assets');os.makedirs(A,exist_ok=True)
SM=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((np.asarray(x,np.float32)-a)/(b-a),0,1))
T0,CALM,BACK,T1=25.9,29.35,35.2,43.7;W,H,HY=1080,1920,1330.
light=lambda t:float(SM(CALM-.55,CALM+.75,t)*(1-SM(BACK-.75,BACK+.15,t)))
def wind(t):
    g=.80+.13*math.sin(t*2.3+.4)+.09*math.sin(t*5.1+1.7)+.05*math.sin(t*9.7);return float(g*(1-SM(CALM-.7,CALM+.35,t))-1.25*g*SM(BACK-.35,BACK+.35,t))
def fetch():
    p=os.path.join(A,'wall.jpg')
    if not os.path.exists(p):
        g=lambda u:urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'yard-render/1.0'}),timeout=90).read();j=json.loads(g('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(dict(action='query',titles='File:Hurricane Melissa eye 2025 53rd WRS 02.jpg',prop='imageinfo',iiprop='url',format='json'))));open(p,'wb').write(g(list(j['query']['pages'].values())[0]['imageinfo'][0]['url']))
    return p
def lin(a):return (a.astype(np.float32)/255)**2.2
K=4032/1400
def plate():
    im=cv2.imread(fetch())[...,::-1];h,w=im.shape[:2];m=np.zeros((h,w),np.uint8)
    cv2.fillPoly(m,[np.int32(np.array([[0,730],[60,740],[230,830],[215,1000],[60,1050],[0,1050]])*K)],255);s=cv2.resize(im,(w//4,h//4),interpolation=3);s=cv2.inpaint(s,cv2.resize(m,(w//4,h//4)),9,cv2.INPAINT_TELEA);k=cv2.GaussianBlur(m,(0,0),25)[...,None]/255.
    im=im*(1-k)+cv2.resize(s,(w,h),interpolation=3)*k
    Y,X=np.mgrid[0:h,0:w].astype(np.float32);r=SM(260,30,X/K)*SM(190,40,Y/K)*SM(1.25,1.6,im[...,2]/np.maximum(im[...,0],1));im=im*(1-r[...,None])+np.float32([6,34,92])*r[...,None]  # cockpit glass reflections, top left
    o=lin(np.clip(im,0,255));k=SM(.10,.35,o[...,:1]);return o*(1-k)+k*np.clip(o/.80,0,1.3)**1.55*.80
PL=plate();SMALL=cv2.GaussianBlur(PL,(0,0),6)
R=np.random.default_rng(3)
def fbm(n,o=6,b=4,p=.52):
    a=np.zeros((n,n),np.float32);k=1.
    for i in range(o):
        g=R.standard_normal((b*2**i,b*2**i)).astype(np.float32);g=np.pad(g,2,mode='wrap');z=cv2.resize(g,None,fx=n/(b*2**i),fy=n/(b*2**i),interpolation=cv2.INTER_CUBIC);q=int(2*n/(b*2**i));a+=k*z[q:q+n,q:q+n];k*=p
    return (a-a.mean())/a.std()
N1,N2=fbm(1024),fbm(1024,7,3,.6);YY,XX=np.mgrid[0:H,0:W].astype(np.float32)
def samp(n,x,y):return cv2.remap(n,np.mod(x,1024).astype(np.float32),np.mod(y,1024).astype(np.float32),1,borderMode=cv2.BORDER_WRAP)
def wall(t,x,y):  # the photograph: far away and low as the eye opens, then closer and higher until it is overhead
    s=.86+.20*float(SM(CALM,BACK-1,t))+1.9*float(SM(BACK-1.9,BACK+2.2,t))**1.25;q=1.516*s;cx=640+float(np.interp(t,[CALM-1,BACK+2],[-95,120]));u=cx+(x-540)/q;v=830+(y-HY)/q
    P=2.6;o=0;vx=-30.
    for k in(0,.5):
        f=(t/P+k)%1;d=(f-.5)*P;a=1-abs(2*f-1);slope=(u-640)*.0011;w=SM(350,470,v+abs(u-640)*-.35+60);o=o+a*cv2.remap(PL,((u-vx*d*w)*K).astype(np.float32),((v+vx*d*w*slope)*K).astype(np.float32),cv2.INTER_LINEAR if q<4 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
    return o
def deck(t,x,y):  # the underside of the storm: low torn cloud racing over
    e=np.maximum(HY-y,1.)/1303;z=1/(e+.16);sg=1 if t<(CALM+BACK)/2 else -1;p=x-540
    a=samp(N1,p*z*.20-sg*t*150+300,z*260+t*16);b=samp(N2,p*z*.46-sg*t*300,z*600+t*24+500);n=.66*a+.34*b
    g=np.clip(.44+.13*n,.12,1.1)*(.60+.42*np.exp(-e*4.));return g[...,None]*np.float32([.262,.318,.350]),n
RX=[]
for L,wd,nn in((26,1,5200),(60,1,2300),(150,2,520)):
    a=np.zeros((1024,2048),np.uint8)
    for _ in range(nn):
        x0,y0=R.integers(0,2048),R.integers(0,1024);l=int(L*R.uniform(.6,1.5));cv2.line(a,(int(x0),int(y0)),(int(x0+l),int(y0)),int(R.integers(60,255)),wd,cv2.LINE_AA)
    RX.append(cv2.GaussianBlur(a,(0,0),.7+.5*wd).astype(np.float32)/255)
def rain(t,x,y):
    w=wind(t);p=abs(w)
    if p<.03:return np.zeros_like(x)
    sg=1 if w>0 else -1;o=0
    for i,(sp,k,an) in enumerate(((1700,.22,.33),(2900,.27,.29),(5200,.26,.24))):
        c,s=math.cos(an),math.sin(an);u=(sg*(x-540)*c+(y-960)*s);v=(-sg*(x-540)*s+(y-960)*c);f=t+i*7.3;o=o+k*cv2.remap(RX[i],np.mod(u-sp*f,2048).astype(np.float32),np.mod(v+137*math.floor(f*30/9)*0+i*211,1024).astype(np.float32),1,borderMode=cv2.BORDER_WRAP)
    sh=np.clip(.75+.38*samp(N1,sg*x*.55-t*900,y*.5+t*260),.12,1.6);return o*sh*p
LV=[(R.uniform(0,1),R.uniform(.45,.98),R.uniform(.6,1.5),R.uniform(4,11),R.uniform(0,6.3),R.uniform(8,20),R.uniform(.7,1.3)) for _ in range(46)]
def leaves(t):
    w=wind(t);im=np.zeros((H,W),np.float32);p=abs(w)
    if p<.1:return im
    for a,y,sp,sz,ph,sn,k in LV:
        x=((a+(t*sp*(1 if w>0 else -1)*1.15))%1.3-.15)*W;yy=y*H*.93+60*math.sin(t*3+ph)+20*math.sin(t*9*k+ph*2);r=t*sn+ph;L=np.zeros((90,150),np.uint8);cv2.ellipse(L,(75,45),(int(sz),max(1,int(sz*.45*abs(math.sin(r))+1))),math.degrees(r*.7)%360,0,360,255,-1,cv2.LINE_AA);L=cv2.blur(L,(int(9+22*p),1)).astype(np.float32)/255
        X,Y=int(x)-75,int(yy)-45;x0,y0,x1,y1=max(X,0),max(Y,0),min(X+150,W),min(Y+90,H)
        if x1>x0 and y1>y0:im[y0:y1,x0:x1]=np.maximum(im[y0:y1,x0:x1],L[y0-Y:y1-Y,x0-X:x1-X])
    return im*min(1,p*1.4)
def tone(c):  # soft shoulder, open shadows
    c=np.maximum(c,0);return np.clip((c*(2.51*c+.03))/(c*(2.43*c+.59)+.14),0,1)
def shake(t):
    p=abs(wind(t));return (p*(4.5*math.sin(t*11.3)+3*math.sin(t*23.1+1)),p*(3.6*math.sin(t*13.7+2)+2.4*math.sin(t*27.9)))
def frame(t,rgb,al,z):
    L=light(t);dx,dy=shake(t);x,y=XX,YY;dk,n=deck(t,x,y);e=(HY-y)/1303
    if t<(CALM+BACK)/2:op=float(np.interp(t,[CALM-1.0,CALM+1.05],[-.22,1.5]));c=SM(-.10,.16,e-op+.10*n)            # clears from the horizon up and over us
    else:q=float(SM(BACK-.9,BACK+2.0,t));c=np.clip(q*1.25-.15+.22*q*n,0,1)*(.35+.65*float(SM(BACK-.9,BACK+.9,t)))
    n=np.asarray(n);sky=dk*1.0
    if c.min()<1:
        w=wall(t,x,y);w=w+np.float32([.010,.022,.0])*np.clip((w[...,2:]-w[...,:1])*6,0,1);w=w*(1.12*(.30+.70*max(L,float(SM(CALM-.6,CALM+.3,t))*(1-float(SM(BACK-.9,BACK+.6,t))))));ed=np.clip(4*c*(1-c),0,1)[...,None]*L*.5;sky=w*(1-c[...,None])+dk*c[...,None]*(1+1.3*L)+ed*np.float32([.55,.56,.56])
    fog=sky[int(HY)-26:int(HY)-4].mean((0,1));fog=fog*.65+cv2.blur(sky[int(HY)-40:int(HY)-20],(301,9))[8:9]*.35
    vis=float(np.interp(L,[0,1],[95,5200]));f=(1-np.exp(-np.maximum(z-14,0)/vis))[...,None];f=np.minimum(f,.985);g=rgb/np.maximum(al,1e-3)[...,None]
    g=g*(1-f)+fog*f;o=sky*(1-al[...,None])+g*al[...,None]
    r=rain(t,x,y);o=o*(1-.16*np.clip(r,0,1))[...,None]+r[...,None]*np.float32([.34,.38,.42])*.62
    lv=leaves(t)[...,None];o=o*(1-lv*.85)+lv*.85*np.float32([.035,.045,.018])
    m=np.float32([[1.012,0,-6.5+dx],[0,1.012,-11.5+dy]]);o=cv2.warpAffine(o,m,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    b=cv2.resize(cv2.GaussianBlur(cv2.resize(np.maximum(o-.72,0),(270,480),interpolation=3),(0,0),9),(W,H));o=o+.30*b
    o=o*(1.30-.10*L)*.82;l=(o*np.float32([.25,.60,.15])).sum(-1,keepdims=True);o=.55*tone(o)+.45*np.clip(o/np.maximum(l,1e-4)*tone(l),0,1);l=o.mean(-1,keepdims=True);o=l+(o-l)*1.0;v=1-.16*(((XX-540)/760)**2+((YY-1000)/1300)**2)
    G=np.random.default_rng(int(t*1000)).standard_normal((H//2,W//2)).astype(np.float32);o=np.clip(o,0,1)**(1/2.2)*np.clip(v,.6,1)[...,None]+cv2.resize(G,(W,H))[...,None]*.0075;return (np.clip(o,0,1)*255+.5).astype(np.uint8)
def exr(p):
    import OpenEXR
    ch=OpenEXR.File(p,separate_channels=True).parts[0].channels if False else None
    f=OpenEXR.File(p);C={}
    for q in f.parts:
        for k,c in q.channels.items():C[k]=np.asarray(c.pixels,np.float32)
    return C
def layer(p):
    C=exr(p);k=next(k for k in C if k.endswith('Combined') or k.endswith('Combined.RGBA') or k.endswith('Combined.R'));z=next(C[q] for q in C if '.Depth' in q or q.endswith('Z'))
    c=C[k] if C[k].ndim==3 else np.stack([C[k[:-1]+a] for a in 'RGBA'],-1)
    z=z if z.ndim==2 else z[...,0];z=np.where(z>1e5,3000,z).astype(np.float32);al=(c[...,3]>.002)&(c[...,3]<.985);near=cv2.erode(z,np.ones((5,5),np.uint8));z=np.where(al&(z>600)&(near<200),near,z)      # leaf edges are as near as the leaf, not the sky behind
    if c.shape[1]!=W:c=cv2.resize(c,(W,H),interpolation=cv2.INTER_CUBIC);z=cv2.resize(z,(W,H),interpolation=cv2.INTER_NEAREST)
    return np.maximum(c[...,:3],0),np.clip(c[...,3],0,1),z.astype(np.float32)
if __name__=='__main__':
    os.makedirs(sys.argv[2],exist_ok=True)
    for p in sorted(glob.glob(sys.argv[1]+'/y*.exr')):
        t=round(float(os.path.basename(p)[1:-4])*30)/30;cv2.imwrite(f'{sys.argv[2]}/h{round(t*30):05d}.jpg',frame(t,*layer(p))[...,::-1],[1,96]);print('done',t,flush=True)
