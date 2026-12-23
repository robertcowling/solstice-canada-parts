# A stone cottage at true scale while a typhoon's eye passes over. Blender (Cycles) draws the house, garden and trees; sky.py puts the storm behind.
# usage: python yard.py OUTDIR WIDTH SAMPLES t [t ...]
import bpy,sys,os,json,math,struct,urllib.request,numpy as np
from mathutils import Vector,Matrix
HERE=os.path.dirname(os.path.abspath(__file__));A=os.path.join(HERE,'assets');os.makedirs(A,exist_ok=True)
UA={'User-Agent':'yard-render/1.0'}
def get(u,p):
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p),exist_ok=True)
        for k in range(4):
            try:open(p+'.part','wb').write(urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=120).read());os.replace(p+'.part',p);break
            except Exception as e:
                print('retry',u,e)
                if k==3:raise
    return p
def haven(n,res):
    d=os.path.join(A,n+'_'+res);j=json.load(open(get('https://api.polyhaven.com/files/'+n,d+'/files.json')));g=j['gltf'][res]['gltf'];p=get(g['url'],d+'/'+n+'.gltf')
    for k,v in g['include'].items():get(v['url'],os.path.join(d,k))
    return p
def tex(n,m,res='2k'):
    j=json.load(open(get('https://api.polyhaven.com/files/'+n,os.path.join(A,n,'files.json'))));return get(j[m][res]['jpg']['url'],os.path.join(A,n,m+'_'+res+'.jpg'))
def cottage():
    p=os.path.join(A,'cottage.glb')
    if not os.path.exists(p):
        a=get('https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-010/43aa18f2d5c24c83b9322926424bcf76.glb',os.path.join(A,'src.glb'));b=open(a,'rb').read();n=struct.unpack('<I',b[12:16])[0];j=json.loads(b[20:20+n]);rest=b[20+n:]
        for m in j['materials']:
            e=m.pop('extensions',{}).get('KHR_materials_pbrSpecularGlossiness',{});q={'metallicFactor':0,'roughnessFactor':.85}
            if 'diffuseTexture' in e:q['baseColorTexture']=e['diffuseTexture']
            m['pbrMetallicRoughness']=q
            if m.get('alphaMode')=='BLEND':m['alphaMode']='MASK';m['alphaCutoff']=.5
        for k in('extensionsUsed','extensionsRequired'):j.pop(k,None)
        s=json.dumps(j).encode();s+=b' '*(-len(s)%4);open(p,'wb').write(struct.pack('<4sII',b'glTF',2,20+len(s)+len(rest))+struct.pack('<I4s',len(s),b'JSON')+s+rest)
    return p
SM=lambda a,b,x:(lambda q:q*q*(3-2*q))(min(1,max(0,(x-a)/(b-a))))
# --- the story, on the film's own clock (seconds)
T0,CALM,BACK,T1=25.9,29.35,35.2,43.7
light=lambda t:SM(CALM-.55,CALM+.75,t)*(1-SM(BACK-.75,BACK+.15,t))
def wind(t):  # + blows left to right, - right to left
    g=.80+.13*math.sin(t*2.3+.4)+.09*math.sin(t*5.1+1.7)+.05*math.sin(t*9.7)
    return g*(1-SM(CALM-.7,CALM+.35,t))-1.25*g*SM(BACK-.35,BACK+.35,t)
f_px=1303/1080;HOR=1330/1920
def camera(t):u=SM(T0-1,T1+1,t);k=SM(36.6,46.2,t);return Vector((.6-1.0*u-1.0*k,-33+5.0*u+13.5*k,3.6+.9*u-1.9*k))      # last: in towards the lit windows
rng=np.random.default_rng(5)
bpy.ops.wm.read_factory_settings(use_empty=True);S=bpy.context.scene;MOV=[]
def link(o):S.collection.objects.link(o);return o
def imp(p):
    old=set(bpy.data.objects);bpy.ops.import_scene.gltf(filepath=p);bpy.context.view_layer.update();return [o for o in bpy.data.objects if o not in old]
def mem():
    try:
        import resource;return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2)
    except ImportError:return -1
LITE=os.environ.get('YARD_LITE')
def drop(O):
    import gc
    for m in {o.data for o in O}:bpy.data.meshes.remove(m)      # takes its objects with it
    gc.collect();print('memory GB',mem(),flush=True)
def leafy(m,k=.38):
    nt=m.node_tree;p=next((n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'),None)
    if p is None or not p.inputs['Alpha'].is_linked or not p.inputs['Base Color'].is_linked:return
    al=p.inputs['Alpha'].links[0].from_socket;co=p.inputs['Base Color'].links[0].from_socket;nt.links.remove(p.inputs['Alpha'].links[0]);p.inputs['Alpha'].default_value=1
    tl=nt.nodes.new('ShaderNodeBsdfTranslucent');nt.links.new(co,tl.inputs[0]);a=nt.nodes.new('ShaderNodeMixShader');a.inputs[0].default_value=k;nt.links.new(p.outputs[0],a.inputs[1]);nt.links.new(tl.outputs[0],a.inputs[2])
    tr=nt.nodes.new('ShaderNodeBsdfTransparent');b=nt.nodes.new('ShaderNodeMixShader');nt.links.new(al,b.inputs[0]);nt.links.new(tr.outputs[0],b.inputs[1]);nt.links.new(a.outputs[0],b.inputs[2])
    nt.links.new(b.outputs[0],next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output).inputs[0])
def pts(me):a=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',a);return a.reshape(-1,3)
def put(me,a):me.vertices.foreach_set('co',a.astype(np.float32).ravel());me.update()
def baked(o):me=o.data.copy();me.transform(o.matrix_world);return me
# --- house
H=imp(cottage());R=Matrix.Rotation(math.radians(-40-6),4,'Z')
for o in H:
    if o.parent is None:o.matrix_world=R @ Matrix.Scale(.01,4) @ o.matrix_world
bpy.context.view_layer.update();GLOW=[]
for m in {s.material for o in H if o.type=='MESH' for s in o.material_slots}:
    nt=m.node_tree;p=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED');ti=next((n for n in nt.nodes if n.type=='TEX_IMAGE'),None)
    if ti is None:continue
    hv=nt.nodes.new('ShaderNodeHueSaturation');ln=p.inputs['Base Color'].links[0];src=ln.from_socket;nt.links.remove(ln);nt.links.new(src,hv.inputs['Color']);nt.links.new(hv.outputs[0],p.inputs['Base Color'])
    if 'Ivy' in m.name:hv.inputs['Hue'].default_value=.455;hv.inputs['Saturation'].default_value=1.15;hv.inputs['Value'].default_value=.42;leafy(m,.3);continue
    if 'Roof' in m.name:hv.inputs['Saturation'].default_value=.62;hv.inputs['Value'].default_value=.62;p.inputs['Roughness'].default_value=.5
    if 'Wall' in m.name:hv.inputs['Value'].default_value=.80;hv.inputs['Saturation'].default_value=.95;p.inputs['Roughness'].default_value=.7
    bw=nt.nodes.new('ShaderNodeRGBToBW');nt.links.new(ti.outputs[0],bw.inputs[0]);bu=nt.nodes.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.55;bu.inputs['Distance'].default_value=.03;nt.links.new(bw.outputs[0],bu.inputs['Height']);nt.links.new(bu.outputs[0],p.inputs['Normal'])
    if 'Unique' in m.name:  # window glass sits in one corner of this picture: dark and shiny by day, lamp-lit in the storm
        im=ti.image;w,h=im.size;px=np.empty(w*h*4,np.float32);im.pixels.foreach_get(px);px=px.reshape(h,w,4);g=np.zeros((h,w),np.float32);b=px[:int(h*.289),:int(w*.517)];g[:b.shape[0],:b.shape[1]]=(b[...,1]>b[...,0]*1.35)&(b[...,:3].mean(-1)<.35)
        k=bpy.data.images.new('glass',w,h,is_data=True);q=np.repeat(g[...,None],4,2);q[...,3]=1;k.pixels.foreach_set(q.ravel());kt=nt.nodes.new('ShaderNodeTexImage');kt.image=k;uv=ti.inputs[0].links[0].from_socket if ti.inputs[0].is_linked else None
        if uv:nt.links.new(uv,kt.inputs[0])
        r=nt.nodes.new('ShaderNodeMapRange');r.inputs['To Min'].default_value=.85;r.inputs['To Max'].default_value=.06;nt.links.new(kt.outputs[0],r.inputs[0]);nt.links.new(r.outputs[0],p.inputs['Roughness'])
        no=nt.nodes.new('ShaderNodeTexNoise');no.inputs['Scale'].default_value=.9;tc=nt.nodes.new('ShaderNodeNewGeometry');nt.links.new(tc.outputs['Position'],no.inputs['Vector']);mu=nt.nodes.new('ShaderNodeMath');mu.operation='MULTIPLY';nt.links.new(kt.outputs[0],mu.inputs[0]);pw=nt.nodes.new('ShaderNodeMapRange');pw.inputs['From Min'].default_value=.3;pw.inputs['From Max'].default_value=.7;pw.inputs['To Min'].default_value=.12;pw.inputs['To Max'].default_value=1.25;nt.links.new(no.outputs[0],pw.inputs[0]);nt.links.new(pw.outputs[0],mu.inputs[1])
        g2=nt.nodes.new('ShaderNodeMath');g2.operation='MULTIPLY';nt.links.new(mu.outputs[0],g2.inputs[0]);nt.links.new(g2.outputs[0],p.inputs['Emission Strength']);p.inputs['Emission Color'].default_value=(1,.60,.27,1);GLOW.append(g2.inputs[1])
lp=bpy.data.lights.new('porch','POINT');lp.color=(1,.62,.3);lp.shadow_soft_size=.08;PO=link(bpy.data.objects.new('porch',lp))
P=np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in H if o.type=='MESH' and 'EntryHall_Floor' in o.name]);PO.location=(P[:,0].mean(),P[:,1].mean(),2.1);print('porch at',PO.location)
# --- ground
def hill(x,y):
    r=np.hypot(x,y);far=np.clip((r-16)/60,0,1)**1.3
    return far*(-2.2+1.3*np.sin(x*.031+1)*np.cos(y*.023)+.5*np.sin(x*.09+y*.05))+np.clip((y-250)/900,0,1)**1.5*(36+20*np.sin(x*.0041+.7)+9*np.sin(x*.013+2))+.03*np.sin(x*1.3)*np.sin(y*1.1)
def sheet(xs,ys):
    X,Y=np.meshgrid(xs,ys);Z=hill(X,Y);n,m=X.shape;i=np.arange(n*m).reshape(n,m);F=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4);me=bpy.data.meshes.new('g');me.from_pydata(np.stack([X,Y,Z],-1).reshape(-1,3).tolist(),[],F.tolist());me.shade_smooth();return me
sp=lambda n,a,p:np.sign(np.linspace(-1,1,n))*np.abs(np.linspace(-1,1,n))**p*a
GR=link(bpy.data.objects.new('ground',sheet(sp(260,1500,2.6),np.concatenate([np.linspace(-40,40,160),40+np.linspace(0,1,120)[1:]**2.4*1700]))))
m=bpy.data.materials.new('turf');m.use_nodes=True;nt=m.node_tree;p=nt.nodes['Principled BSDF'];p.inputs['Roughness'].default_value=.95;GR.data.materials.append(m)
geo=nt.nodes.new('ShaderNodeNewGeometry')
def T(n,kind,sc,cs):
    t=nt.nodes.new('ShaderNodeTexImage');t.image=bpy.data.images.load(tex(n,kind));t.image.colorspace_settings.name=cs;q=nt.nodes.new('ShaderNodeVectorMath');q.operation='SCALE';q.inputs[3].default_value=sc;nt.links.new(geo.outputs['Position'],q.inputs[0]);nt.links.new(q.outputs[0],t.inputs[0]);return t.outputs[0]
def mix(f,a,b,mode='MIX'):
    x=nt.nodes.new('ShaderNodeMix');x.data_type='RGBA';x.blend_type=mode
    for s,v in((x.inputs[0],f),(x.inputs[6],a),(x.inputs[7],b)):
        if hasattr(v,'node'):nt.links.new(v,s)
        else:s.default_value=v
    return x.outputs[2]
def noise(sc,lo,hi,det=4):
    n=nt.nodes.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=sc;n.inputs['Detail'].default_value=det;nt.links.new(geo.outputs['Position'],n.inputs['Vector']);r=nt.nodes.new('ShaderNodeMapRange');r.inputs[1].default_value=lo;r.inputs[2].default_value=hi;nt.links.new(n.outputs[0],r.inputs[0]);return r.outputs[0]
gc=mix(.90,T('leafy_grass','Diffuse',.45,'sRGB'),(.017,.027,.007,1));vo=nt.nodes.new('ShaderNodeTexVoronoi');vo.inputs['Scale'].default_value=.0065;nt.links.new(geo.outputs['Position'],vo.inputs['Vector']);hs=nt.nodes.new('ShaderNodeSeparateColor');nt.links.new(vo.outputs['Color'],hs.inputs[0])
fields=mix(hs.outputs[0],(.050,.090,.022,1),(.13,.145,.045,1));sx=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(geo.outputs['Position'],sx.inputs[0]);fr=nt.nodes.new('ShaderNodeMapRange');fr.inputs[1].default_value=45;fr.inputs[2].default_value=140;nt.links.new(sx.outputs[1],fr.inputs[0]);gc=mix(fr.outputs[0],gc,fields)
# gravel path from the porch towards the camera
PX,PY=PO.location.x,PO.location.y
def path_x(y):return PX+(y-PY)*-.12+.9*np.sin((y-PY)*.13)
va=GR.data.color_attributes.new('path','FLOAT_COLOR','POINT');g=pts(GR.data);d=np.abs(g[:,0]-path_x(g[:,1]));w=np.clip((.86-d)/.40,0,1)*(g[:,1]<PY+.5);va.data.foreach_set('color',np.repeat(w[:,None],4,1).astype(np.float32).ravel())
at=nt.nodes.new('ShaderNodeAttribute');at.attribute_name='path';ms=nt.nodes.new('ShaderNodeMath');ms.operation='SUBTRACT';nt.links.new(at.outputs['Fac'],ms.inputs[0]);nt.links.new(noise(2.2,.9,.1),ms.inputs[1]);ms.inputs[1].default_value=.3
mr=nt.nodes.new('ShaderNodeMapRange');mr.inputs[1].default_value=.0;mr.inputs[2].default_value=.25;nt.links.new(ms.outputs[0],mr.inputs[0]);gc=mix(mr.outputs[0],gc,mix(.62,T('gravel_floor_02','Diffuse',.5,'sRGB'),(.045,.038,.030,1)));nt.links.new(gc,p.inputs['Base Color'])
rr=nt.nodes.new('ShaderNodeMapRange');rr.inputs['To Min'].default_value=.8;rr.inputs['To Max'].default_value=.34;nt.links.new(mr.outputs[0],rr.inputs[0]);nt.links.new(rr.outputs[0],p.inputs['Roughness']);nm=nt.nodes.new('ShaderNodeNormalMap');nm.inputs[0].default_value=.8;nt.links.new(T('leafy_grass','nor_gl',.45,'Non-Color'),nm.inputs[1]);nt.links.new(nm.outputs[0],p.inputs['Normal'])
# --- plants that lean with the wind. Each mesh keeps its resting shape; every frame it is pushed over, more the higher up it is
def sway(me,z0,top,lean,flut,ph,hard=1.7):
    b=pts(me).copy();h=np.clip((b[:,2]-z0)/top,0,1.2);MOV.append((me,b,(h**hard*top*lean).astype(np.float32),((h**.8)*flut).astype(np.float32),(b[:,0]*1.7+b[:,1]*2.3+b[:,2]*1.1+ph).astype(np.float32),ph))
def blow(t):
    W=wind(t)
    for me,b,L,F,q,ph in MOV:
        g=W*(1+.16*math.sin(t*3.1+ph)+.09*math.sin(t*7.3+ph*2));a=abs(W)+.05;v=b.copy();dx=g*L+F*a*np.sin(t*17+q*2.1)+F*a*.6*np.sin(t*29+q*5.3);v[:,0]+=dx;v[:,1]+=F*a*np.sin(t*21+q*3.7)+.10*g*L*math.sin(ph);v[:,2]-=.42*np.abs(g)*L*np.clip(np.abs(g)*L/np.maximum(L.max(),1e-6),0,1)+F*a*.5*np.sin(t*25+q*4.1);put(me,v)
def tree(n,x,y,H_,rot,lean,ph,res='1k',copies=()):
    O=[o for o in imp(haven(n,res)) if o.type=='MESH'];V=np.concatenate([np.array([o.matrix_world @ Vector(c) for c in o.bound_box]) for o in O]);lo,hi=V.min(0),V.max(0);print(n,'size',(hi-lo).round(1),'polys',sum(len(o.data.polygons) for o in O))
    s=H_/(hi[2]-lo[2]);c=(lo+hi)/2;M=Matrix.Rotation(rot,4,'Z') @ Matrix.Scale(s,4) @ Matrix.Translation((-c[0],-c[1],-lo[2]))
    for o in O:
        me=baked(o);me.transform(M);[leafy(k) for k in me.materials if k];z=float(hill(np.array(x*1.),np.array(y*1.)))-.12;q=link(bpy.data.objects.new(n,me));q.location=(x,y,z);sway(me,H_*.12,H_,lean,.06,ph)
        for X,Y,sc in copies:
            q=link(bpy.data.objects.new(n,me));q.location=(X,Y,float(hill(np.array(X*1.),np.array(Y*1.)))-.3);q.scale=(sc,sc,sc)
    drop(O)
far=lambda n,a,b,s:[(float(rng.uniform(-.42,.42)*Y),float(Y),float(rng.uniform(.8,1.3)*s)) for Y in rng.uniform(a,b,n)]
if not LITE:tree('island_tree_01',10.2,5.0,12.5,.8,.34,.3,copies=far(38,110,640,1.0)+[(-19,33,.85),(5,70,.9)]);tree('tree_small_02',-10.6,6.0,12.0,2.1,.46,1.9,copies=far(38,90,640,1.05)+[(17.5,24,.9)])
def clumps(n,res,hgt,spots,lean,sc,rots=5):
    O=[o for o in imp(haven(n,res)) if o.type=='MESH'];B=[]
    for o in O:
        for k in range(rots):
            me=baked(o);c=np.array([v[:] for v in o.bound_box]);M=o.matrix_world;w=np.array([M @ Vector(v) for v in o.bound_box]);lo,hi=w.min(0),w.max(0);s=hgt/max(hi[2]-lo[2],1e-3);me.transform(Matrix.Rotation(k*6.283/rots+.3,4,'Z') @ Matrix.Scale(s,4) @ Matrix.Translation((-(lo[0]+hi[0])/2,-(lo[1]+hi[1])/2,-lo[2])));[leafy(q) for q in me.materials if q and 'l_'!=q.name[:2]];sway(me,0,hgt,lean,.012*hgt/.3,k*1.3+len(B),1.4);B.append(me)
    Z=hill(spots[:,0],spots[:,1])
    for (x,y),z,i in zip(spots,Z,rng.integers(0,len(B),len(spots))):
        q=link(bpy.data.objects.new(n,B[i]));q.location=(x,y,z-.02);r=rng.uniform(*sc);q.scale=(r,r,r*rng.uniform(.8,1.15))
    drop(O)
    print(n,'pieces',len(B),'placed',len(spots))
# where the house stands: keep grass off its floor and off the path
hp=np.concatenate([np.array([(o.matrix_world @ v.co)[:] for v in o.data.vertices]) for o in H if o.type=='MESH' and('Walls' in o.name or 'Floor' in o.name)]);hp=hp[hp[:,2]<.8]
from mathutils import geometry
hull=hp[geometry.convex_hull_2d([Vector(p_[:2]) for p_ in hp])][:,:2];c0=hull.mean(0)
def inside(q,g=1.0):
    a=c0+(hull-c0)*g;b=np.roll(a,-1,0);s=(b[None,:,0]-a[None,:,0])*(q[:,None,1]-a[None,:,1])-(b[None,:,1]-a[None,:,1])*(q[:,None,0]-a[None,:,0]);return (s>0).all(1)|(s<0).all(1)
def scatter(n,y0,y1):
    y=y0+(y1-y0)*rng.random(n)**1.2;x=rng.uniform(-1,1,n)*(.47*(y+34.5)+2.5);q=np.stack([x,y],1);return q[~inside(q,.99)&(np.abs(x-path_x(y))>np.where(y<PY+.5,1.0+.25*np.sin(y*3+x),0))]
def lawn(n,hgt,spots,lean,V=8,per=46,rad=.42):
    O=[o for o in imp(haven(n,'1k')) if o.type=='MESH'];pcs=[]
    for o in O:me=baked(o);v=pts(me);c=(v.min(0)+v.max(0))/2;me.transform(Matrix.Translation((-c[0],-c[1],-v[:,2].min())));pcs.append((me,float(np.ptp(v[:,2]))))
    top=max(h for _,h in pcs);mats=list({k for me,_ in pcs for k in me.materials if k});[leafy(k,.45) for k in mats];B=[]
    for m in mats:
        nt=m.node_tree
        for q in [q for q in nt.nodes if q.type in('BSDF_PRINCIPLED','BSDF_TRANSLUCENT')]:
            i=q.inputs[0]
            if i.is_linked:s_=i.links[0].from_socket;h_=nt.nodes.new('ShaderNodeHueSaturation');h_.inputs['Hue'].default_value=.488;h_.inputs['Saturation'].default_value=1.0;h_.inputs['Value'].default_value=3.1;nt.links.new(s_,h_.inputs['Color']);nt.links.new(h_.outputs[0],i)
            if q.type=='BSDF_PRINCIPLED':q.inputs['Roughness'].default_value=.42
    keep={m.name for m,_ in pcs}|{b.name for b,*_ in MOV}
    for k in range(V):
        ob=[];keep|={b.name for b in B}
        for _ in range(per):
            me,h=pcs[rng.integers(len(pcs))];a,q=rng.uniform(0,6.283),rad*math.sqrt(rng.random());f=hgt/top*rng.uniform(.75,1.3);o=bpy.data.objects.new('b',me.copy());link(o);o.matrix_world=Matrix.Translation((q*math.cos(a),q*math.sin(a),0)) @ Matrix.Rotation(rng.uniform(0,6.283),4,'Z') @ Matrix.Scale(f,4);ob.append(o)
        bpy.context.view_layer.update()
        with bpy.context.temp_override(active_object=ob[0],object=ob[0],selected_objects=ob,selected_editable_objects=ob):bpy.ops.object.join()
        me=ob[0].data.copy();me.transform(ob[0].matrix_world);bpy.data.meshes.remove(ob[0].data);[bpy.data.meshes.remove(z) for z in list(bpy.data.meshes) if z.users==0 and z is not me and z.name not in keep];sway(me,0,hgt,lean,.012,k*1.3,1.4);B.append(me)
    Z=hill(spots[:,0],spots[:,1])
    for (x,y),z,i in zip(spots,Z,rng.integers(0,V,len(spots))):q=link(bpy.data.objects.new(n,B[i]));q.location=(x,y,z-.015);r=rng.uniform(.75,1.2);q.scale=(r,r,r*rng.uniform(.7,1.15))
    drop(O)
    print('lawn size','polys',sum(len(b.polygons) for b in B),'placed',len(spots))
lawn('grass_medium_01',.17,scatter(17000,-31.8,42),.6)
k=np.linspace(0,1,260,endpoint=False);e=np.array([hull[int(u*len(hull))]*(1-(u*len(hull))%1)+hull[(int(u*len(hull))+1)%len(hull)]*((u*len(hull))%1) for u in k]);e=c0+(e-c0)*rng.uniform(1.03,1.12,(len(e),1));e=e[np.hypot(e[:,0]-PX,e[:,1]-PY)>2.4]
clumps('shrub_04','1k',.75,e[rng.random(len(e))<.62],.22,(.6,1.3),3);clumps('grass_medium_01','1k',.34,e,.4,(.7,1.3),2)
hx=np.concatenate([np.stack([np.linspace(-21,-5.5,60),13.5+rng.normal(0,.3,60)],1),np.stack([np.linspace(7.5,24,64),14.5+rng.normal(0,.3,64)],1)]);clumps('searsia_lucida','1k',1.9,hx,.16,(.75,1.2),3)
# --- light
w=bpy.data.worlds.new('w');S.world=w;w.use_nodes=True;nt=w.node_tree;bg=nt.nodes['Background'];u=np.linspace(-math.pi,math.pi,512,endpoint=False);v=np.linspace(-math.pi/2,math.pi/2,256)[:,None]
bowl=1/(1+np.exp((np.degrees(v)-29-3*np.sin(u*2))/2.2));E=np.empty((256,512,4),np.float32);E[...,3]=1;E[...,:3]=bowl[...,None]*np.array([.56,.60,.66])+(1-bowl[...,None])*np.array([.055,.13,.36]);E[np.degrees(v[:,0])<0,:,:3]=(.10,.12,.07)
ei=bpy.data.images.new('eye',512,256,float_buffer=True,is_data=True);ei.pixels.foreach_set(E.ravel());et=nt.nodes.new('ShaderNodeTexEnvironment');et.image=ei;wm=nt.nodes.new('ShaderNodeMix');wm.data_type='RGBA';wm.inputs[6].default_value=(.150,.182,.210,1);nt.links.new(et.outputs[0],wm.inputs[7]);nt.links.new(wm.outputs[2],bg.inputs[0])
sl=bpy.data.lights.new('sun','SUN');sl.color=(1,.90,.74);sl.angle=.012;SU=link(bpy.data.objects.new('sun',sl));d=Vector((-.80,-.42,.74)).normalized();SU.rotation_euler=d.to_track_quat('Z','Y').to_euler()
cd=bpy.data.cameras.new('c');CA=link(bpy.data.objects.new('c',cd));S.camera=CA;CA.rotation_euler=(math.pi/2,0,0);cd.sensor_fit='HORIZONTAL';cd.sensor_width=36;cd.lens=36*f_px;cd.shift_y=(HOR-.5)*1920/1080;cd.clip_end=4000
if __name__=='__main__':
    out,W,N=os.path.abspath(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]);os.makedirs(out,exist_ok=True);import time
    S.render.engine='CYCLES';S.cycles.samples=N;S.cycles.use_adaptive_sampling=True;S.cycles.adaptive_threshold=.03;S.cycles.use_denoising=True;S.cycles.max_bounces=6;S.cycles.transparent_max_bounces=24;S.cycles.sample_clamp_indirect=4;S.render.use_persistent_data=True;S.render.film_transparent=True;S.render.resolution_x=W;S.render.resolution_y=W*16//9
    S.view_layers[0].use_pass_z=True;I=S.render.image_settings
    try:I.media_type='MULTI_LAYER_IMAGE'
    except Exception:pass
    I.file_format='OPEN_EXR_MULTILAYER';I.color_depth='16'
    for t in map(float,sys.argv[4:]):
        k=time.time();L=light(t);blow(t);CA.location=camera(t);wm.inputs[0].default_value=L;sl.energy=8.5*L;lp.energy=60*(1-.85*L)
        for g in GLOW:g.default_value=1.9*(1-L)+.02
        S.cycles.seed=7;S.render.filepath=os.path.join(out,f'y{t:06.2f}.exr');bpy.ops.render.render(write_still=True);print('FRAME',t,'light',round(L,2),'wind',round(wind(t),2),'peak GB',mem(),round(time.time()-k,1),'s',flush=True)
