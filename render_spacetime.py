"""The rendered space-time drawings of Figs. 1 and 6(b), (c). Needs Blender as a Python module (pip install bpy).

Every curve and surface is calculated from the formulas of the paper: light cones r = L -+ t, shell r = cos t (units of the largest radius), light in the second ball r = r0 + |t|.
Time is the vertical direction, one dimension of space is left out. The transparent surfaces do not bend light, so that straight lines stay straight.
Run: python3 render_spacetime.py interval 1700 110 render_interval.png 4        (scene, width in pixels, samples, file, threads; about 5 minutes)
     python3 render_spacetime.py ball1 1000 96 render_ball1.png 4, and the same for ball2
Next to each picture a file .json is written with the places of the points that carry letters; render_places.json collects them for the figure script.
"""
import bpy, math, sys, json
import numpy as np
from scipy.optimize import brentq
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

def lin(h): return tuple(((int(h[i:i+2],16)/255+0.055)/1.055)**2.4 if int(h[i:i+2],16)/255>0.04045 else int(h[i:i+2],16)/255/12.92 for i in (1,3,5))+(1,)
BLUE,ORANGE,INK,GOLD="#1f5fa8","#c8571b","#15181c","#f2f2f2"
sc=None
def reset():
    global sc
    bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
def solid(name,col,rough=0.35,metal=0.0,coat=0.3,emit=0.0):
    m=bpy.data.materials.new(name); m.use_nodes=True; b=m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value=lin(col); b.inputs["Roughness"].default_value=max(rough,0.6); b.inputs["Metallic"].default_value=0; b.inputs["Coat Weight"].default_value=0; b.inputs["Specular IOR Level"].default_value=0.25
    if emit: b.inputs["Emission Color"].default_value=lin(col); b.inputs["Emission Strength"].default_value=emit
    return m
def film(name,col,a0,a1,rough=0.12,blend=0.35):
    """a thin tinted film: opacity a0 seen face on, a1 seen edge on; does not bend light"""
    m=bpy.data.materials.new(name); m.use_nodes=True; N,L=m.node_tree.nodes,m.node_tree.links
    b=N["Principled BSDF"]; b.inputs["Base Color"].default_value=lin(col); b.inputs["Roughness"].default_value=0.6; b.inputs["Coat Weight"].default_value=0; b.inputs["Specular IOR Level"].default_value=0.2
    tr=N.new("ShaderNodeBsdfTransparent"); mx=N.new("ShaderNodeMixShader"); lw=N.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value=blend
    mr=N.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value=a0; mr.inputs["To Max"].default_value=a1
    L.new(lw.outputs["Facing"],mr.inputs["Value"]); L.new(mr.outputs["Result"],mx.inputs["Fac"]); L.new(tr.outputs[0],mx.inputs[1]); L.new(b.outputs[0],mx.inputs[2]); L.new(mx.outputs[0],N["Material Output"].inputs["Surface"])
    return m
def add(ob,mat):
    ob.data.materials.append(mat); sc.collection.objects.link(ob); return ob
def tube(pts,rad,mat,cyclic=False):
    c=bpy.data.curves.new("c","CURVE"); c.dimensions="3D"; c.bevel_depth=rad; c.bevel_resolution=6; c.use_fill_caps=True
    s=c.splines.new("POLY"); s.points.add(len(pts)-1)
    for p,q in zip(s.points,pts): p.co=(*map(float,q),1)
    s.use_cyclic_u=cyclic
    return add(bpy.data.objects.new("c",c),mat)
def ball(p,rad,mat):
    me=bpy.data.meshes.new("s"); import bmesh; bm=bmesh.new(); bmesh.ops.create_uvsphere(bm,u_segments=48,v_segments=24,radius=rad); bm.to_mesh(me); bm.free()
    for f in me.polygons: f.use_smooth=True
    o=bpy.data.objects.new("s",me); o.location=tuple(map(float,p)); return add(o,mat)
def turn(prof,mat,a0=0,a1=2*math.pi,n=240,smooth=True):
    """surface of revolution of the profile [(r,t),...] about the clock"""
    a=np.linspace(a0,a1,n+1); V=[(r*math.cos(b),r*math.sin(b),t) for b in a for r,t in prof]; m=len(prof)
    F=[(i*m+j,(i+1)*m+j,(i+1)*m+j+1,i*m+j+1) for i in range(n) for j in range(m-1)]
    me=bpy.data.meshes.new("t"); me.from_pydata(V,[],F); me.update()
    for f in me.polygons: f.use_smooth=smooth
    return add(bpy.data.objects.new("t",me),mat)
def sheet(poly,ang,mat,off=0.0):
    """the region bounded by the polygon [(r,t),...] in the half-plane of azimuth ang"""
    V=[(r*math.cos(ang)-off*math.sin(ang),r*math.sin(ang)+off*math.cos(ang),t) for r,t in poly]
    me=bpy.data.meshes.new("f"); me.from_pydata(V,[],[tuple(range(len(V)))]); me.update(); return add(bpy.data.objects.new("f",me),mat)
def area(loc,size,power,col=(1,1,1)):
    l=bpy.data.lights.new("a","AREA"); l.energy=power; l.size=size; l.color=col; o=bpy.data.objects.new("a",l); o.location=loc
    o.rotation_euler=(-Vector(loc)).to_track_quat("-Z","Y").to_euler(); sc.collection.objects.link(o)
def studio(world=0.38):
    w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(1,1,1,1); w.node_tree.nodes["Background"].inputs[1].default_value=world
    area((-4.5,-5,6),2.6,430); area((6,-3,1.5),4.0,170,(0.86,0.93,1)); area((1.5,6,4),2.5,520); area((0,-7,-3),5.0,60)
def camera(el,az,dist,center,height,W,H):
    c=bpy.data.cameras.new("cam"); o=bpy.data.objects.new("cam",c); sc.collection.objects.link(o); sc.camera=o
    d=Vector((math.cos(el)*math.sin(az),-math.cos(el)*math.cos(az),math.sin(el))); o.location=Vector(center)+dist*d; o.rotation_euler=d.to_track_quat("Z","Y").to_euler()
    c.sensor_fit="VERTICAL"; c.angle=2*math.atan(height/2/dist); sc.render.resolution_x,sc.render.resolution_y=W,H
def render(path,samples,labels):
    r=sc.render; r.engine="CYCLES"; sc.cycles.samples=samples; sc.cycles.use_denoising=True; sc.cycles.max_bounces=12; sc.cycles.transparent_max_bounces=32; r.film_transparent=True
    r.threads_mode="FIXED"; r.threads=int(sys.argv[5]) if len(sys.argv)>5 else 2; sc.view_settings.view_transform="Standard"; sc.view_settings.look="None"; r.image_settings.file_format="PNG"; r.image_settings.color_mode="RGBA"; r.filepath=path
    bpy.context.view_layer.update()
    pos={k:tuple(world_to_camera_view(sc,sc.camera,Vector(v)))[:2] for k,v in labels.items()}
    json.dump(pos,open(path+".json","w")); bpy.ops.render.render(write_still=True)

def interval(W,samples,out):
    reset(); studio()
    glass=film("glass","#2f79cf",0.13,0.80,0.10,0.42); rim=solid("rim","#184a86",0.25,0.4); ray=solid("ray","#3f78bd",0.8,0,0); ink=solid("ink",INK,0.25,0.6); blue=solid("blue","#0f4fa8",0.28,0,0.6,0.0); org=solid("org",ORANGE,0.28,0,0.6,0.0); gold=solid("gold",GOLD,0.25,0.8); grid=solid("grid","#4f5a68",0.8,0,0)
    e=0.0015
    turn([(0,-1),(1-e,-e)],glass); turn([(1-e,e),(0,1)],glass)
    a=np.linspace(0,2*math.pi,361)[:-1]
    tube([(math.cos(b),math.sin(b),0) for b in a],0.0085,rim,True)
    for h in (0.25,0.5,0.75):
        for s in (1,-1): tube([((1-h)*math.cos(b),(1-h)*math.sin(b),s*h) for b in a],0.0028,ray,True)
    for b in np.linspace(0,2*math.pi,25)[:-1]:
        tube([(0,0,-1),(math.cos(b),math.sin(b),0),(0,0,1)],0.0020,ray)
    # space at the middle time: a grid with the spacing L/4
    R=1.62
    for k in range(-6,7):
        y=k/4; h=math.sqrt(R*R-y*y)
        for lo,hi in ((-h,-math.sqrt(max(1-y*y,0))),(math.sqrt(max(1-y*y,0)),h)) if abs(y)<1 else ((-h,h),):
            tube([(lo,y,0),(hi,y,0)],0.0022,grid); tube([(y,lo,0),(y,hi,0)],0.0022,grid)
    tube([(R*math.cos(b),R*math.sin(b),0) for b in a],0.0030,grid,True)
    # the clock with its ticks
    tube([(0,0,-1.42),(0,0,1.42)],0.017,ink)
    for k in range(-3,4): ball((0,0,k/4),0.030,gold)
    ball((0,0,-1),0.047,ink); ball((0,0,1),0.047,ink)
    # a particle that crosses and one that misses
    p0,v=np.array([0.46,-0.30]),np.array([0.20,0.12])
    g=lambda t:np.linalg.norm(p0+v*t)+abs(t)-1
    t1,t2=brentq(g,-1,0),brentq(g,0,1); at=lambda t:(*(p0+v*t),t)
    tube([at(-1.35),at(1.35)],0.020,blue); ball(at(t1),0.042,blue); ball(at(t2),0.042,blue)
    q0,w=np.array([-1.36,-0.22]),np.array([0.17,0.05]); bt=lambda t:(*(q0+w*t),t)
    assert min(np.linalg.norm(q0+w*t)+abs(t) for t in np.linspace(-1.5,1.5,999))>1
    tube([bt(-1.30),bt(1.30)],0.020,org)
    camera(math.radians(19),math.radians(0),14,(0,0,0),3.12,W,int(W*0.86))
    render(out,samples,{"p":(0,0,-1),"q":(0,0,1),"clock":(0,0,1.42),"in":at(1.35),"out":bt(1.30),"edge":(math.cos(-0.5),math.sin(-0.5),0),"conq":(0.45,0,0.55),"conp":(0.45,0,-0.55),"space":(1.45,-0.7,0)})

def section(which,W,samples,out,tau=2.8,cut=(-146,-44)):
    """one of the two flat balls, r <= cos t in units of the largest radius, with a sector removed; the interval in blue"""
    reset(); studio(0.75)
    al=brentq(lambda a:a+math.cos(a)-tau/2,0,1.2); r0=math.cos(al)-al; H=math.pi/2; c0,c1=math.radians(cut[1]),math.radians(cut[0]+360)
    outside=solid("shell","#dda27c",0.42,0.15,0.3); edge=solid("edge","#8f3a0c",0.3,0.3); dust=solid("dust","#a34a14",0.7,0.0,0.0); face=solid("face","#7fb0e4",0.5,0,0.15); body=solid("body","#3f80c8",0.30,0,0.5); ray=solid("ray","#0c3f86",0.25,0.2,0.6); ink=solid("ink",INK,0.25,0.6); gold=solid("gold",GOLD,0.25,0.8); grey=solid("grey","#7c838c",0.4,0.5)
    t=np.linspace(-H,H,241); shell=[(math.cos(x),x) for x in t]
    turn(shell,outside,c0,c1)
    for k in range(19):                                                         # world lines of the dust
        b=c0+(c1-c0)*k/18; tube([((r+0.003)*math.cos(b),(r+0.003)*math.sin(b),x) for r,x in shell],0.0035 if 0<k<18 else 0.013,dust if 0<k<18 else edge)
        if 0<k<18: tube([((r-0.003)*math.cos(b),(r-0.003)*math.sin(b),x) for r,x in shell],0.0035,dust)
    for k in range(-4,5):                                                       # equal steps of the proper time sin t of the dust
        x=math.asin(k/5); a=np.linspace(c0,c1,200)
        for d in (0.003,-0.003): tube([((math.cos(x)+d)*math.cos(b),(math.cos(x)+d)*math.sin(b),x) for b in a],0.0035,dust)
    u=np.linspace(-al,al,61); wall=[(math.cos(x)-0.006,x) for x in u]
    if which==1:
        turn([(0,-tau/2)]+wall+[(0,tau/2)],body,c0,c1); poly=[(0,-tau/2)]+[(r+0.006,x) for r,x in wall]+[(0,tau/2)]
    else:
        turn([(r0,0)]+wall+[(r0,0)],body,c0,c1); poly=[(r0,0)]+[(r+0.006,x) for r,x in wall]
    for b,sg in ((c0,-1),(c1,1)):
        sheet(poly,b,face,sg*0.003)
        P=lambda r,x:(r*math.cos(b)-sg*0.004*math.sin(b),r*math.sin(b)+sg*0.004*math.cos(b),x)
        if which==1: L=([P(0,-tau/2),P(math.cos(al),-al)],[P(math.cos(al),al),P(0,tau/2)])
        else: L=([P(math.cos(al),-al),P(r0,0)],[P(r0,0),P(math.cos(al),al)])
        for q in L: tube(q,0.0125,ray)
        for x in (-al,al): ball(P(math.cos(al),x),0.034,ray)
        if which==2: ball(P(r0,0),0.022,ray)
    if which==1:
        tube([(0,0,-H),(0,0,H)],0.017,ink)
        for k in range(-3,4): ball((0,0,k*tau/8),0.030,gold)
        for x in (-1,1): ball((0,0,x*tau/2),0.045,ink)
    else: tube([(0,0,-H),(0,0,H)],0.010,grey)
    camera(math.radians(21),math.radians(-9),14,(0,0,0),3.50,W,int(W*1.52))
    render(out,samples,{"p":(0,0,-tau/2),"q":(0,0,tau/2),"centre":(0,0,0.95),"bottom":(0,0,-H),"top":(0,0,H),"in":(math.cos(al)*math.cos(c0),math.cos(al)*math.sin(c0),-al),"out":(math.cos(al)*math.cos(c0),math.cos(al)*math.sin(c0),al),"r0":(r0*math.cos(c0),r0*math.sin(c0),0),"shell":(math.cos(1.0)*math.cos(math.radians(8)),0,1.0)})
def ball1(W,s,o): section(1,W,s,o)
def ball2(W,s,o): section(2,W,s,o)
if __name__=="__main__":
    globals()[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
