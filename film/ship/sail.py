"""sea.py: the view along the side of an old sailing ship at night, the storm flashing on the horizon ahead (Blender, Cycles). The storm is ship/thunder.py's; its light falls on the sea, the planks and the ropes.
    python sea.py FROM TO STEP SAMPLES SCALE% OUTDIR     metres; +y is forward; the ship's side is at x = 0, the open sea to the left"""
import bpy, math, sys, os
import numpy as np
from mathutils import Matrix, Vector
a0, a1, st, spp, pct, out = *map(int, sys.argv[1:6]), sys.argv[6]; HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "../data/ship"); bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; FPS = 30; g = np.random.default_rng(4); link = lambda o: (S.collection.objects.link(o), o)[1]
def material(name, col=(.1, .1, .1), rough=.5, metal=0., emit=None, spec=.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal; b.inputs["Specular IOR Level"].default_value = spec
    if emit: b.inputs["Emission Color"].default_value = (*emit[:3], 1); b.inputs["Emission Strength"].default_value = emit[3]
    return m
SHIP = link(bpy.data.objects.new("ship", None))
def add(o, m): o.data.materials.append(m); o.parent = SHIP; return o
def mesh(name, v, f, m, smooth=False): d = bpy.data.meshes.new(name); d.from_pydata([tuple(map(float, p)) for p in v], [], f); d.validate(); smooth and [setattr(p, "use_smooth", True) for p in d.polygons]; return add(link(bpy.data.objects.new(name, d)), m)
# the ship: 'Ship Pinnace' from Poly Haven (CC0), a 17th century Dutch pinnace, 40 m long, with its own photographed-looking wood, rope and canvas (fetch_ship.py)
bpy.ops.import_scene.gltf(filepath=os.path.join(D, "pinnace/ship.gltf")); OB = [o for o in S.objects if o.type == "MESH"]; bpy.context.view_layer.update()
BB = np.array([o.matrix_world @ Vector(c) for o in OB for c in o.bound_box]); print("ship box", BB.min(0).round(1), BB.max(0).round(1), [(o.name[:26], len(o.data.polygons)) for o in OB][:20])
TURN = float(os.environ.get("TURN", 180)); DRAUGHT = float(os.environ.get("DRAUGHT", 2.6)); HOLD = link(bpy.data.objects.new("hold", None)); HOLD.parent = SHIP; HOLD.rotation_euler = (0, 0, math.radians(TURN)); HOLD.location = (0, 0, -BB[:, 2].min() - DRAUGHT)
for o in [o for o in S.objects if o.parent is None and o not in (SHIP, HOLD)]: o.parent = HOLD
LP = np.array(eval(os.environ.get("LAMP", "(0, -17.8, 9.5)")))
L = bpy.data.lights.new("lamp", "POINT"); L.energy = 60; L.color = (1., .52, .19); L.shadow_soft_size = .06; lo = link(bpy.data.objects.new("lamp", L)); lo.location = LP + (-.11, -.06, 0); lo.parent = SHIP
# the storm: a picture 80 km off, brought in to 4 km, one sheet for each light so each can flash by itself
z = np.load(os.path.join(D, "cloud.npz")); al = z["al"]; hh, ww = al.shape; DIST = 9990.; WIDE = DIST * 2 * math.tan(math.radians(float(os.environ.get("HALF", 17)))); HGT = WIDE * hh / ww; CX = float(os.environ.get("CX", 150))
def picture(name, rgb, a): im = bpy.data.images.new(name, ww, hh, alpha=True, float_buffer=True); im.colorspace_settings.name = "Non-Color"; q = np.ones((hh, ww, 4), np.float32); q[..., :3] = rgb; q[..., 3] = a; im.pixels.foreach_set(q[::-1].ravel()); im.update(); return im
def sheet(name, im, y, holds):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); i = t.nodes.new("ShaderNodeTexImage"); i.image = im; i.extension = "CLIP"; e = t.nodes.new("ShaderNodeEmission"); r = t.nodes.new("ShaderNodeBsdfTransparent"); o = t.nodes.new("ShaderNodeOutputMaterial"); t.links.new(i.outputs[0], e.inputs[0])
    if holds: x = t.nodes.new("ShaderNodeMixShader"); t.links.new(i.outputs[1], x.inputs[0]); t.links.new(r.outputs[0], x.inputs[1]); t.links.new(e.outputs[0], x.inputs[2])
    else: x = t.nodes.new("ShaderNodeAddShader"); t.links.new(r.outputs[0], x.inputs[0]); t.links.new(e.outputs[0], x.inputs[1])
    t.links.new(x.outputs[0], o.inputs[0]); d = bpy.data.meshes.new(name); low = -HGT * .055; d.from_pydata([(CX - WIDE / 2, y, low), (CX + WIDE / 2, y, low), (CX + WIDE / 2, y, low + HGT), (CX - WIDE / 2, y, low + HGT)], [], [(0, 1, 2, 3)]); u = d.uv_layers.new(); [setattr(u.data[k], "uv", v) for k, v in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))]; d.materials.append(m); link(bpy.data.objects.new(name, d)); return e.inputs[1]
yy = np.linspace(1, 0, hh)[:, None, None]; haze = 1 - np.clip((yy - .05) / .28, 0, 1); haze = haze * haze * .86                 # sea air, thick near the horizon
C = np.array((.30, .43, .62)); AIR = np.array((.0095, .0165, .0270)); p = z["moon"][..., None] * C * .034; edge_ = np.clip(np.minimum(np.arange(ww), np.arange(ww)[::-1]) / 40, 0, 1)[None]; sheet("storm", picture("storm", (p + .004) * (1 - haze) + AIR * haze, al * edge_), DIST, True).default_value = 1.
def white(m): x = np.clip(m, 0, None)[..., None]; return (x * np.array((.50, .68, 1.)) + x * x * np.array((.42, .36, .20))) * (1 - haze * np.array((.75, .85, .95)))
LAMP = [sheet(f"flash{i}", picture(f"flash{i}", white(m * .80), 1), DIST - 5 * (i + 1), False) for i, m in enumerate(z["L"])]
# when each flash comes: (second, which, how strong), each with its quick strokes
FLASH = [(.10, 0, 1.0), (.95, 3, .8), (1.75, 2, .9), (2.5, 1, 1.0), (3.05, 6, .7), (3.75, 4, 1.05), (4.55, 0, 1.15), (4.72, 5, .8), (5.65, 7, .8), (6.3, 1, 1.0), (6.95, 2, .8), (7.45, 0, 1.0), (7.6, 3, .8)]
def glow(i, t):
    o = 0
    for n, (a, k, w) in enumerate(FLASH):
        if k != i: continue
        r = np.random.default_rng(n + 5); b = a
        for j in range(int(r.integers(2, 5))): d = t - b; o += 0 if d < 0 else w * (1 if j == 0 else r.uniform(.35, .85)) * min(d / .02 + .4, 1) * math.exp(-d / (.075 if j < 2 else .16)); b += r.uniform(.07, .16)
    return min(o, 1.4)
FL = bpy.data.lights.new("flash", "SUN"); FL.color = (.62, .78, 1.); FL.angle = .35; fo = link(bpy.data.objects.new("flash", FL)); fo.rotation_euler = (math.radians(80), 0, math.radians(184.7)); fo.visible_glossy = False
# the sky: deep blue, lighter at the horizon, stars
def sky():
    w, h = 8192, 4096; e = (np.arange(h) + .5) / h * math.pi - math.pi / 2; u = np.clip(np.sin(e), 0, 1)[:, None, None]; im = np.ones((h, w, 4), np.float32); im[..., :3] = np.array((.0011, .0028, .0072)) + np.array((.0052, .0100, .0170)) * np.exp(-u / .16) + np.array((.006, .009, .012)) * np.exp(-u / .04); r = np.random.default_rng(8); n = 16000; s = np.arcsin(r.uniform(.02, 1, n)); y = ((s + math.pi / 2) / math.pi * h).astype(int); x = r.integers(0, w, n); b = np.minimum(r.pareto(1.7, n) * .022 + .006, .8); tint = np.stack([r.uniform(.8, 1.1, n), np.full(n, .95), r.uniform(.9, 1.25, n)], 1); np.add.at(im, (y.clip(0, h - 1), x, slice(0, 3)), (b * np.clip(np.sin(s) / .30, 0, 1))[:, None] * tint); i = bpy.data.images.new("sky", w, h, float_buffer=True); i.colorspace_settings.name = "Non-Color"; i.pixels.foreach_set(im.ravel()); i.update(); return i
W = bpy.data.worlds.new("w"); S.world = W; W.use_nodes = True; n = W.node_tree; i = n.nodes.new("ShaderNodeTexEnvironment"); i.image = sky(); n.links.new(i.outputs[0], n.nodes["Background"].inputs[0]); lp = n.nodes.new('ShaderNodeLightPath'); mr = n.nodes.new('ShaderNodeMapRange'); mr.inputs[3].default_value = 1.; mr.inputs[4].default_value = 2.6; n.links.new(lp.outputs['Is Glossy Ray'], mr.inputs[0]); n.links.new(mr.outputs[0], n.nodes['Background'].inputs[1])      # the sea catches a little more of the sky than it should, so it can be seen
M = bpy.data.lights.new("moon", "SUN"); M.energy = float(os.environ.get('MOONE', .30)); M.color = (.62, .78, 1.); M.angle = .03; mo = link(bpy.data.objects.new("moon", M)); mo.rotation_euler = (math.radians(58), 0, math.radians(-128)); mo.visible_glossy = False
F2 = bpy.data.lights.new('fill', 'SUN'); F2.energy = float(os.environ.get('FILL', .16)); F2.color = (.60, .76, 1.); F2.angle = .5; f2 = link(bpy.data.objects.new('fill', F2)); f2.rotation_euler = (math.radians(66), 0, math.radians(-38)); f2.visible_glossy = False      # moonlight over our shoulder, so the ship's side can be read
# the sea
def sea(name, size, rep, res, scale, small, chop):
    d = bpy.data.meshes.new(name); o = link(bpy.data.objects.new(name, d)); m = o.modifiers.new("o", "OCEAN"); m.geometry_mode = "GENERATE"; m.resolution = m.viewport_resolution = res; m.spatial_size = size; m.repeat_x, m.repeat_y = rep; m.wave_scale = scale; m.wave_scale_min = small; m.choppiness = chop; m.wind_velocity = 9; m.wave_alignment = .35; m.wave_direction = 1.2; m.random_seed = 3; m.depth = 200; return o, m
SEA, OM = sea("sea", 90, (5, 6), 16, .85, .02, 1.05); SEA.location = (-310, -28, 0)
w = material("water", (.0015, .006, .010), .075, 0, None, .5); w.node_tree.nodes["Principled BSDF"].inputs["IOR"].default_value = 1.333; t = w.node_tree; c = t.nodes.new("ShaderNodeTexCoord"); r1 = t.nodes.new("ShaderNodeTexNoise"); r1.noise_dimensions = "4D"; r1.inputs["Scale"].default_value = 2.6; r1.inputs["Detail"].default_value = 4; t.links.new(c.outputs["Object"], r1.inputs["Vector"]); bp = t.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = .30; bp.inputs["Distance"].default_value = .07; t.links.new(r1.outputs[0], bp.inputs["Height"]); t.links.new(bp.outputs[0], t.nodes["Principled BSDF"].inputs["Normal"]); SEA.data.materials.append(w)
far = bpy.data.meshes.new("far"); far.from_pydata([(-9000, 560, -.25), (9000, 560, -.25), (9000, 9990, -.25), (-9000, 9990, -.25)], [], [(0, 1, 2, 3)]); far.materials.append(w); link(bpy.data.objects.new("far", far))
CAM = eval(os.environ.get('CAM', '((-20, -60, 6.0), (.205, 1, .085))'))
# the camera: leaning out over the rail, looking forward along the side
c = bpy.data.cameras.new("c"); c.sensor_fit = "HORIZONTAL"; c.angle_x = math.radians(41); c.clip_end = 20000; c.dof.use_dof = True; c.dof.focus_distance = 14; c.dof.aperture_fstop = 5.6; K = link(bpy.data.objects.new("c", c)); S.camera = K
def pose(f):
    t = f / FPS; roll = 1.7 * math.sin(2 * math.pi * t / 7.2 + .4) + .4 * math.sin(2 * math.pi * t / 4.1); pitch = .9 * math.sin(2 * math.pi * t / 5.6 + 1.); SHIP.rotation_euler = (math.radians(pitch), math.radians(roll), 0); SHIP.location = (0, 0, .30 * math.sin(2 * math.pi * t / 5.6)); SHIP.location.y = .55 * t; K.location = Vector(CAM[0]) + Vector((.10 * t, .95 * t, .16 * math.sin(2 * math.pi * t / 6.6 + 2))); d = Vector(CAM[1]) + Vector((.0009 * t, 0, .006 * math.sin(2 * math.pi * t / 7.9))); K.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    OM.time = 4 + t * 1.0; SEA.location.y = -28 - 2.2 * t; r1.inputs["W"].default_value = t * .55; s = [glow(i, t) for i in range(8)]
    for q, v in zip(LAMP, s): q.default_value = v
    FL.energy = .32 * sum(s); L.energy = 60 * (1 + .05 * math.sin(t * 9.1) + .04 * math.sin(t * 23.7))
S.render.engine = "CYCLES"; y = S.cycles; y.device = "CPU"; y.samples = spp; y.use_denoising = True; y.denoiser = "OPENIMAGEDENOISE"; y.max_bounces = 6; y.glossy_bounces = 4; y.diffuse_bounces = 2; y.transparent_max_bounces = 24; y.caustics_reflective = y.caustics_refractive = False; y.sample_clamp_indirect = 3; y.use_adaptive_sampling = True; y.adaptive_threshold = .02; S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = 1080, 1920, pct; S.render.use_persistent_data = True; S.view_settings.view_transform = "Raw"; e = S.render.image_settings; e.file_format = "PNG"; e.color_depth = "16"; e.color_mode = "RGB"; S.view_settings.exposure = 0
os.makedirs(out, exist_ok=True)
for f in range(a0, a1, st): pose(f); S.render.filepath = os.path.join(out, f"s_{f:04d}.png"); bpy.ops.render.render(write_still=True); print("frame", f, flush=True)
