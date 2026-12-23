"""Every day since 1940 as a block: a row a year, a block a day, coloured and raised by how warm it was.
Blender (Cycles, CPU). python scene.py --part i n OUT | --stills OUT f f f [--scale 50] [--spp 24]"""
import os, sys, math, subprocess
import numpy as np, bpy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from timing import *; from stories import STORY, kind
W, H = 1080, 1920
G = np.load(HERE + "/days.npy"); NY = G.shape[0]; CW = .16885; PF, P0 = 13.0, 1.798     # row pitch in flight, and as on the print
LIFE, BDAY = 1989 - 1940, 112                                                          # 23 April 1989
srgb = lambda c: np.where(np.asarray(c) <= .04045, np.asarray(c) / 12.92, ((np.asarray(c) + .055) / 1.055) ** 2.4)
hx = lambda s: srgb([int(s[i:i + 2], 16) / 255 for i in (1, 3, 5)])
PAPER, INK, COPPER = hx("#F7F4EE"), hx("#1B2631"), hx("#C8764A")
def sm(f, a, c): x = np.clip((np.asarray(f, float) - a) / np.maximum(c - a, 1e-6), 0, 1); return x * x * x * (x * (x * 6 - 15) + 10)
def keys(f, K):
    """A smooth path through (frame, value) points (monotone cubic, so it never overshoots)."""
    from scipy.interpolate import PchipInterpolator
    x, y = zip(*K); return float(PchipInterpolator(x, y)(np.clip(f, x[0], x[-1])))
yr = lambda y: y - 1940
# ── the camera: a focus on the field (row, x, height), how far off, how steeply it looks down, and where the focus sits in frame
ROW = [(-40, yr(2032)), (0, yr(2026.0)), (b(6.6), yr(2007.4)), (b(12.7), yr(1989.7)), (b(16.4), yr(1979)), (b(20.2), yr(1966.4)), (b(22.7), yr(1961)), (b(25.4), 43), (b(30), 43.5), (b(32.2), yr(1989)), (b(36), yr(1989.6)), (b(42), yr(2007.6)), (b(45), yr(2007.5)), (9999, yr(2007.5))]      # the flight keeps one pace, so every birth year gets the same time on screen
X = [(0, -11), (b(5), -12), (b(10), 4), (b(13), 2), (b(17), 0), (b(20), -16), (b(22.6), -18), (b(25.4), 0), (b(30), 0), (b(32.2), -11.5), (b(36), -11), (b(42), 0), (9999, 0)]
DIST = [(0, 35), (b(3), 40), (b(16), 41), (b(22.6), 41), (b(25.4), 200), (b(30), 184), (b(32.2), 34), (b(36), 31), (b(42), 126), (b(45), 118.8), (9999, 118.8)]
ELEV = [(0, 33), (b(3), 36), (b(11), 37), (b(22.6), 36), (b(25.4), 54), (b(30), 60), (b(32.2), 40), (b(36), 36), (b(42), 74), (b(44.6), 90), (9999, 90)]
SHIFT = [(0, .205), (b(3), .205), (b(22.6), .205), (b(25.4), .155), (b(30), .215), (b(32.2), .06), (b(36), .06), (b(42), .05), (b(44.6), 0), (9999, 0)]
TALL = [(0, 1), (b(22.6), 1), (b(25.4), .8), (b(30), .8), (b(43), .8), (b(44.8), .012), (9999, .012)]
FOV = math.radians(52)
def pitch(f): return PF + (P0 - PF) * float(sm(f, b(22.7), b(25.3)))
def cam(f):
    row, x, d, e, s = (keys(f, K) for K in (ROW, X, [(a, math.log(v)) for a, v in DIST], ELEV, SHIFT)); d = math.exp(d); e = math.radians(e); y = -(row + .5) * pitch(f)
    z = 1.6 * (1 - float(sm(f, b(22.6), b(24)))); return (x, y - d * math.cos(e), z + d * math.sin(e)), e, s, d
def field(f):
    """Each block's x range, y range, height and colour at frame f."""
    p = pitch(f); r = np.repeat(np.arange(NY), 366).reshape(NY, 366); c = np.tile(np.arange(366), (NY, 1)); t = np.nan_to_num(G[..., 3]); ok = np.isfinite(G[..., 3])
    tall = keys(f, TALL); n = np.clip(t, -.35, 1.45); hgt = (1.0 + 4.1 * np.clip(n + .12, 0, 2) ** 1.25)
    col = srgb(np.nan_to_num(G[..., :3])).astype(float); one = (r == LIFE) & (c == BDAY); life = (r > LIFE) | ((r == LIFE) & (c >= BDAY)); keep = np.ones((NY, 366))
    if b(24) < f < b(31):                                            # a slow swell runs back through the years, one every two beats
        w = float(sm(f, b(24.4), b(25.6)) * (1 - sm(f, b(29.6), b(31)))); c0 = NY + 14 - (f - b(24.6)) / (2 * BEAT) * 50; hgt = hgt * (1 + w * .85 * (np.exp(-((r - c0) / 7) ** 2) + np.exp(-((r - c0 - 50) / 7) ** 2) + np.exp(-((r - c0 - 100) / 7) ** 2)))
    if f > b(29.6):                                                  # all but one birthday sinks into the paper, spreading from it
        far = np.hypot((c - BDAY) * CW, (r - LIFE) * P0); t0 = b(30) + far * .55; keep = 1 - sm(f, t0, t0 + 24)
        since = (r - LIFE) * 366 + c - BDAY; T1 = b(36) + np.clip(since, 0, None) / (38 * 366) * (b(42) - b(36) - 16); back = sm(f, T1, T1 + 16) * life
        keep = np.where(one, 1, np.maximum(keep, back)); pop = float(sm(f, b(31), b(32.6)) * (1 - sm(f, b(36.2), b(38)))); hgt = np.where(one, hgt * (1 + 1.5 * pop), hgt)
        edge = np.sin(np.pi * np.clip((f - T1) / 16, 0, 1)) * life * (f > b(36)); hgt = hgt * (1 + .55 * edge)
    hgt = hgt * tall * (.02 + .98 * keep); ghost = PAPER * .93; col = col * keep[..., None] + ghost * (1 - keep[..., None])
    if f > b(42.5): col = np.where((~life)[..., None], ghost + (PAPER - ghost) * float(sm(f, b(42.5), b(44.5))), col); hgt = np.where(life, hgt, hgt * (1 - float(sm(f, b(42.5), b(44.2)))) - .03 * float(sm(f, b(44), b(44.4))))
    gap = .04 * (1 - float(sm(f, b(42), b(44)))); half = .5 * P0 * .82; x0 = (c - 183) * CW + gap * CW / 2; x1 = (c - 182) * CW - gap * CW / 2; yc = -(r + .5) * p
    if f > b(31): w = np.where(one, .22 * pop, 0); x0, x1 = x0 - w, x1 + w
    m = ok.ravel(); return [a.ravel()[m] for a in (x0, x1, yc - half, yc + half, hgt)], col.reshape(-1, 3)[m]
# ── the scene
def mat(name, color=None, rough=.55, attr=False, emit=0.):
    m = bpy.data.materials.new(name); m.use_nodes = True; N, L = m.node_tree.nodes, m.node_tree.links; N.clear(); out = N.new("ShaderNodeOutputMaterial"); P = N.new("ShaderNodeBsdfPrincipled"); P.inputs["Roughness"].default_value = rough
    if attr: A = N.new("ShaderNodeAttribute"); A.attribute_name = "Col"; L.new(A.outputs["Color"], P.inputs["Base Color"]); P.inputs["Coat Weight"].default_value = .06; P.inputs["Coat Roughness"].default_value = .3
    else: P.inputs["Base Color"].default_value = (*color, 1)
    if emit: P.inputs["Emission Color"].default_value = (*color, 1); P.inputs["Emission Strength"].default_value = emit
    E = N.new("ShaderNodeEmission"); E.inputs["Color"].default_value = (*PAPER, 1); E.inputs["Strength"].default_value = 1.; M = N.new("ShaderNodeMixShader"); C = N.new("ShaderNodeCameraData"); R = N.new("ShaderNodeMapRange"); R.interpolation_type = "SMOOTHSTEP"; R.name = "fog"
    L.new(C.outputs["View Distance"], R.inputs["Value"]); L.new(R.outputs["Result"], M.inputs[0]); L.new(P.outputs[0], M.inputs[1]); L.new(E.outputs[0], M.inputs[2]); L.new(M.outputs[0], out.inputs["Surface"]); return m
def build(scale, spp):
    bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; S.render.engine = "CYCLES"; S.cycles.device = "CPU"; S.cycles.samples = spp; S.cycles.use_adaptive_sampling = True; S.cycles.adaptive_threshold = .02; S.cycles.use_denoising = True; S.cycles.denoiser = "OPENIMAGEDENOISE"
    S.cycles.max_bounces = 4; S.cycles.diffuse_bounces = 3; S.cycles.glossy_bounces = 2; S.cycles.caustics_reflective = S.cycles.caustics_refractive = False; S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = W, H, scale; S.view_settings.view_transform = "Standard"; S.render.use_persistent_data = False
    S.render.image_settings.file_format = "JPEG"; S.render.image_settings.quality = 97; S.render.threads_mode = "AUTO"; w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; N, L = w.node_tree.nodes, w.node_tree.links; N.clear(); o = N.new("ShaderNodeOutputWorld"); mx = N.new("ShaderNodeMixShader"); lp = N.new("ShaderNodeLightPath"); a, c = N.new("ShaderNodeBackground"), N.new("ShaderNodeBackground")
    a.inputs[0].default_value = (.80, .88, 1, 1); a.inputs[1].default_value = .50; c.inputs[0].default_value = (*PAPER, 1); L.new(lp.outputs["Is Camera Ray"], mx.inputs[0]); L.new(a.outputs[0], mx.inputs[1]); L.new(c.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], o.inputs[0])
    s = bpy.data.lights.new("sun", "SUN"); s.energy = 2.75; s.angle = math.radians(2.5); s.color = (1, .90, .76); so = bpy.data.objects.new("sun", s); S.collection.objects.link(so)
    me = bpy.data.meshes.new("floor"); me.from_pydata([(-3000, -3000, 0), (3000, -3000, 0), (3000, 3000, 0), (-3000, 3000, 0)], [], [(0, 1, 2, 3)]); fl = bpy.data.objects.new("floor", me); me.materials.append(mat("paper", PAPER * .96, .9)); S.collection.objects.link(fl)
    (x0, *_), _c = field(0); n = len(x0); me = bpy.data.meshes.new("days"); v = np.zeros((n * 8, 3)); q = np.array([(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]); me.from_pydata(v.tolist(), [], (q[None] + np.arange(n)[:, None, None] * 8).reshape(-1, 4).tolist()); me.color_attributes.new("Col", "FLOAT_COLOR", "POINT"); me.materials.append(mat("day", attr=True, rough=.5)); S.collection.objects.link(bpy.data.objects.new("days", me))
    font = bpy.data.fonts.load(HERE + "/fonts/Gloock-Regular.ttf"); ink = mat("ink", INK, .5); says = {n: mat(n, hx(c), .6) for n, c in dict(hot="#B8323A", cold="#3D5A98", wet="#2C7C93", dry="#B5622F").items()}
    for k in range(NY):
        t = bpy.data.curves.new(f"y{k}", "FONT"); t.body = str(1940 + k); t.font = font; t.size = 5.6; t.extrude = .2; t.bevel_depth = .02; t.align_x = "CENTER"; t.materials.append(ink); ob = bpy.data.objects.new(f"y{k}", t); ob.rotation_euler = (math.radians(82), 0, 0); S.collection.objects.link(ob)
        u = bpy.data.curves.new(f"s{k}", "FONT"); u.body = STORY[1940 + k]; u.font = font; u.size = 1.95; u.extrude = .0; u.align_x = "CENTER"; u.materials.append(says[kind(1940 + k)]); ou = bpy.data.objects.new(f"s{k}", u); S.collection.objects.link(ou)
    cd = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cd); S.collection.objects.link(co); S.camera = co; cd.sensor_fit = "VERTICAL"; cd.angle = FOV; cd.clip_end = 5000; cd.clip_start = .1; return S
def label_x(k):
    f = np.interp(-k, [-r for _, r in ROW[:7]], [t for t, _ in ROW[:7]]); return keys(f, X)
def pose(S, f):
    (x0, x1, y0, y1, h), col = field(f); me = bpy.data.objects["days"].data; n = len(x0); v = np.empty((n, 8, 3), np.float32); xs = (x0, x1, x1, x0); ys = (y0, y0, y1, y1)
    for i in range(4): v[:, i] = np.stack([xs[i], ys[i], np.full(n, -.2)], 1); v[:, i + 4] = np.stack([xs[i], ys[i], h], 1)
    me.vertices.foreach_set("co", v.ravel()); c = np.ones((n, 8, 4), np.float32); c[..., :3] = col[:, None]; c[:, :4, :3] *= .82; me.color_attributes["Col"].data.foreach_set("color", c.ravel()); me.update()
    p = pitch(f); grow = 1 - float(sm(f, b(22.7), b(24)))
    for k in range(NY):
        o = bpy.data.objects[f"y{k}"]; o.location = (label_x(k), -(k + .5) * p - 2.1, .02); o.scale = (max(grow, .001),) * 3; o.hide_render = grow < .01; u = bpy.data.objects[f"s{k}"]; u.location = (label_x(k), -(k + .5) * p - 5.3, .03); u.scale = (max(grow, .001), max(grow, .001) * 1.6, 1); u.hide_render = o.hide_render
    co = S.camera; co.location, e, s, d = cam(f); co.rotation_euler = (math.pi / 2 - e, 0, 0); co.data.shift_y = s
    a = float(sm(f, b(22.6), b(25.3))); fog0, fog1 = 44 + a * 4000, 128 + a * 6000
    for m in bpy.data.materials: r = m.node_tree.nodes["fog"]; r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = fog0, fog1
    q = float(sm(f, b(42), b(44.5))); su = bpy.data.objects["sun"]; su.data.energy = 2.75 - .8 * q; dawn = float(sm(f, b(29.8), b(31.4)) * (1 - sm(f, b(31.6), b(36.6)))); su.rotation_euler = (math.radians(50 - 26 * q + 22 * dawn), math.radians(8), math.radians(-52 - 62 * dawn)); su.data.color = (1, .90 - .16 * dawn, .76 - .30 * dawn); S.frame_set(f)
def main():
    a = sys.argv; opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
    if "--stills" in a:
        out = a[a.index("--stills") + 1]; os.makedirs(out, exist_ok=True); S = build(int(opt("--scale", 50)), int(opt("--spp", 24)))
        for f in [int(z) for z in a[a.index("--stills") + 2:(a.index("--scale") if "--scale" in a else None)]]:
            pose(S, f); S.render.filepath = f"{out}/{f:04d}.jpg"; bpy.ops.render.render(write_still=True)
        return
    k = a.index("--part"); i, n, out = int(a[k + 1]), int(a[k + 2]), a[k + 3]; os.makedirs(out, exist_ok=True); fr = list(range(PLATES))[i::n]; S = build(int(opt("--scale", 100)), int(opt("--spp", 24)))
    for f in fr: pose(S, f); S.render.filepath = f"{out}/{f:04d}.jpg"; bpy.ops.render.render(write_still=True)
if __name__ == "__main__": main()
