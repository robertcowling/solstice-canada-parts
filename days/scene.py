"""One life as blocks: a row a year, a block a day, blue for cold and red for warm, on the print's own Claret paper.
Blender (Cycles, CPU). python scene.py --part i n OUT | --stills OUT f f f [--scale 50] [--spp 24]"""
import os, sys, math
import numpy as np, bpy
from datetime import date as D
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from timing import *
from scipy.interpolate import PchipInterpolator
W, H = 1080, 1920; Y0 = 1989; G = np.load(HERE + "/days.npy")[Y0 - 1940:]; NY = G.shape[0]; CW = .16885; P = 1.798
srgb = lambda c: np.where(np.asarray(c) <= .04045, np.asarray(c) / 12.92, ((np.asarray(c) + .055) / 1.055) ** 2.4)
WINE = srgb([int("3a1219"[i:i + 2], 16) / 255 for i in (0, 2, 4)])
R, C = np.mgrid[0:NY, 0:366]; OK = np.isfinite(G[..., 3]) & ((R > 0) | (C >= 112)); BORN = D(1989, 4, 23)
AGE = np.array([[(D(Y0 + r, 1, 1) - BORN).days + c for c in range(366)] for r in range(NY)])            # days since birth
def at(y, m, d): x = D(y, m, d); return y - Y0, x.timetuple().tm_yday - 1
def sm(f, a, c): x = np.clip((np.asarray(f, float) - a) / np.maximum(c - a, 1e-6), 0, 1); return x * x * x * (x * (x * 6 - 15) + 10)
def keys(f, K): x, y = zip(*K); return float(PchipInterpolator(x, y)(np.clip(f, x[0], x[-1])))
bump = lambda f, w, i=18, o=24: float(sm(f, w[0], w[0] + i) * (1 - sm(f, w[1] - o, w[1])))
B, SC, CO, HO = at(1989, 4, 23), at(1993, 9, 6), at(2010, 12, 16), at(2026, 6, 25); xc = lambda c: (c - 182.5) * CW
# ── the camera: what it looks at (row, x), how far off, how steeply it looks down, where that sits in the frame
T = lambda *k: [(s(t), v) for t, v in k]
ROW = T((0, 25.), (2.8, 23.8), (6.6, B[0] + .3), (8.6, B[0] + .3), (13.6, .8), (17, SC[0]), (19.4, SC[0] + .2), (24.1, CO[0]), (28.2, CO[0] + .2), (32.3, HO[0]), (36.2, HO[0]), (39.8, 20.), (42.4, 18.5), (44.5, 18.5), (99, 18.5))
X = T((0, 3), (2.8, 2.4), (6.6, xc(B[1])), (8.8, xc(B[1]) + .3), (13.6, 15), (17, xc(SC[1]) - 1), (19.4, xc(SC[1])), (24.1, xc(CO[1]) - 4), (28.2, xc(CO[1]) - 3.2), (32.3, xc(HO[1])), (36.2, xc(HO[1])), (39.8, 0), (99, 0))
DIST = T((0, 92), (2.8, 87), (6.6, 18), (8.6, 15), (11.2, 36), (13.4, 41), (17, 24), (19.4, 22), (21.8, 44), (24.1, 34), (28.2, 31), (30.3, 48), (32.3, 27), (36.2, 24), (39.8, 150), (42.4, 128), (44.5, 118.8), (99, 118.8))
ELEV = T((0, 33), (2.8, 34), (6.6, 25), (8.6, 22), (13.4, 36), (17, 31), (19.4, 30), (24.1, 34), (28.2, 33), (32.3, 27), (36.2, 25), (39.8, 58), (42.4, 74), (44.5, 90), (99, 90))
SHIFT = T((0, .10), (6.6, .15), (8.8, .15), (13.4, .17), (19.4, .16), (24.1, .20), (28.2, .20), (32.3, .19), (36.2, .19), (39.8, .10), (42.4, .05), (44.5, 0), (99, 0))
TALL = T((0, 1.35), (2.8, 1.35), (6.6, 1), (36.5, 1), (39.8, 1.2), (42.2, 1.1), (44.3, .012), (99, .012)); FOV = math.radians(52)
def cam(f):
    row, x, d, e, sh = (keys(f, K) for K in (ROW, X, [(a, math.log(v)) for a, v in DIST], ELEV, SHIFT))
    if s(5.7) < f < s(17): k = float(sm(f, s(9), s(10.4)) * (1 - sm(f, s(13.6), s(16.6)))); x = x * (1 - k) + k * (xc(min(112 + keys(f - 4, GROW), 365)) - 6.5 * float(sm(f, s(9), s(13))))      # with the newest day as the first year grows
    d = math.exp(d); e = math.radians(e); y = -(row + .5) * P; z = 1.4 * (1 - float(sm(f, s(36.5), s(39.5))))
    return (x, y - d * math.cos(e), z + d * math.sin(e)), e, sh, d
def field(f):
    """Every block's box and colour at frame f."""
    n = np.clip(np.nan_to_num(G[..., 3]), -.3, 1.45); h = 1.0 + 3.6 * np.clip(n + .12, 0, 2) ** 1.2; col = srgb(np.nan_to_num(G[..., :3])).astype(float); one = (R == B[0]) & (C == B[1])
    g = keys(f, GROW); rate = max(keys(f + 1, GROW) - keys(f - 1, GROW), .2) / 2; soft = max(rate * 14, 2.); up = np.clip((g - AGE) / soft + 1, 0, 1) if f < s(37.6) else np.ones(AGE.shape); up = np.where(AGE <= g + .5, up, 0) if f > DIVE[1] else np.zeros(AGE.shape)
    up = up * up * (3 - 2 * up); pop = 1 + .5 * np.sin(np.pi * np.clip(up, 0, 1)) * (f > DIVE[1]) * (f < s(37.6)); start = 1 - sm(f, DIVE[0] + (1 - AGE / 13751) * 34, DIVE[0] + (1 - AGE / 13751) * 34 + 34); keep = np.where(one, 1, np.maximum(up, start if f <= DIVE[1] else 0))
    hero = np.zeros(AGE.shape); hero += one * bump(f, (DIVE[1] - 24, s(12)), 30, 40); q = 0.
    for w, m in ((SCHOOL, (R == SC[0]) & (C == SC[1])), (COLD, (R == CO[0]) & (C >= 334)), (HOT, (R == HO[0]) & (C == HO[1]))): a = bump(f, w); hero = np.maximum(hero, m * a); q = max(q, a)
    lone = (hero > 0) & ((R != CO[0]) | (C < 334)); h = h * pop * (1 + hero * np.where(lone, np.where(R == HO[0], .12, .55), 1.3)) * keys(f, TALL) * (.004 + .996 * keep); dim = (1 - .80 * q * (hero <= 0))[..., None]; col = col * dim + WINE * (1 - dim) * .8; glow = hero
    if s(38.6) < f < FLAT[0] + 10: c0 = -8 + (f - s(38.8)) / 100 * 56; h = h * (1 + .7 * np.exp(-((R - c0) / 3.5) ** 2) * (1 - float(sm(f, FLAT[0] - 14, FLAT[0] + 8))))      # one swell runs through the whole life
    w = np.where(lone, .16 * hero, 0) if f < s(38) else 0; gap = .035 * (1 - float(sm(f, *FLAT))); half = .5 * P * .82; x0 = (C - 183) * CW + gap / 2 - w; x1 = (C - 182) * CW - gap / 2 + w; yc = -(R + .5) * P; m = OK.ravel(); on = np.where(keep > .004, 0., -9.)
    return [a.ravel()[m] for a in (x0, x1, yc - half + on, yc + half + on, np.where(keep > .004, h, -.5))], np.concatenate([col, (.0 + glow)[..., None]], -1).reshape(-1, 4)[m]
def mat(name, days=False):
    m = bpy.data.materials.new(name); m.use_nodes = True; N, L = m.node_tree.nodes, m.node_tree.links; N.clear(); out = N.new("ShaderNodeOutputMaterial"); B_ = N.new("ShaderNodeBsdfPrincipled"); B_.inputs["Roughness"].default_value = .42 if days else .55
    if days:
        A = N.new("ShaderNodeAttribute"); A.attribute_name = "Col"; L.new(A.outputs["Color"], B_.inputs["Base Color"]); L.new(A.outputs["Color"], B_.inputs["Emission Color"]); M = N.new("ShaderNodeMath"); M.operation = "MULTIPLY_ADD"; M.inputs[1].default_value = .30; M.inputs[2].default_value = .22; L.new(A.outputs["Alpha"], M.inputs[0]); L.new(M.outputs[0], B_.inputs["Emission Strength"])
    else: B_.inputs["Base Color"].default_value = (*(WINE * .42), 1); B_.inputs["Emission Color"].default_value = (*WINE, 1); B_.inputs["Emission Strength"].default_value = .66; B_.inputs["Specular IOR Level"].default_value = .06
    E = N.new("ShaderNodeEmission"); E.inputs[0].default_value = (*WINE, 1); X_ = N.new("ShaderNodeMixShader"); K = N.new("ShaderNodeCameraData"); F = N.new("ShaderNodeMapRange"); F.interpolation_type = "SMOOTHSTEP"; F.name = "fog"; L.new(K.outputs["View Distance"], F.inputs["Value"]); L.new(F.outputs["Result"], X_.inputs[0]); L.new(B_.outputs[0], X_.inputs[1]); L.new(E.outputs[0], X_.inputs[2]); L.new(X_.outputs[0], out.inputs["Surface"]); return m
def build(scale, spp):
    bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; S.render.engine = "CYCLES"; c = S.cycles; c.device = "CPU"; c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .02; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.max_bounces = 4; c.diffuse_bounces = 3; c.glossy_bounces = 2; c.caustics_reflective = c.caustics_refractive = False
    r = S.render; r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, scale; S.view_settings.view_transform = "Standard"; r.image_settings.file_format = "JPEG"; r.image_settings.quality = 97; r.threads_mode = "AUTO"
    w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; N, L = w.node_tree.nodes, w.node_tree.links; N.clear(); o = N.new("ShaderNodeOutputWorld"); mx = N.new("ShaderNodeMixShader"); lp = N.new("ShaderNodeLightPath"); a, c = N.new("ShaderNodeBackground"), N.new("ShaderNodeBackground"); a.inputs[0].default_value = (1, .80, .72, 1); a.inputs[1].default_value = .42; c.inputs[0].default_value = (*WINE, 1); L.new(lp.outputs["Is Camera Ray"], mx.inputs[0]); L.new(a.outputs[0], mx.inputs[1]); L.new(c.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], o.inputs[0])
    l = bpy.data.lights.new("sun", "SUN"); l.energy = 2.3; l.angle = math.radians(4); l.color = (1, .88, .74); so = bpy.data.objects.new("sun", l); so.rotation_euler = (math.radians(46), math.radians(8), math.radians(-48)); S.collection.objects.link(so)
    me = bpy.data.meshes.new("floor"); me.from_pydata([(-3000, -3000, 0), (3000, -3000, 0), (3000, 3000, 0), (-3000, 3000, 0)], [], [(0, 1, 2, 3)]); me.materials.append(mat("wine")); S.collection.objects.link(bpy.data.objects.new("floor", me))
    n = int(OK.sum()); me = bpy.data.meshes.new("days"); q = np.array([(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]); me.from_pydata(np.zeros((n * 8, 3)).tolist(), [], (q[None] + np.arange(n)[:, None, None] * 8).reshape(-1, 4).tolist()); me.color_attributes.new("Col", "FLOAT_COLOR", "POINT"); me.materials.append(mat("day", True)); S.collection.objects.link(bpy.data.objects.new("days", me))
    cd = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cd); S.collection.objects.link(co); S.camera = co; cd.sensor_fit = "VERTICAL"; cd.angle = FOV; cd.clip_end = 5000; cd.clip_start = .1; return S
def pose(S, f):
    (x0, x1, y0, y1, h), col = field(f); me = bpy.data.objects["days"].data; n = len(x0); v = np.empty((n, 8, 3), np.float32); xs, ys = (x0, x1, x1, x0), (y0, y0, y1, y1); lowz = np.minimum(h, 0) - .2
    for i in range(4): v[:, i] = np.stack([xs[i], ys[i], lowz], 1); v[:, i + 4] = np.stack([xs[i], ys[i], h], 1)
    me.vertices.foreach_set("co", v.ravel()); c = np.repeat(col[:, None].astype(np.float32), 8, 1); c[:, :4, :3] *= .55; me.color_attributes["Col"].data.foreach_set("color", c.ravel()); me.update()
    co = S.camera; co.location, e, sh, d = cam(f); co.rotation_euler = (math.pi / 2 - e, 0, 0); co.data.shift_y = sh; a = float(sm(f, s(36.6), s(39.6))); near = float(1 - sm(f, s(3.2), s(6.2)))
    for m in bpy.data.materials: r = m.node_tree.nodes["fog"]; r.inputs["From Min"].default_value = d * 1.12 + a * 4000 + near * 8; r.inputs["From Max"].default_value = d * 1.12 + 38 + a * 6000 + near * 34
    S.frame_set(f)
def main():
    a = sys.argv; opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
    if "--stills" in a: k = a.index("--stills"); out = a[k + 1]; fr = [int(z) for z in a[k + 2:(a.index("--scale") if "--scale" in a else None)]]; sc = 50
    else: k = a.index("--part"); i, n, out = int(a[k + 1]), int(a[k + 2]), a[k + 3]; fr = list(range(PLATES))[i::n]; sc = 100
    os.makedirs(out, exist_ok=True); S = build(int(opt("--scale", sc)), int(opt("--spp", 24)))
    for f in fr: pose(S, f); S.render.filepath = f"{out}/{f:04d}.jpg"; bpy.ops.render.render(write_still=True)
if __name__ == "__main__": main()
