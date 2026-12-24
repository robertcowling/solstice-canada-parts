"""One life as blocks: a row a year, a block a day, blue for cold and red for warm, under the weather of each moment, on still water; at the end the water turns to the Paper print's own sheet.
Blender (Cycles, CPU). python scene.py --part i n OUT | --stills OUT f f f [--scale 50] [--spp 24] [--times FILE]"""
import os, sys, math
import numpy as np, bpy
from datetime import date as D
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from timing import *
from scipy.interpolate import PchipInterpolator
W, H = 1080, 1920; Y0 = 1989; G = np.load(HERE + "/days.npy")[Y0 - 1940:]; NY = G.shape[0]; CW = .16885; P = 1.798
srgb = lambda c: np.where(np.asarray(c) <= .04045, np.asarray(c) / 12.92, ((np.asarray(c) + .055) / 1.055) ** 2.4)
HX = lambda h: srgb([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
PAPER = HX("f4f1eb")
R, C = np.mgrid[0:NY, 0:366]; OK = np.isfinite(G[..., 3]) & ((R > 0) | (C >= 112)); BORN = D(1989, 4, 23)
AGE = np.array([[(D(Y0 + r, 1, 1) - BORN).days + c for c in range(366)] for r in range(NY)])            # days since birth
def at(y, m, d): x = D(y, m, d); return y - Y0, x.timetuple().tm_yday - 1
def sm(f, a, c): x = np.clip((np.asarray(f, float) - a) / np.maximum(c - a, 1e-6), 0, 1); return x * x * x * (x * (x * 6 - 15) + 10)
def keys(f, K): x, y = zip(*K); return float(PchipInterpolator(x, y)(np.clip(f, x[0], x[-1])))
bump = lambda f, w, i=18, o=24: float(sm(f, w[0], w[0] + i) * (1 - sm(f, w[1] - o, w[1])))
B, SC, CO, HO = at(1989, 4, 23), at(1993, 9, 6), at(2010, 12, 16), at(2026, 6, 25); xc = lambda c: (c - 182.5) * CW
# ── the camera: what it looks at (row, x), how far off, how steeply it looks down, where that sits in the frame
T = lambda *k: [(s(t), v) for t, v in k]
ROW = T((0, 21.), (2.4, 19.5), (5.2, B[0] + .3), (7.3, B[0] + .3), (11.2, .8), (13, SC[0]), (14.7, SC[0] + .2), (17.1, CO[0]), (20.6, CO[0] + .2), (22.9, HO[0]), (25.4, HO[0]), (28.2, 20.), (30.4, 18.5), (32.1, 18.5), (99, 18.5))
X = T((0, 3), (2.4, 1), (5.2, xc(B[1])), (7.4, xc(B[1]) + .3), (11.2, 15), (13, xc(SC[1]) - 1), (14.7, xc(SC[1])), (17.1, xc(CO[1]) - 4), (20.6, xc(CO[1]) - 3.2), (22.9, xc(HO[1])), (25.4, xc(HO[1])), (28.2, 0), (99, 0))
DIST = T((0, 98), (2.4, 84), (4.7, 25), (7.3, 13), (9.2, 25), (11.2, 34), (13, 25), (14.7, 21), (16, 42), (17.1, 35), (20.6, 28), (21.8, 46), (22.9, 28), (25.4, 22), (28.2, 142), (30.4, 127), (32.1, 118.8), (99, 118.8))
ELEV = T((0, 23), (2.4, 21), (5.2, 13), (7.3, 11), (11.2, 24), (13, 21), (14.7, 19), (17.1, 25), (20.6, 23), (22.9, 18), (25.4, 15), (28.2, 48), (30.4, 74), (32.1, 90), (99, 90))
YAW = T((0, 16), (2.4, 8), (5.2, -14), (7.3, 6), (9.4, 10), (11.2, 4), (13, -14), (14.7, -4), (17.1, 20), (20.6, 9), (22.9, -13), (25.4, 5), (28.2, 5), (30.6, 0), (99, 0))      # always turning a little, square to the page by the end
SHIFT = T((0, .20), (5.2, .20), (7.4, .20), (11.2, .20), (25.4, .20), (28.2, .10), (30.4, .05), (32.1, 0), (99, 0))
TALL = T((0, 1.35), (2.4, 1.35), (5.2, 1), (25.6, 1), (28.2, 1.2), (30.4, 1.1), (31.9, .012), (99, .012)); FOV = math.radians(52)
# ── the weather: when, overhead, half way up, at the horizon, cloud, how much cloud, sun colour, its glow, where it is (degrees right, degrees up), its light
SKY = [(0, "182560", "64458f", "ff9a70", "ffb59a", .75, "ffd9a0", 1.0, 12, 5, 2.6), (2.6, "182560", "64458f", "ff9a70", "ffb59a", .75, "ffd9a0", 1.0, 12, 5, 2.6),
       (3.5, "223069", "755fa0", "ffae88", "ffc4b0", .65, "ffe0b8", .06, 0, 3, 2.3), (4.9, "2b3f7d", "8a86bd", "ffc4ab", "ffd6cc", .5, "ffe9cf", .5, 10, 2, 2.2), (7.4, "2b4f96", "7aa0d4", "ffdcc0", "fff0e6", .5, "fff0d8", .5, 6, 4, 2.4),
       (10, "1a56a4", "4a90d2", "c6e2f2", "ffffff", .7, "fff6e2", .05, 4, 5, 2.9), (14.8, "1a56a4", "4a90d2", "c6e2f2", "ffffff", .7, "fff6e2", .05, 4, 5, 2.9),
       (16.8, "4a5f7e", "8197b2", "c9d5e0", "dfe7ee", .85, "eef3f8", .05, 3, 1, 1.7), (20.8, "4a5f7e", "8197b2", "c9d5e0", "dfe7ee", .85, "eef3f8", .05, 3, 1, 1.7),
       (22.9, "6a1a40", "b23a30", "ffb545", "f58a4a", .5, "fff0bc", 1.35, 3, 0.8, 3.0), (25.6, "6a1a40", "b23a30", "ffb545", "f58a4a", .5, "fff0bc", 1.35, 3, 0.8, 3.0),
       (26.7, "3c2352", "8a4152", "f79a62", "ee9468", .55, "ffdca8", .06, 2, 1, 2.7), (28, "232a63", "6d5296", "f79a86", "e8a0a8", .6, "ffd0a8", .8, 0, 5, 2.5), (99, "232a63", "6d5296", "f79a86", "e8a0a8", .6, "ffd0a8", .8, 0, 5, 2.5)]
def sky(f):
    t = f / FPS; i = max(j for j in range(len(SKY) - 1) if SKY[j][0] <= t); a, b = SKY[i], SKY[i + 1]; k = float(sm(t, a[0], b[0])); v = [HX(p) * (1 - k) + HX(q) * k if isinstance(p, str) else p * (1 - k) + q * k for p, q in zip(a[1:], b[1:])]
    return dict(zip("top mid hor cloud amount sun glow az el light".split(), v))
def cam(f):
    row, x, d, e, sh, yaw = (keys(f, K) for K in (ROW, X, [(a, math.log(v)) for a, v in DIST], ELEV, SHIFT, YAW)); yaw = math.radians(yaw)
    if s(5) < f < s(13): k = float(sm(f, s(7.6), s(8.8)) * (1 - sm(f, s(11.2), s(12.9)))); x = x * (1 - k) + k * (xc(min(112 + keys(f - 4, GROW), 365)) - 6.5 * float(sm(f, s(7.6), s(10.9))))      # with the newest day as the first year grows
    d = math.exp(d); e = math.radians(e); y = -(row + .5) * P; z = 1.4 * (1 - float(sm(f, s(25.6), s(28.2))))
    return (x + d * math.cos(e) * math.sin(yaw), y - d * math.cos(e) * math.cos(yaw), z + d * math.sin(e)), e, sh, d, yaw
def MIST(f): w = sky(f); return w['mid'] * .38 + w['top'] * .12
def field(f):
    """Every block's box and colour at frame f."""
    n = np.clip(np.nan_to_num(G[..., 3]), -.3, 1.45); h = 1.0 + 3.6 * np.clip(n + .12, 0, 2) ** 1.2; col = srgb(np.nan_to_num(G[..., :3])).astype(float); one = (R == B[0]) & (C == B[1])
    g = keys(f, GROW); rate = max(keys(f + 1, GROW) - keys(f - 1, GROW), .2) / 2; soft = max(rate * 14, 2.); up = np.clip((g - AGE) / soft + 1, 0, 1) if f < s(26.2) else np.ones(AGE.shape); up = np.where(AGE <= g + .5, up, 0) if f > DIVE[1] else np.zeros(AGE.shape)
    up = up * up * (3 - 2 * up); pop = 1 + .5 * np.sin(np.pi * np.clip(up, 0, 1)) * (f > DIVE[1]) * (f < s(26.2)); start = 1 - sm(f, DIVE[0] + (1 - AGE / 13751) * 30, DIVE[0] + (1 - AGE / 13751) * 30 + 36); keep = np.where(one, 1, np.maximum(up, start if f <= DIVE[1] else 0))
    hero = np.zeros(AGE.shape); hero += one * bump(f, (DIVE[1] - 24, s(9.6)), 30, 40); q = 0.
    for w, m in ((SCHOOL, (R == SC[0]) & (C == SC[1])), (COLD, (R == CO[0]) & (C >= 334)), (HOT, (R == HO[0]) & (C == HO[1]))): a = bump(f, w); hero = np.maximum(hero, m * a); q = max(q, a)
    hot = bump(f, HOT); lone = (hero > 0) & ((R != CO[0]) | (C < 334)); h = h * pop * (1 + hero * np.where(lone, np.where(R == HO[0], .30, .55), 1.3)) * keys(f, TALL) * (.004 + .996 * keep); dim = (1 - (.62 + .16 * hot) * q * (hero <= 0))[..., None]; col = col * dim + (MIST(f) * (1 - hot) + HX('3a1030') * hot) * (1 - dim); col = col * (1 + hot * hero[..., None] * np.array([.5, .35, .25])); glow = hero
    c0 = -8 + (f - s(27.2)) / 75 * 56; h = h * (1 + .9 * np.exp(-((C / 9 - (f + 22) / 2.1) / 3.6) ** 2)) if f < s(3.6) else h      # a swell already crossing on the first frame
    if s(27) < f < FLAT[0] + 10: h = h * (1 + .7 * np.exp(-((R - c0) / 3.5) ** 2) * (1 - float(sm(f, FLAT[0] - 14, FLAT[0] + 8))))      # one swell runs through the whole life
    w = np.where(lone, .16 * hero, 0) if f < s(26.6) else 0; gap = .035 * (1 - float(sm(f, *FLAT))); half = .5 * P * .82; x0 = (C - 183) * CW + gap / 2 - w; x1 = (C - 182) * CW - gap / 2 + w; yc = -(R + .5) * P; m = OK.ravel(); on = np.where(keep > .004, 0., -9.)
    return [a.ravel()[m] for a in (x0, x1, yc - half + on, yc + half + on, np.where(keep > .004, h, -.5))], np.concatenate([col, (.0 + glow)[..., None]], -1).reshape(-1, 4)[m]
def link(L, a, b): L.new(a, b)
def mat(name, days=False):
    m = bpy.data.materials.new(name); m.use_nodes = True; N, L = m.node_tree.nodes, m.node_tree.links; N.clear(); out = N.new("ShaderNodeOutputMaterial"); X_ = N.new("ShaderNodeMixShader"); X_.name = "fog"; X_.inputs[0].default_value = 0
    E = N.new("ShaderNodeEmission"); E.name = "haze"; L.new(E.outputs[0], X_.inputs[2]); L.new(X_.outputs[0], out.inputs["Surface"])
    if days:
        B_ = N.new("ShaderNodeBsdfPrincipled"); B_.inputs["Roughness"].default_value = .34; A = N.new("ShaderNodeAttribute"); A.attribute_name = "Col"; L.new(A.outputs["Color"], B_.inputs["Base Color"]); L.new(A.outputs["Color"], B_.inputs["Emission Color"]); M = N.new("ShaderNodeMath"); M.operation = "MULTIPLY_ADD"; M.name = "lift"; M.inputs[1].default_value = .45; M.inputs[2].default_value = .16; L.new(A.outputs["Alpha"], M.inputs[0]); L.new(M.outputs[0], B_.inputs["Emission Strength"])
        K = N.new("ShaderNodeCameraData"); F = N.new("ShaderNodeMapRange"); F.interpolation_type = "SMOOTHSTEP"; F.name = "range"; L.new(K.outputs["View Distance"], F.inputs["Value"]); L.new(F.outputs["Result"], X_.inputs[0]); L.new(B_.outputs[0], X_.inputs[1])
    else:      # still water with a slow ripple; "fog" turns it to paper
        W_ = N.new("ShaderNodeMixShader"); W_.inputs[0].default_value = .72; d = N.new("ShaderNodeBsdfDiffuse"); d.name = "deep"; g = N.new("ShaderNodeBsdfGlossy"); g.inputs["Roughness"].default_value = .05; g.inputs[0].default_value = (.86, .88, .92, 1); L.new(d.outputs[0], W_.inputs[1]); L.new(g.outputs[0], W_.inputs[2])
        G_ = N.new("ShaderNodeNewGeometry"); V = N.new("ShaderNodeMapping"); V.name = "drift"; V.inputs["Scale"].default_value = (.10, .42, 1); Z = N.new("ShaderNodeTexNoise"); Z.inputs["Scale"].default_value = 1.; Z.inputs["Detail"].default_value = 2.; U = N.new("ShaderNodeBump"); U.name = "ripple"; U.inputs["Strength"].default_value = .10; U.inputs["Distance"].default_value = .5
        L.new(G_.outputs["Position"], V.inputs[0]); L.new(V.outputs[0], Z.inputs["Vector"]); L.new(Z.outputs[0], U.inputs["Height"]); L.new(U.outputs[0], g.inputs["Normal"]); K = N.new("ShaderNodeCameraData"); F = N.new("ShaderNodeMapRange"); F.interpolation_type = "SMOOTHSTEP"; F.name = "far"; T_ = N.new("ShaderNodeBsdfTransparent"); Y = N.new("ShaderNodeMixShader"); L.new(K.outputs["View Distance"], F.inputs["Value"]); L.new(F.outputs[0], Y.inputs[0]); L.new(W_.outputs[0], Y.inputs[1]); L.new(T_.outputs[0], Y.inputs[2]); L.new(Y.outputs[0], X_.inputs[1])      # far water thins away into the mirrored sky: no hard horizon
    return m
def heaven(S):
    """The sky as a world: three colours by height, streaks of cloud, a glow where the sun is. Below the horizon it mirrors, so far water meets it without a line."""
    w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; N, L = w.node_tree.nodes, w.node_tree.links; N.clear(); o = N.new("ShaderNodeOutputWorld"); bg = N.new("ShaderNodeBackground"); L.new(bg.outputs[0], o.inputs[0]); tc = N.new("ShaderNodeTexCoord"); D_ = tc.outputs["Generated"]
    def math_(op, a, b=None, c=None):
        n = N.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: L.new(v, n.inputs[i])
        return n.outputs[0]
    sp = N.new("ShaderNodeSeparateXYZ"); L.new(D_, sp.inputs[0]); z = math_("ABSOLUTE", sp.outputs[2]); R_ = N.new("ShaderNodeValToRGB"); R_.name = "ramp"; e = R_.color_ramp.elements; e[0].position = 0.; e[1].position = .62; e.new(.13); L.new(z, R_.inputs[0])
    q = math_("ADD", z, .10); cx, cy = math_("DIVIDE", sp.outputs[0], q), math_("DIVIDE", sp.outputs[1], q); cb = N.new("ShaderNodeCombineXYZ"); L.new(cx, cb.inputs[0]); L.new(cy, cb.inputs[1]); mp = N.new("ShaderNodeMapping"); mp.name = "wind"; mp.inputs["Scale"].default_value = (.62, 1.05, 1); L.new(cb.outputs[0], mp.inputs[0]); nz = N.new("ShaderNodeTexNoise"); nz.name = "cloud"; nz.noise_dimensions = "4D"; nz.inputs["Scale"].default_value = 1.; nz.inputs["Detail"].default_value = 7.; nz.inputs["Roughness"].default_value = .56; nz.inputs["Distortion"].default_value = .35; L.new(mp.outputs[0], nz.inputs["Vector"])
    mr = N.new("ShaderNodeMapRange"); mr.interpolation_type = "SMOOTHSTEP"; mr.inputs["From Min"].default_value = .47; mr.inputs["From Max"].default_value = .70; L.new(nz.outputs[0], mr.inputs["Value"]); fade = N.new("ShaderNodeMapRange"); fade.inputs["From Min"].default_value = .015; fade.inputs["From Max"].default_value = .11; L.new(z, fade.inputs["Value"])
    k = math_("MULTIPLY", math_("MULTIPLY", mr.outputs[0], fade.outputs[0]), .7); N["Math" if "Math" in N else list(N.keys())[0]]; k.node.name = "amount"; mx = N.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.name = "mix"; L.new(k, mx.inputs[0]); L.new(R_.outputs[0], mx.inputs[6])
    dt = N.new("ShaderNodeVectorMath"); dt.operation = "DOT_PRODUCT"; dt.name = "sundir"; ab = N.new("ShaderNodeCombineXYZ"); L.new(sp.outputs[0], ab.inputs[0]); L.new(sp.outputs[1], ab.inputs[1]); L.new(z, ab.inputs[2]); L.new(ab.outputs[0], dt.inputs[0]); c = math_("MAXIMUM", dt.outputs["Value"], 0.); wide = math_("MULTIPLY", math_("POWER", c, 26.), .42); ds = N.new("ShaderNodeVectorMath"); ds.operation = "DOT_PRODUCT"; ds.name = "sundisc"; L.new(D_, ds.inputs[0]); core = math_("MULTIPLY", math_("POWER", math_("MAXIMUM", ds.outputs["Value"], 0.), 1500.), 1.6); g = math_("MULTIPLY", math_("ADD", wide, core), 1.); g.node.name = "glow"
    ad = N.new("ShaderNodeMix"); ad.data_type = "RGBA"; ad.blend_type = "ADD"; ad.name = "add"; ad.clamp_factor = False; L.new(g, ad.inputs[0]); L.new(mx.outputs[2], ad.inputs[6]); L.new(ad.outputs[2], bg.inputs[0])
def weather(S, f):
    k = sky(f); N = S.world.node_tree.nodes; c4 = lambda c: (*[float(v) for v in c], 1); e = N["ramp"].color_ramp.elements; e[0].color, e[1].color, e[2].color = c4(k["hor"]), c4(k["mid"]), c4(k["top"]); N["mix"].inputs[7].default_value = c4(k["cloud"]); N["amount"].inputs[1].default_value = float(k["amount"]); N["glow"].inputs[1].default_value = float(k["glow"]); N["add"].inputs[7].default_value = c4(k["sun"])
    a, el = math.radians(k["az"]), math.radians(k["el"]); N["sundir"].inputs[1].default_value = N["sundisc"].inputs[1].default_value = (math.sin(a) * math.cos(el), math.cos(a) * math.cos(el), math.sin(el)); N["wind"].inputs["Location"].default_value = (f * .0032, -f * .0016, 0); N["cloud"].inputs["W"].default_value = f * .0016
    p = float(sm(f, FLAT[0] - 6, FLAT[1] - 4)); q = 1 - .0 * p; S.world.node_tree.nodes["Background"].inputs[1].default_value = q; l = bpy.data.lights["sun"]; l.energy = float(k["light"]); l.color = tuple(float(v) for v in k["sun"] * .55 + .45)
    wm, dm = bpy.data.materials["water"].node_tree.nodes, bpy.data.materials["day"].node_tree.nodes; wm["fog"].inputs[0].default_value = p; wm["haze"].inputs[0].default_value = c4(PAPER); wm["deep"].inputs[0].default_value = c4(k["top"] * .35 + k["mid"] * .15); cd = keys(f, DIST); wm["far"].inputs["From Min"].default_value = cd * 1.6 + 15; wm["far"].inputs["From Max"].default_value = cd * 5 + 260; wm["drift"].inputs["Location"].default_value = (f * .004, f * .012, f * .012); dm["haze"].inputs[0].default_value = c4(k["hor"] * .7 + k["mid"] * .3); dm["lift"].inputs[2].default_value = .16 + .3 * p
def build(scale, spp):
    bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; S.render.engine = "CYCLES"; c = S.cycles; c.device = "CPU"; c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .02; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.max_bounces = 4; c.diffuse_bounces = 3; c.glossy_bounces = 3; c.caustics_reflective = c.caustics_refractive = False
    r = S.render; r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, scale; S.view_settings.view_transform = "Standard"; r.image_settings.file_format = "JPEG"; r.image_settings.quality = 97; r.threads_mode = "AUTO"
    heaven(S)
    l = bpy.data.lights.new("sun", "SUN"); l.energy = 2.3; l.angle = math.radians(4); l.color = (1, .88, .74); so = bpy.data.objects.new("sun", l); so.rotation_euler = (math.radians(46), math.radians(8), math.radians(-48)); S.collection.objects.link(so)
    me = bpy.data.meshes.new("floor"); me.from_pydata([(-3000, -3000, 0), (3000, -3000, 0), (3000, 3000, 0), (-3000, 3000, 0)], [], [(0, 1, 2, 3)]); me.materials.append(mat("water")); S.collection.objects.link(bpy.data.objects.new("floor", me))
    n = int(OK.sum()); me = bpy.data.meshes.new("days"); q = np.array([(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]); me.from_pydata(np.zeros((n * 8, 3)).tolist(), [], (q[None] + np.arange(n)[:, None, None] * 8).reshape(-1, 4).tolist()); me.color_attributes.new("Col", "FLOAT_COLOR", "POINT"); me.materials.append(mat("day", True)); S.collection.objects.link(bpy.data.objects.new("days", me))
    cd = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cd); S.collection.objects.link(co); S.camera = co; cd.sensor_fit = "VERTICAL"; cd.angle = FOV; cd.clip_end = 5000; cd.clip_start = .1; return S
def pose(S, f):
    (x0, x1, y0, y1, h), col = field(f); me = bpy.data.objects["days"].data; n = len(x0); v = np.empty((n, 8, 3), np.float32); xs, ys = (x0, x1, x1, x0), (y0, y0, y1, y1); lowz = np.minimum(h, 0) - .2
    for i in range(4): v[:, i] = np.stack([xs[i], ys[i], lowz], 1); v[:, i + 4] = np.stack([xs[i], ys[i], h], 1)
    me.vertices.foreach_set("co", v.ravel()); c = np.repeat(col[:, None].astype(np.float32), 8, 1); c[:, :4, :3] *= .55; me.color_attributes["Col"].data.foreach_set("color", c.ravel()); me.update()
    co = S.camera; co.location, e, sh, d, yaw = cam(f); co.rotation_euler = (math.pi / 2 - e, 0, yaw); co.data.shift_y = sh; a = float(sm(f, s(25.6), s(28.2))); r = bpy.data.materials["day"].node_tree.nodes["range"]; r.inputs["From Min"].default_value = d * 1.15 + a * 4000; r.inputs["From Max"].default_value = d * 1.15 + 150 + a * 6000; r.inputs["To Max"].default_value = .55
    weather(S, f)
    S.frame_set(int(round(f)))
def main():
    a = sys.argv; opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
    if "--stills" in a: k = a.index("--stills"); out = a[k + 1]; fr = [int(z) for z in a[k + 2:(a.index("--scale") if "--scale" in a else None)]]; sc = 50
    else: k = a.index("--part"); i, n, out = int(a[k + 1]), int(a[k + 2]), a[k + 3]; fr = list(range(PLATES))[i::n]; sc = 100
    jobs = [(z, z) for z in fr]
    if "--times" in a: jobs = [(int(x), float(y)) for x, y in (l.split() for l in open(a[a.index("--times") + 1]))]; jobs = jobs[i::n] if "--part" in a else [j for j in jobs if j[0] in fr]      # film frame, and the exact moment of this clock it shows
    os.makedirs(out, exist_ok=True); S = build(int(opt("--scale", sc)), int(opt("--spp", 24)))
    for name, f in jobs: pose(S, f); S.render.filepath = f"{out}/{name:04d}.jpg"; bpy.ops.render.render(write_still=True)
if __name__ == "__main__": main()
