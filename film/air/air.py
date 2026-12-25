"""air.py OUT SCALE SAMPLES t [t ...]: the flying shots (Blender, Cycles). For each frame t (film seconds) writes OUT/<frame>.npz: ground light, ground depth, jet light with cover. air/post.py adds air, sky and grade."""
import bpy, json, math, os, sys, time, numpy as np
from mathutils import Vector as Ve, Matrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import cv2, ground as GR, jet as JT
import shots as Q
out, scale, spp, ts = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), [float(x) for x in sys.argv[4:]]; os.makedirs(out, exist_ok=True); W, H = round(1080 * scale), round(1920 * scale)
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene
def mesh(n, v, q, uv, mat, smooth=True):
    m = bpy.data.meshes.new(n); m.vertices.add(len(v)); m.vertices.foreach_set("co", np.asarray(v, np.float32).ravel()); m.loops.add(q.size); m.loops.foreach_set("vertex_index", q.ravel().astype(np.int32)); m.polygons.add(len(q)); m.polygons.foreach_set("loop_start", np.arange(0, q.size, 4, dtype=np.int32)); l = m.uv_layers.new(name="u"); l.data.foreach_set("uv", np.asarray(uv, np.float32)[q.ravel()].ravel()); m.update(calc_edges=True); m.validate(); m.shade_smooth() if smooth else None; o = bpy.data.objects.new(n, m); m.materials.append(mat); S.collection.objects.link(o); return o
def image(n, bgr):
    h, w = bgr.shape[:2]; i = bpy.data.images.new(n, w, h, alpha=False); a = np.ones((h, w, 4), np.float32); a[..., :3] = bgr[::-1, :, ::-1] / 255.; i.pixels.foreach_set(a.ravel()); i.update(); i.pack(); return i
def mat(n, img=None, col=(1, 1, 1), rough=.5, metal=0., coat=0., gain=1., sat=1., ext="EXTEND", grit=False):
    m = bpy.data.materials.new(n); m.use_nodes = True; T = m.node_tree; p = next(x for x in T.nodes if x.type == "BSDF_PRINCIPLED"); p.inputs["Roughness"].default_value = rough; p.inputs["Metallic"].default_value = metal; p.inputs["Coat Weight"].default_value = coat; p.inputs["Coat Roughness"].default_value = .06; p.inputs["Base Color"].default_value = (*col, 1)
    if img is not None:
        t = T.nodes.new("ShaderNodeTexImage"); t.image = img; t.extension = ext; t.interpolation = "Cubic"; h = T.nodes.new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = sat; h.inputs["Value"].default_value = gain; T.links.new(t.outputs[0], h.inputs["Color"]); T.links.new(h.outputs[0], p.inputs["Base Color"])
        if grit:                                       # stones and scree finer than the satellite sees: a little light and dark, a little roughness
            g = T.nodes.new("ShaderNodeNewGeometry"); n = T.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 1 / 26; n.inputs["Detail"].default_value = 5; n.inputs["Roughness"].default_value = .62; T.links.new(g.outputs["Position"], n.inputs["Vector"]); c = T.nodes.new("ShaderNodeMapRange"); c.inputs[1].default_value = .3; c.inputs[2].default_value = .7; c.inputs[3].default_value = .87; c.inputs[4].default_value = 1.13; T.links.new(n.outputs[0], c.inputs[0]); T.links.new(c.outputs[0], h.inputs["Value"]); b = T.nodes.new("ShaderNodeMath"); b.operation = "MULTIPLY"; b.inputs[1].default_value = gain; T.links.new(c.outputs[0], b.inputs[0]); T.links.new(b.outputs[0], h.inputs["Value"]); u = T.nodes.new("ShaderNodeBump"); u.inputs["Strength"].default_value = .22; u.inputs["Distance"].default_value = 9.; T.links.new(n.outputs[0], u.inputs["Height"]); T.links.new(u.outputs[0], p.inputs["Normal"])
    return m
# ---- the jet
sk = image("skin", JT.skin()); M = dict(skin=mat("skin", sk, rough=.28, coat=.7), skin2=mat("skin2", col=(.55, .57, .60), rough=.35, coat=.5), metal=mat("metal", col=(.62, .64, .67), rough=.33, metal=.35, coat=.3), fin=mat("fin", col=(.50, .13, .045), rough=.28, coat=.7), nac=mat("nac", col=(.80, .80, .79), rough=.25, coat=.6), fan=mat("fan", col=(.025, .027, .032), rough=.4, metal=.6), hot=mat("hot", col=(.20, .18, .16), rough=.4, metal=.9))
root = bpy.data.objects.new("jet", None); S.collection.objects.link(root); JET = []
for n, (v, q, u, k) in JT.parts().items(): u = np.asarray(u, float).copy(); u[:, 1] = 1 - u[:, 1]; o = mesh(n, v, q, u, M[k], n[:3] != "pyl"); o.parent = root; JET.append(o)
# ---- light, camera
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); S.collection.objects.link(sun); sun.data.angle = .0093; sun.rotation_mode = "QUATERNION"; w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; T = w.node_tree; bg = T.nodes["Background"]; c = T.nodes.new("ShaderNodeTexCoord"); s = T.nodes.new("ShaderNodeSeparateXYZ"); r = T.nodes.new("ShaderNodeValToRGB"); mp = T.nodes.new("ShaderNodeMapRange"); mp.inputs[1].default_value = -1; T.links.new(c.outputs["Generated"], s.inputs[0]); T.links.new(s.outputs[2], mp.inputs[0]); T.links.new(mp.outputs[0], r.inputs[0]); T.links.new(r.outputs[0], bg.inputs[0]); e = r.color_ramp.elements
e[0].position = 0; e[0].color = (.20, .22, .26, 1); e[1].position = 1; e[1].color = (.06, .13, .34, 1); x = e.new(.485); x.color = (.36, .40, .48, 1); x = e.new(.52); x.color = (.62, .72, .88, 1); x = e.new(.66); x.color = (.17, .31, .62, 1)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); S.collection.objects.link(cam); S.camera = cam; cam.rotation_mode = "QUATERNION"; cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = 36; cam.data.clip_start = .5; cam.data.clip_end = 2e6
S.render.engine = "CYCLES"; C = S.cycles; C.device = "CPU"; C.samples = spp; C.use_adaptive_sampling = True; C.adaptive_threshold = .03; C.use_denoising = True; C.denoiser = "OPENIMAGEDENOISE"; C.max_bounces = 3; C.diffuse_bounces = 2; C.glossy_bounces = 2; C.sample_clamp_indirect = 4
Z = S.render; Z.use_persistent_data = True; Z.film_transparent = True; Z.resolution_x, Z.resolution_y = W, H; Z.resolution_percentage = 100; S.view_settings.view_transform = "Raw"; Z.image_settings.file_format = "OPEN_EXR_MULTILAYER" if False else "OPEN_EXR"; Z.image_settings.color_mode = "RGBA"; Z.image_settings.color_depth = "16"; S.view_settings.look = "None"
tmp = os.path.abspath(f"{out}/tmp{os.getpid()}")
def shoot(p):
    Z.filepath = p; bpy.ops.render.render(write_still=True); i = bpy.data.images.load(p); a = np.empty(W * H * 4, np.float32); i.pixels.foreach_get(a); bpy.data.images.remove(i); return a.reshape(H, W, 4)[::-1].copy()
# depth: a second quick pass with every surface glowing by its distance (kilometres), so ridges stay smooth-edged
dm = bpy.data.materials.new("depth"); dm.use_nodes = True; T = dm.node_tree; T.nodes.clear(); cd = T.nodes.new("ShaderNodeCameraData"); mu = T.nodes.new("ShaderNodeMath"); mu.operation = "MULTIPLY"; mu.inputs[1].default_value = .001; geo = T.nodes.new("ShaderNodeNewGeometry"); sp = T.nodes.new("ShaderNodeSeparateXYZ"); mz = T.nodes.new("ShaderNodeMath"); mz.operation = "MULTIPLY_ADD"; mz.inputs[1].default_value = .001; mz.inputs[2].default_value = 100.; cb = T.nodes.new("ShaderNodeCombineXYZ"); em = T.nodes.new("ShaderNodeEmission"); ou = T.nodes.new("ShaderNodeOutputMaterial"); T.links.new(cd.outputs["View Distance"], mu.inputs[0]); T.links.new(geo.outputs["Position"], sp.inputs[0]); T.links.new(sp.outputs[2], mz.inputs[0]); T.links.new(mu.outputs[0], cb.inputs[0]); T.links.new(mz.outputs[0], cb.inputs[1]); T.links.new(cb.outputs[0], em.inputs[0]); T.links.new(em.outputs[0], ou.inputs[0])
land, cur, P = [], None, None
for t in ts:
    n = round(t * 30); z = f"{out}/{n:05d}.npz"
    if os.path.exists(z): continue
    t0 = time.time(); q = Q.at(t); K = q["place"]
    if K != cur:
        for o in land: m_ = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(m_)
        P = GR.Place(*Q.PLACES[K]["at"]); land = []; cur = K
        for i, (v, fc, uv, im) in enumerate(GR.patches(P, Q.PLACES[K]["levels"])): land.append(mesh(f"g{i}", v, fc, uv, mat(f"g{i}", image(f"g{i}", im), rough=.95, gain=Q.PLACES[K].get("gain", 1.6), sat=Q.PLACES[K].get("sat", 1.1), grit=i < 2))); land[-1].data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = .15; print("patch", K, i, len(v), im.shape, flush=True)
    pos, hd, pit, rol = Ve(q["pos"]), q["heading"], q["pitch"], q["roll"]; RJ = Matrix.Rotation(math.radians(90 - hd), 4, "Z") @ Matrix.Rotation(-math.radians(pit), 4, "Y") @ Matrix.Rotation(math.radians(rol), 4, "X"); base = Matrix.Rotation(math.radians(90 - hd), 4, "Z"); root.matrix_world = Matrix.Translation(pos) @ RJ
    c = pos + base @ Ve(q["cam"]); a = pos + base @ Ve(q["look"]); fw = (a - c).normalized(); cam.location = c; cam.rotation_quaternion = fw.to_track_quat("-Z", "Y") @ Matrix.Rotation(math.radians(q.get("cant", 0)), 3, "Z").to_quaternion(); cam.data.angle = math.radians(q["fov"]); cam.data.shift_y = q.get("shift", 0.)
    az, el = map(math.radians, Q.PLACES[K]["sun"]); sd = Ve((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))); sun.rotation_quaternion = sd.to_track_quat("Z", "Y"); sun.data.energy = 6.8; sun.data.color = (1, .74, .45); bg.inputs[1].default_value = .42; bpy.context.view_layer.update()
    for o in JET: o.hide_render = True
    for o in land: o.hide_render = False
    C.samples = spp; C.use_denoising = True; g = shoot(tmp + "a.exr"); S.view_layers[0].material_override = dm; C.samples = 6; C.use_denoising = False; d = shoot(tmp + "b.exr"); S.view_layers[0].material_override = None
    for o in JET: o.hide_render = False
    for o in land: o.hide_render = True
    C.samples = max(spp * 2, 48); C.use_denoising = True; j = shoot(tmp + "c.exr")
    cq = cam.matrix_world; np.savez_compressed(z, g=g.astype(np.float16), d=d.astype(np.float32)[..., [0, 1, 3]].astype(np.float16), j=j.astype(np.float16), cam=np.array(cq, np.float64), meta=json.dumps(dict(t=t, fov=q["fov"], shift=q.get("shift", 0.), sun=list(sd), place=K, camz=c.z, la0=P.la0, lo0=P.lo0))); print("frame", n, round(time.time() - t0, 1), "s", flush=True)
for x in "abc":
    if os.path.exists(tmp + x + ".exr"): os.remove(tmp + x + ".exr")
