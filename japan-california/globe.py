"""globe.py: the Earth as one sheet: a flat Mercator map (k=0), a globe (k=1) or anything between, centred on the fold at 170.75 W, drawn on the graphics card.
The half west of the fold can lift and turn over like a page (page = 0 to pi) and lands as an exact reflection. From ../great-circle, in dusk colours."""
import math, os, sys
import cv2, moderngl, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32; LON0 = -170.75
A = lambda *v: np.array(v, float)
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def merc(la): return np.log(np.tan(np.pi / 4 + np.radians(np.clip(la, -86.6, 86.6)) / 2))
def off(lo): return (np.asarray(lo, float) - LON0 + 180) % 360 - 180            # degrees east of the fold
def place(la, lo, k, up=0., page=0.):
    """latitude, longitude -> 3D. x east, y north, z towards the viewer. page turns everything west of the fold about it"""
    la = np.asarray(la, float); l = np.radians(off(lo)); c = max(k * (2 - k), 1e-3); q = k * k; p = np.radians(la); C = np.cos(p); r = (1 - q) + q * C; w = (1 - q) ** 3; y = w * merc(la) + (1 - w) * np.sin(p); u = 1 + up * q
    P = np.stack(np.broadcast_arrays(r * u * np.sin(c * l) / c, y * u, -2 * r * u * np.sin(c * l / 2) ** 2 / c + q / c * C * u + (1 - q) + up * (1 - q)), -1)
    if page: w = l < 0; P[..., 2] = np.where(w, P[..., 2] - P[..., 0] * math.sin(page), P[..., 2]); P[..., 0] = np.where(w, P[..., 0] * math.cos(page), P[..., 0])
    return P
VS = """#version 330
in vec2 g; uniform float k, page; uniform mat4 V; out vec2 ll; out vec3 P; const float PI = 3.14159265358979;
vec3 place(float la, float lo){ float c = max(k * (2. - k), 1e-3), s = k * k, l = lo, p = la, q = clamp(p, -1.51145, 1.51145), C = cos(p), r = (1. - s) + s * C, w = (1. - s) * (1. - s) * (1. - s), y = w * log(tan(PI / 4. + q / 2.)) + (1. - w) * sin(p), h = sin(c * l / 2.);
  return vec3(r * sin(c * l) / c, y, -2. * r * h * h / c + s / c * C + (1. - s)); }
void main(){ ll = g; P = place(g.y, g.x); if(page > 0.){ P.z -= P.x * sin(page); P.x *= cos(page); } gl_Position = V * vec4(P, 1.); }"""
FS = """#version 330
in vec2 ll; in vec3 P; out vec4 o; const float PI = 3.14159265358979;
uniform sampler2D wa, wb, na, nb; uniform float k, lon0, side, turn, shade, alpha, grat, lights, dim; uniform vec3 eye, L; uniform vec4 box;
vec4 pick(sampler2D w, sampler2D n, vec2 a, float m, vec2 dx, vec2 dy){ vec2 uw = vec2((a.x + 180.) / 360., (90. - a.y) / 180.), un = vec2((a.x - box.x) / (box.y - box.x), (box.w - a.y) / (box.w - box.z)); vec2 s = vec2(box.y - box.x, box.z - box.w);
  return mix(textureGrad(w, uw, dx / vec2(360., -180.), dy / vec2(360., -180.)), textureGrad(n, un, dx / s, dy / s), m); }
float gl(float v, float s){ float d = abs(fract(v / s - .5) - .5) * s; float w = fwidth(v); return w > s * .5 ? 0. : 1. - smoothstep(w * .5, w * 1.5, d); }
void main(){
  vec2 raw = degrees(ll); if(side * raw.x < 0.) discard;
  vec2 a = vec2(mod(raw.x + lon0 + 180., 360.) - 180., raw.y); vec2 dx = dFdx(raw), dy = dFdy(raw);
  float m = smoothstep(box.x, box.x + 1., a.x) * (1. - smoothstep(box.y - 1.5, box.y, a.x)) * smoothstep(box.z, box.z + 1., a.y) * (1. - smoothstep(box.w - 1.5, box.w, a.y));
  vec4 A = pick(wa, na, a, m, dx, dy), B = pick(wb, nb, a, m, dx, dy); vec3 day = pow(A.rgb, vec3(2.2)); float land = smoothstep(.42, .58, B.a), lit = A.a;
  vec2 g = atanh(clamp((B.rg * 255. - 127.5) / 128., -.985, .985)) / mix(9., 4.95, m); float h = B.b * 16000. - 8000.; h = mix(h, -4300., smoothstep(76., 84., a.y)); g *= 1. - smoothstep(83., 84.8, abs(a.y));
  vec3 E = normalize(dFdx(P) * dy.y - dFdy(P) * dx.y); E *= sign(dx.x * dy.y - dx.y * dy.x); vec3 Nn = normalize(dFdy(P) * dx.x - dFdx(P) * dy.x); Nn *= sign(dx.x * dy.y - dx.y * dy.x); vec3 n0 = normalize(cross(E, Nn)); vec3 v = normalize(eye - P); if(dot(n0, v) < 0.){ if(k < .02) n0 = -n0; else discard; }     // the inside of the half-open globe is never seen
  float ex = mix(14., 9., m); vec3 n = normalize(n0 - ex * (g.x * E - g.y * Nn) * land); vec3 l = normalize(L); float sh = dot(n, l) / max(dot(n0, l), .25); if(side < 0.) sh = 1. + ex * (g.x * .73 * turn + g.y * .83);     // the page keeps its own light as it turns
  sh = clamp(sh, .30, 1.85);
  float lum = dot(day, vec3(.3, .55, .15)); float snow = smoothstep(.22, .62, lum) * smoothstep(20., 45., abs(a.y)) * (1. - m);
  float dep = clamp(-h / 5200., 0., 1.); vec3 sea = mix(vec3(.030, .050, .150), vec3(.0125, .0150, .0580), pow(dep, .6));
  float ice = smoothstep(.30, .75, lum) * (1. - land) * (1. - smoothstep(76., 81., a.y)); sea = mix(sea, vec3(.16, .18, .32), ice * .7);
  vec3 ground = mix(vec3(.052, .038, .078), vec3(.235, .150, .150), smoothstep(.01, .30, lum)) + day * vec3(.16, .12, .13); ground = mix(ground, vec3(.24, .25, .37), snow * .85); vec3 c = mix(sea, ground * mix(1., sh, .95), land);
  float coast = 1. - smoothstep(0., .5, abs(B.a - .5)); c += vec3(.46, .38, .50) * coast * .20;
  float q = max(lit - .07, 0.) / .93; vec3 city = vec3(1.0, .60, .26) * pow(q, 1.25) * 1.5 * lights; c += city * smoothstep(.05,.3,land + .3);
  c += vec3(.50, .46, .70) * max(gl(raw.x + lon0, 15.) * (1. - smoothstep(68., 79., abs(a.y)) * smoothstep(.3, .9, k)), gl(a.y, 15.) * (1. - smoothstep(84., 86., abs(a.y)))) * grat;
  float nl = dot(n0, l); float key = mix(1., .40 + .80 * smoothstep(-.25, .95, nl), k); float rim = pow(1. - clamp(dot(n0, v), 0., 1.), 3.2) * k; c = c * key * 1.5; c = mix(c, vec3(.17, .17, .42), rim * .60); c *= dim * (side < 0. ? shade : 1.);
  float edge = 1.; if(k < .999) edge = 1. - smoothstep(84.6, 86.4, abs(a.y)) * (1. - smoothstep(.80, .97, k));
  if(side < 0.) edge *= smoothstep(-92., -72., raw.x);   // the turning page
  o = vec4(c, edge * alpha); }"""
class Cam:
    """eye, looking along F with U up on screen; f pixels of focal length; the look point lands at height cy"""
    def __init__(s, eye, F, U, foc, cy): s.c, s.F = A(*eye), F / np.linalg.norm(F); r = np.cross(s.F, U); s.R = r / np.linalg.norm(r); s.U = np.cross(s.R, s.F); s.f = foc; s.cy = cy
    def project(s, p):
        q = p - s.c; z = np.maximum(q @ s.F, 1e-4); return W / 2 + s.f * (q @ s.R) / z, s.cy - s.f * (q @ s.U) / z, z
    def mat(s):
        n, fa = .02, 60.; M = np.zeros((4, 4)); x = 2 * s.f / W; y = 2 * s.f / H; oy = 1 - 2 * s.cy / H
        M[0, :3] = x * s.R; M[0, 3] = -x * (s.R @ s.c); M[1, :3] = y * s.U + oy * s.F; M[1, 3] = -(y * s.U + oy * s.F) @ s.c; a, b = (fa + n) / (fa - n), -2 * fa * n / (fa - n); M[2, :3] = a * s.F; M[2, 3] = -a * (s.F @ s.c) + b; M[3, :3] = s.F; M[3, 3] = -s.F @ s.c; return M
def normal(la, lo, k):
    e = .02; a = place(la, lo + e, k) - place(la, lo - e, k); b = place(la + e, lo, k) - place(la - e, lo, k); n = np.cross(a, b); return n / np.linalg.norm(n, axis=-1, keepdims=True)
def look(la, lo, k, scale, tilt=0., D=6., cy=960.):
    """camera over a point: scale = pixels per radian of ground there; tilt leans it back towards the top of the screen"""
    T = place(la, lo, k); n = normal(la, lo, k); e = place(la, lo + .02, k) - place(la, lo - .02, k); r = e / np.linalg.norm(e); u = np.cross(n, r); t = math.radians(tilt); F = -n * math.cos(t) + u * math.sin(t); return Cam(T - F * D, F, np.cross(r, F), scale * D, cy)
class Earth:
    def __init__(s, ss=2):
        s.w, s.h = W * ss, H * ss; g = s.g = moderngl.create_standalone_context(**({"backend": "egl"} if sys.platform.startswith("linux") else {})); s.p = g.program(vertex_shader=VS, fragment_shader=FS); nx, ny = 1440, 720; x, y = np.meshgrid(np.linspace(-np.pi, np.pi, nx + 1), np.linspace(-np.pi / 2, np.pi / 2, ny + 1))
        q = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)).ravel(); idx = np.stack([q, q + 1, q + nx + 1, q + 1, q + nx + 2, q + nx + 1], 1).astype(np.int32)
        s.v = g.vertex_array(s.p, [(g.buffer(np.stack([x, y], -1).astype(f).tobytes()), "2f", "g")], g.buffer(idx.tobytes())); s.tex = []
        for n, path in (("world", HERE + "/../great-circle/data/world.npz"), ("cal", HERE + "/data/cal.npz")):
            z = np.load(path); s.box = tuple(z["box"][:4].astype(float))
            for key in "ab":
                d = z[key]
                if n == "cal" and key == "a": d = d.copy(); d[..., 3] = np.clip((d[..., 3].astype(f) - 66) * 255 / 189, 0, 255)      # the desert's own faint glow is not a town
                t = g.texture((d.shape[1], d.shape[0]), 4, np.ascontiguousarray(d).tobytes()); del d; t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = 8.; t.repeat_x = n == "world"; t.repeat_y = False; s.tex.append(t)
        s.fb = g.framebuffer([g.texture((s.w, s.h), 4, dtype="f2")], g.depth_renderbuffer((s.w, s.h)))
    def draw(s, cam, k, page=0., veil=1., grat=.03, lights=1., dim=1.):
        g = s.g; s.fb.use(); g.enable(moderngl.DEPTH_TEST | moderngl.BLEND); s.fb.clear(0, 0, 0, 0); p = s.p; L = -cam.F * .75 - cam.R * .55 + cam.U * .62
        for j, n in enumerate(("wa", "wb", "na", "nb")): s.tex[j].use(j); p[n].value = j
        for n, v in dict(k=k, lon0=LON0, grat=grat, lights=lights, dim=dim, eye=tuple(cam.c), L=tuple(L), box=s.box).items():
            if n in p: p[n].value = v
        p["V"].write(cam.mat().T.astype(f).tobytes())
        for side, a, pg in (((0., 1., 0.),) if not page else ((1., 1., 0.), (-1., veil, page))):
            if a > .004: p["side"].value = side; p["alpha"].value = a; p["page"].value = pg; p["turn"].value = 1. if math.cos(pg) >= 0 else -1.; p["shade"].value = 1 - .30 * math.sin(pg); g.enable(moderngl.DEPTH_TEST) if side >= 0 or page < 3.1 else g.disable(moderngl.DEPTH_TEST); s.v.render()
        a = np.frombuffer(s.fb.read(components=4, dtype="f2"), np.float16).reshape(s.h, s.w, 4)[::-1].astype(f); return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
