"""globe.py: the winter globe. Real December snow, lit relief, a sea that glitters, and Britain as a solid piece that lifts off, slides along its own latitude and lands.
earth(t, cam, slide=, lift=, glow=) -> float RGB HxWx3 (0..255), project(lat, lon, up) -> x, y, visible
cam = (lat, lon, dist in Earth radii, field of view, screen y of the centre, tilt in degrees: looks up towards the horizon)."""
import math, os
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32; X0, X1, Y0, Y1, Q = -146, 26, 36, 76, 48
A = lambda *v: np.array(v, f)
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
@lru_cache(None)
def data():
    z = np.load(os.path.join(HERE, "data/strip.npz")); d = {k: z[k] for k in z.files}
    # a soft skirt round Britain for its shadow and its light: small, blurred copies
    u = cv2.resize(d["uk"], None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA).astype(f) / 255
    d["uk_s"], d["uk_g"] = cv2.GaussianBlur(u, (0, 0), 2.2), cv2.GaussianBlur(u, (0, 0), 7)
    e = d["uk"].astype(f) / 255; d["edge"] = np.clip((cv2.GaussianBlur(e, (0, 0), 1.6) - .5) * -4 + 1, 0, 1) * e
    w = np.load(os.path.join(HERE, "data/world.npz")); d["w_day"], d["w_land"] = w["day"], w["land"]; return d
@lru_cache(None)
def noises():
    r = np.random.default_rng(51)
    def n(s, lo=4.): q = r.standard_normal((1024, 1024)).astype(f); pad = lambda a, k: cv2.GaussianBlur(np.pad(a, 128, mode="wrap"), (0, 0), k)[128:-128, 128:-128]; a = pad(q, s) - .85 * pad(q, s * lo); return a / a.std()
    return n(9), n(3), n(1.1)
@lru_cache(None)
def stars():
    r = np.random.default_rng(3); v = r.normal(size=(5200, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(5200) ** 5
def vec(la, lo, up=0.): a, b = math.radians(la), math.radians(lo); return np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)]) * (1 + up)
class Cam:
    def __init__(s, lat, lon, dist, fov, cy, tilt=0.):
        u = vec(lat, lon); e = np.cross([0, 0, 1.], u); e /= np.linalg.norm(e); n = np.cross(u, e); t = math.radians(tilt)
        s.F = -u * math.cos(t) + n * math.sin(t); s.R = e; s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy
    def project(s, la, lo, up=0.):
        p = vec(la, lo, up); q = p - s.c; z = q @ s.F; return W / 2 + s.f * (q @ s.R) / z, s.cy - s.f * (q @ s.U) / z, bool((s.c - p) @ p > .015)
def sphere(cam, X, Y, r):
    """Where each line of sight meets a ball of radius r."""
    d = cam.F[None, None] + X[..., None] * cam.R + Y[..., None] * cam.U; nr = np.sqrt((d * d).sum(-1)); d /= nr[..., None]; b = d @ cam.c; cc = cam.c @ cam.c; di = b * b - (cc - r * r); hit = (di > 0) & (b < 0)
    p = (cam.c + (-b - np.sqrt(np.maximum(di, 0)))[..., None] * d) / r; return d, p, hit, b, cc, nr
def ll(p): return np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1))), np.degrees(np.arctan2(p[..., 1], p[..., 0]))
def look(a, la, lo, q=Q, border=0): return cv2.remap(a, ((lo - X0) * q - .5).astype(f), ((Y1 - la) * q - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)
SUN = np.array([.35, .42, .84])
def earth(t, cam, slide=0., lift=0., glow=0., ss=None, ghost=0.):
    ss = ss or float(os.environ.get('SS', 1.5))
    D = data(); w, h = int(W * ss), int(H * ss); X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / ss / cam.f, (cam.cy - (np.arange(h) + .5) / ss) / cam.f); d, p, hit, b, cc, nr = sphere(cam, X, Y, 1.); la, lo = ll(p)
    per = np.sqrt(np.maximum(cc - b * b, 1e-9)); limb = np.where(b < 0, per - 1, .5).astype(f)
    # space
    sky = np.zeros((h, w, 3), f) + A(9, 14, 34); v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * ss, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); st = np.zeros((h, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 900 + 60; sky += cv2.GaussianBlur(st, (0, 0), .75 * ss)[..., None] * A(.92, .95, 1)
    sky += np.exp(-np.maximum(limb, 0) / .012)[..., None] * A(120, 172, 236) * .95 + np.exp(-np.maximum(limb, 0) / .055)[..., None] * A(34, 62, 128) * .9
    vis = np.clip(-(d * p).sum(-1), 0, 1).astype(f)
    ins = (S(la, Y0 + .3, Y0 + 3) * S(-la, -Y1 + .2, -Y1 + 2) * S(lo, X0 + .3, X0 + 3) * S(-lo, -X1 + .3, -X1 + 3)).astype(f)[..., None]
    wx, wy = ((lo + 180) / 360 * D["w_land"].shape[1] - .5).astype(f), ((90 - la) / 180 * D["w_land"].shape[0] - .5).astype(f); wq = lambda a: cv2.remap(a, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f)
    day = look(D["day"], la, lo).astype(f) * ins + wq(D["w_day"]) * (1 - ins); lnd = look(D["land"], la, lo).astype(f)[..., None] / 255 * ins + wq(D["w_land"])[..., None] / 255 * (1 - ins); sh = (look(D["sh"], la, lo, border=128).astype(f)[..., None] / 255 - .5) * ins
    dep = (look(D["dep"], la, lo, border=200).astype(f)[..., None] / 255) * ins + .8 * (1 - ins); cst = look(D["coast"], la, lo).astype(f)[..., None] / 255 * ins
    # sea: blue over depth, two sheets of ripples, a broad path of light
    n1, n2, n3 = noises(); c0 = np.cos(np.radians(la)); T = lambda n, s, a, b_: cv2.remap(n, np.mod(lo * c0 * s + a, 1023).astype(f), np.mod(-la * s + b_, 1023).astype(f), cv2.INTER_LINEAR)
    fade = float(np.clip(1.5 / (np.linalg.norm(cam.c) - .6), .35, 1)); rp = T(n1, 26, t * 5, t * 2) * .5 + T(n2, 30, -t * 7, t * 4) * .30 * fade + T(n3, 34, t * 6, -t * 5) * .10 * fade
    sea = A(24, 74, 134) * (1 - dep) + A(9, 34, 84) * dep + cst * A(26, 66, 78) * .8; px, py = (X * cam.f / W * 2).astype(f), ((cam.cy - Y * cam.f) / H).astype(f)
    path = np.exp(-(((px * .8 + .15) / .62) ** 2 + ((py - .60) / .30) ** 2)); g = np.clip(rp * .5 + .5, 0, 2); sea = sea * (1 + rp[..., None] * .10) + (path * np.clip(g - .62, 0, 1.2) ** 2.4)[..., None] * A(196, 206, 214) * .34 + path[..., None] * A(20, 34, 48)
    lamb = np.clip((p @ (SUN / np.linalg.norm(SUN))) * .55 + .62, .3, 1.12).astype(f)[..., None]
    lum = day.mean(-1, keepdims=True) / 255; day = day * (1 + .17 * S(lum, .55, .8)); ground = day * (1 + sh * (1.15 + .55 * lum)); ground = ground * (1 - .10 * np.clip(-sh * 2, 0, 1) * A(1, .6, 0))
    out = (sea * (1 - lnd) + ground * lnd) * lamb
    # where Britain was: a pale imprint in the sea
    if ghost > 0:
        g0 = look(D["uk"], la, lo).astype(f)[..., None] / 255; g1 = look(D["uk_g"], la, lo, Q / 4).astype(f)[..., None]; hole = sea * lamb * 1.05 + A(26, 46, 60); out = out * (1 - g0 * ghost) + hole * g0 * ghost; e0 = look(D["edge"], la, lo)[..., None]; out += e0 * ghost * A(150, 170, 180) * .45
    # shadow and light under the travelling piece
    if lift > 0 or slide != 0:
        off = lift * 34; q = Q / 4; s = look(D["uk_s"] if lift < .012 else D["uk_g"], la + off * .55, lo - slide - off * .9, q)[..., None]; out *= 1 - s * .62 * min(1, lift / .004 + .25)
        if glow > 0: out += look(D["uk_g"], la, lo - slide, q)[..., None] * glow * A(255, 196, 104) * .42
    am = (1 - np.exp(-.055 / np.maximum(vis, .04)))[..., None]; out = out * (1 - am * .75) + A(104, 152, 218) * am * .75; aa = np.clip((1 - per) * cam.f * ss / math.sqrt(cc - 1) + .5, 0, 1).astype(f)[..., None] * (b < 0)[..., None]; out = out * aa + sky * (1 - aa)
    # Britain itself, on its own ball a little above the ground, with sides
    if lift > 0 or slide != 0 or glow > 0:
        pts = [cam.project(a, o + slide, lift * .42) for a in (49.6, 52, 55, 58, 61.1) for o in (-8.8, -4, 2.1)]; xs, ys = [q[0] for q in pts], [q[1] for q in pts]      # only the patch of the picture it covers
        x0, x1, y0, y1 = (int(np.clip(v, 0, m)) for v, m in ((min(xs) * ss - 40, w), (max(xs) * ss + 40, w), (min(ys) * ss - 40, h), (max(ys) * ss + 90, h))); B = np.s_[y0:y1, x0:x1]
        for k in ([.0, .34, .67, 1.] if lift > .0006 else [1.]) if x1 > x0 and y1 > y0 else []:
            r = 1 + lift * .42 * (.55 + .45 * k) if k < 1 else 1 + lift * .42; _, p2, h2, _, _, _ = sphere(cam, X[B], Y[B], r); a2, o2 = ll(p2); o2 = o2 - slide; u = look(D["uk"], a2, o2).astype(f)[..., None] / 255 * h2[..., None]
            if k < 1: col = A(120, 74, 34) * (.55 + .6 * k)
            else:
                c = look(D["day"], a2, o2).astype(f); s2 = look(D["sh"], a2, o2, border=128).astype(f)[..., None] / 255 - .5; col = (c * A(1.0, 1.16, .95) + A(10, 20, 6)) * (1 + s2 * 1.6); col = col * (1 - .10 * glow) + (c.mean(-1, keepdims=True) * .9 + 60) * A(1.32, 1.02, .52) * .10 * glow; col += look(D["edge"], a2, o2)[..., None] * A(255, 214, 140) * (.30 + .85 * glow)
            out[B] = out[B] * (1 - u) + col * u
    hi = cv2.GaussianBlur(np.clip(out - 205, 0, None), (0, 0), 9 * ss); out = out + hi * .5
    im = cv2.resize(out.astype(f), (W, H), interpolation=cv2.INTER_AREA); return 255 * (1 - np.exp(-np.clip(im, 0, None) / 255 * 1.55)) / (1 - math.exp(-1.55)) * .97
