"""globe.py: the dusk globe for the 45 North ring. Indigo night, moonlit December snow and sea ice, a sea coloured by its real warmth, city lights, and Britain as a solid lit piece that lifts off and goes right round the world on its own latitude.
earth(t, cam, slide=, lift=, glow=, ghost=) -> float RGB HxWx3 (0..255). slide is in degrees and may run to -360."""
import math, os
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32; _b = np.load(os.path.join(HERE, 'data/ring.npz'))['box'].astype(float); X0, X1, Y0, Y1, Q = _b; FULL = X1 - X0 > 359; UX0, UY1, UQ = 6, 48, 96
A = lambda *v: np.array(v, f)
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def sea_colour(c):
    """Sea temperature to colour: indigo, cornflower, rose, copper, gold."""
    x = [-2, 2, 5, 8, 10.5, 14, 18, 25]; p = [(15, 18, 44), (20, 29, 66), (33, 47, 94), (60, 66, 112), (96, 76, 108), (128, 88, 98), (150, 106, 94), (166, 132, 108)]; return np.stack([np.interp(c, x, [q[i] for q in p]) for i in range(3)], -1).astype(f)
@lru_cache(None)
def data():
    d = {}
    for n in ("ring", "uk", "world", "sea"):
        z = np.load(os.path.join(HERE, f"data/{n}.npz")); d.update({f"{n}_{k}": z[k] for k in z.files})
    u = cv2.resize(d["uk_uk"], None, fx=1 / 6, fy=1 / 6, interpolation=cv2.INTER_AREA).astype(f) / 255; u = np.pad(u, 60); d["uk_s"], d["uk_g"] = cv2.GaussianBlur(u, (0, 0), 3), cv2.GaussianBlur(u, (0, 0), 10)
    e = d["uk_uk"].astype(f) / 255; d["uk_edge"] = np.clip((cv2.GaussianBlur(e, (0, 0), 2.4) - .5) * -4 + 1, 0, 1) * e
    d["sea_rgb"] = sea_colour(d["sea_sst"]); return d
@lru_cache(None)
def noises():
    r = np.random.default_rng(51)
    def n(s, lo=4.): q = r.standard_normal((1024, 1024)).astype(f); pad = lambda a, k: cv2.GaussianBlur(np.pad(a, 128, mode="wrap"), (0, 0), k)[128:-128, 128:-128]; a = pad(q, s) - .85 * pad(q, s * lo); return a / a.std()
    return n(9), n(3), n(1.1)
@lru_cache(None)
def stars():
    r = np.random.default_rng(3); v = r.normal(size=(4200, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(4200) ** 5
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
def ring(a, la, lo): return cv2.remap(a, ((lo - X0) % 360 * Q - .5).astype(f), ((Y1 - la) * Q - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f)
def wrap(o): return (o + 184) % 360 - 184
def patch(a, la, lo, q=UQ, pad=0): return cv2.remap(a, ((wrap(lo) - UX0) * q - .5 + pad).astype(f), ((UY1 - la) * q - .5 + pad).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(f)
SUN = np.array([.30, .30, .90])
LIT = A(255, 196, 112)
def earth(t, cam, slide=0., lift=0., glow=0., ss=None, ghost=0., outline=0., air=None):
    ss = ss or float(os.environ.get('SS', 1.5)); moving = lift > 0 or glow > 0
    D = data(); w, h = int(W * ss), int(H * ss); X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / ss / cam.f, (cam.cy - (np.arange(h) + .5) / ss) / cam.f); d, p, hit, b, cc, nr = sphere(cam, X, Y, 1.); la, lo = ll(p)
    per = np.sqrt(np.maximum(cc - b * b, 1e-9)); limb = np.where(b < 0, per - 1, .5).astype(f); yy = np.linspace(0, 1, h, dtype=f)[:, None, None]
    # space: plum indigo, a periwinkle rim
    sky = np.zeros((h, w, 3), f) + A(17, 13, 32) * (1 - yy) + A(30, 23, 50) * yy; v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * ss, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); st = np.zeros((h, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 800 + 40; sky += cv2.GaussianBlur(st, (0, 0), .75 * ss)[..., None] * A(.95, .92, 1)
    sky += np.exp(-np.maximum(limb, 0) / .011)[..., None] * A(128, 146, 244) * .95 + np.exp(-np.maximum(limb, 0) / .06)[..., None] * A(74, 62, 138) * .85
    vis = np.clip(-(d * p).sum(-1), 0, 1).astype(f); ins = (S(la, Y0 + .3, Y0 + 3) * S(-la, -Y1 + .2, -Y1 + 2) * (1 if FULL else S(lo, X0 + .3, X0 + 3) * S(-lo, -X1 + .3, -X1 + 3))).astype(f)[..., None]
    wx, wy = ((lo + 180) / 360 * 4096 - .5).astype(f), ((90 - la) / 180 * 2048 - .5).astype(f); wq = lambda a: cv2.remap(a, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f)
    mixd = lambda k: ring(D["ring_" + k], la, lo) * (ins if k == "day" else ins[..., 0]) + wq(D["world_" + k]) * (1 - (ins if k == "day" else ins[..., 0]))
    day, lnd, lit = mixd("day"), mixd("land")[..., None] / 255, mixd("lit")[..., None] / 255; sh = (ring(D["ring_sh"], la, lo)[..., None] / 255 - .5) * ins; cst = ring(D["ring_coast"], la, lo)[..., None] / 255 * ins
    # the sea: its December warmth as colour, soft ripples, a broad sheen, ice
    sx, sy = ((lo - float(D["sea_left"])) % 360 / .5).astype(f), ((float(D["sea_top"]) - la) / .5).astype(f); sq = lambda a: cv2.remap(np.concatenate([a, a[:, :1]], 1), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f)
    n1, n2, n3 = noises(); r0 = 90 - la; gx, gy = r0 * np.cos(np.radians(lo)), r0 * np.sin(np.radians(lo)); T = lambda n, s, a, b_: cv2.remap(n, np.mod(gx * s + a, 1023).astype(f), np.mod(gy * s + b_, 1023).astype(f), cv2.INTER_LINEAR); fade = float(np.clip(1.5 / (np.linalg.norm(cam.c) - .6), .35, 1)); rp = (T(n1, 26, t * 5, t * 2) * .22 + T(n2, 30, -t * 7, t * 4) * .30 * fade + T(n3, 34, t * 6, -t * 5) * .10 * fade)[..., None]
    sea = sq(D["sea_rgb"]) * (1 + rp * .085); px, py = (X * cam.f / W * 2).astype(f), ((cam.cy - Y * cam.f) / H).astype(f); path = np.exp(-(((px * .8 + .15) / .62) ** 2 + ((py - .60) / .30) ** 2))[..., None]; sea = sea * (1 + path * .20) + path * np.clip(rp * .5 - .12, 0, 1.2) ** 2 * A(200, 190, 220) * .42
    ice = np.clip((sq(D["sea_ice"])[..., None] - .22) / .5 + T(n2, 13, 40, 9)[..., None] * .10, 0, 1) * (1 - lnd); sea = sea * (1 - ice * .86) + (A(128, 138, 192) + T(n1, 11, 5, 80)[..., None] * 3 + T(n3, 40, 5, 80)[..., None] * 5) * ice * .86; sea += cst * A(120, 116, 150) * .34 * (1 - ice)
    lamb = np.clip((p @ (SUN / np.linalg.norm(SUN))) * .35 + .74, .5, 1.08).astype(f)[..., None]; lum = day.mean(-1, keepdims=True) / 255; gnd = day * (.60 + .12 * lum) * (1 + sh * (1.4 + .5 * lum)) * lamb
    out = sea * lamb * (1 - lnd) + gnd * lnd
    if air is not None and air[1] > .01:                       # the real cold: (temperature field, strength, cut, mist). Only air colder than the cut is drawn, as a bank of drifting frost with a bright, feathered front and a shadow ahead of it
        fx, fy = ((wrap(lo) + 150) * 2).astype(f), ((82 - la) * 2).astype(f); T = cv2.remap(air[0], fx, fy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=9.)[..., None]; cut = air[2]; m = cv2.remap(air[3], fx * 4, fy * 4, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None]
        ed = (S(82 - la, .2, 5) * S(wrap(lo) + 150, 1, 12) * S(50 - wrap(lo), 1, 9)).astype(f)[..., None] * air[1]; Z = T + m * 2.2 - cut; q = S(-Z, 0, 2.2); c = np.clip(-Z / 24, 0, 1) ** .8; out = out * (1 - S(-Z, -7, 0) * (1 - q) * .42 * ed); col = (A(64, 122, 222) * (1 - c) + A(214, 238, 255) * c) * (1 + np.maximum(m, -1.3) * (.22 - .08 * c)); k = q * (.62 + .30 * c) * ed
        out = out * (1 - k) + col * (1 + sh * .9 * lnd) * lamb * k; out += np.exp(-((Z + .9) / 1.1) ** 2) * A(170, 214, 255) * .42 * ed; lit = lit * (1 - .55 * k)
    if ghost > 0:                                             # the space Britain left behind
        g0 = patch(D["uk_uk"], la, lo)[..., None] / 255 * ghost; out = out * (1 - g0) + (sea * lamb * .92 + A(10, 8, 22)) * g0 + patch(D["uk_edge"], la, lo)[..., None] * ghost * LIT * .55; lit = lit * (1 - g0)
    bl = cv2.GaussianBlur(lit, (0, 0), 3.2 * ss)[..., None]; out += (lit * A(255, 206, 128) * 1.15 + bl * A(190, 112, 52) * .9)
    if moving:                                                # its shadow, and the warm light under it
        off = lift * 30; q = UQ / 6; s = patch(D["uk_s"] if lift < .015 else D["uk_g"], la + off * .5, lo - slide - off * .9, q, 60)[..., None]; out *= 1 - s * .60 * min(1, lift / .004)
        if glow > 0: out += patch(D["uk_g"], la, lo - slide, q, 60)[..., None] * glow * A(255, 170, 84) * .55
    am = (1 - np.exp(-.045 / np.maximum(vis, .04)))[..., None]; out = out * (1 - am * .75) + A(92, 98, 178) * am * .75; aa = np.clip((1 - per) * cam.f * ss / math.sqrt(cc - 1) + .5, 0, 1).astype(f)[..., None] * (b < 0)[..., None]; out = out * aa + sky * (1 - aa)
    if moving:                                                # Britain, on its own ball a little above the ground, with sides
        pts = [cam.project(a, o + slide, lift * .42) for a in (49.6, 52, 55, 58, 61.1) for o in (-8.8, -4, 2.1)]; xs, ys = [q[0] for q in pts], [q[1] for q in pts]; x0, x1, y0, y1 = (int(np.clip(v, 0, m)) for v, m in ((min(xs) * ss - 40, w), (max(xs) * ss + 40, w), (min(ys) * ss - 40, h), (max(ys) * ss + 90, h))); B = np.s_[y0:y1, x0:x1]
        for k in ([.0, .25, .5, .75, 1.] if lift > .0006 else [1.]) if x1 > x0 and y1 > y0 else []:
            r = 1 + lift * .42 * (.55 + .45 * k); _, p2, h2, _, _, _ = sphere(cam, X[B], Y[B], r); a2, o2 = ll(p2); o2 = o2 - slide; u = patch(D["uk_uk"], a2, o2)[..., None] / 255 * h2[..., None]
            if k < 1: col = A(150, 82, 52) * (.42 + .75 * k)
            else:
                s2 = (patch(D["uk_sh"], a2, o2)[..., None] - 128) / 255; col = patch(D["uk_day"], a2, o2) * A(.86, .82, .92) * (1.06 + s2 * 1.8) + A(20, 12, 10); l2 = patch(D["uk_lit"], a2, o2)[..., None] / 255; b2 = cv2.GaussianBlur(l2, (0, 0), 3 * ss)[..., None]; col = col + l2 * A(255, 200, 118) * 1.15 + b2 * A(200, 120, 54) * .8 + patch(D["uk_edge"], a2, o2)[..., None] * A(255, 204, 128) * (.42 + .6 * glow)
            out[B] = out[B] * (1 - u) + col * u
    if outline > .01:                                         # Britain stays at home; only its glowing outline travels, so the ground under it shows
        u = patch(D["uk_uk"], la, lo - slide) / 255 * (per < 1) * (b < 0); u = u.astype(f); e = cv2.GaussianBlur(u, (0, 0), 1.9 * ss); e = np.clip(4 * e * (1 - e) * 1.25, 0, 1) ** 1.3; g = cv2.GaussianBlur(e, (0, 0), 9 * ss)
        dk = cv2.GaussianBlur(e, (0, 0), 4 * ss)[..., None]; out *= 1 - np.clip(dk * .75, 0, .55) * outline; out += (u[..., None] * A(255, 190, 100) * .13 + g[..., None] * A(255, 168, 78) * 1.1) * outline; k = e[..., None] * outline; out = out * (1 - k) + A(255, 232, 178) * 1.25 * k
    hi = np.clip(out - 190, 0, None); out = out + cv2.GaussianBlur(hi, (0, 0), 8 * ss) * .5
    im = cv2.resize(out.astype(f), (W, H), interpolation=cv2.INTER_AREA); return 255 * (1 - np.exp(-np.clip(im, 0, None) / 255 * 1.35)) / (1 - math.exp(-1.35)) * .98
