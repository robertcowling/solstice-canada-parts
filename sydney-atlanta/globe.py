"""globe.py: the dusk globe, with finer ground for Australia, the Americas and the USA. earth(t, cam) -> float RGB HxWx3 (0..255)."""
import math, os
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32
A = lambda *v: np.array(v, f)
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def sea_colour(c):
    """Sea temperature to colour, kept blue so the land and the gold outline stand out."""
    x = [-2, 2, 7, 11, 14, 18, 24, 30]; p = [(13, 16, 42), (15, 25, 64), (18, 38, 88), (22, 42, 92), (26, 44, 94), (30, 46, 96), (36, 48, 98), (42, 50, 100)]; return np.stack([np.interp(c, x, [q[i] for q in p]) for i in range(3)], -1).astype(f)
@lru_cache(None)
def data():
    d = {}
    for n in ("aus", "ame", "usa", "world", "sea"):
        z = np.load(os.path.join(HERE, f"data/{n}.npz")); d.update({f"{n}_{k}": z[k] for k in z.files})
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
def mix(k, la, lo, world=True):
    """A layer from the world map, with each finer patch feathered in over it."""
    D = data(); o = cv2.remap(D["world_" + k], ((lo + 180) / 360 * 4096 - .5).astype(f), ((90 - la) / 180 * 2048 - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f) if world else np.zeros(la.shape, f) + (127.5 if k == "sh" else 0)
    for n, e in (("aus", 3.), ("ame", 3.), ("usa", 1.5)):
        x0, x1, y0, y1, q = (float(v) for v in D[n + "_box"]); l = (lo - x0) % 360 + x0; w = (S(l, x0, x0 + e) * S(-l, -x1, -x1 + e) * S(la, y0, y0 + e) * S(-la, -y1, -y1 + e)).astype(f)
        if w.max() < .002: continue
        v = cv2.remap(D[f"{n}_{k}"], ((l - x0) * q - .5).astype(f), ((y1 - la) * q - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f); w = w[..., None] if v.ndim == 3 else w; o = o * (1 - w) + v * w
    return o
SUN = np.array([.30, .30, .90])
LIT = A(255, 196, 112)
def earth(t, cam, ss=None):
    ss = ss or float(os.environ.get('SS', 1.5))
    D = data(); w, h = int(W * ss), int(H * ss); X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / ss / cam.f, (cam.cy - (np.arange(h) + .5) / ss) / cam.f); d, p, hit, b, cc, nr = sphere(cam, X, Y, 1.); la, lo = ll(p)
    per = np.sqrt(np.maximum(cc - b * b, 1e-9)); limb = np.where(b < 0, per - 1, .5).astype(f); yy = np.linspace(0, 1, h, dtype=f)[:, None, None]
    # space: plum indigo, a periwinkle rim
    sky = np.zeros((h, w, 3), f) + A(17, 13, 32) * (1 - yy) + A(30, 23, 50) * yy; v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * ss, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); st = np.zeros((h, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 800 + 40; sky += cv2.GaussianBlur(st, (0, 0), .75 * ss)[..., None] * A(.95, .92, 1)
    sky += np.exp(-np.maximum(limb, 0) / .011)[..., None] * A(128, 146, 244) * .95 + np.exp(-np.maximum(limb, 0) / .06)[..., None] * A(74, 62, 138) * .85
    vis = np.clip(-(d * p).sum(-1), 0, 1).astype(f); day, lnd, lit = mix("day", la, lo), mix("land", la, lo)[..., None] / 255, mix("lit", la, lo)[..., None] / 255; sh = mix("sh", la, lo, False)[..., None] / 255 - .5; cst = mix("coast", la, lo, False)[..., None] / 255
    # the sea: its December warmth as colour, soft ripples, a broad sheen, ice
    sx, sy = ((lo - float(D["sea_left"])) % 360 / .5).astype(f), ((float(D["sea_top"]) - la) / .5).astype(f); sq = lambda a: cv2.remap(np.concatenate([a, a[:, :1]], 1), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f)
    n1, n2, n3 = noises(); r0 = 90 - np.abs(la); gx, gy = r0 * np.cos(np.radians(lo)), r0 * np.sin(np.radians(lo)); T = lambda n, s, a, b_: cv2.remap(n, np.mod(gx * s + a, 1023).astype(f), np.mod(gy * s + b_, 1023).astype(f), cv2.INTER_LINEAR); fade = float(np.clip(1.5 / (np.linalg.norm(cam.c) - .6), .35, 1)); rp = (T(n1, 26, t * 5, t * 2) * .22 + T(n2, 30, -t * 7, t * 4) * .30 * fade + T(n3, 34, t * 6, -t * 5) * .10 * fade)[..., None]
    sea = sq(D["sea_rgb"]) * (1 + rp * .085); px, py = (X * cam.f / W * 2).astype(f), ((cam.cy - Y * cam.f) / H).astype(f); path = np.exp(-(((px * .8 + .15) / .62) ** 2 + ((py - .60) / .30) ** 2))[..., None]; sea = sea * (1 + path * .20) + path * np.clip(rp * .5 - .12, 0, 1.2) ** 2 * A(200, 190, 220) * .42
    ice = np.clip((sq(D["sea_ice"])[..., None] - .22) / .5 + T(n2, 13, 40, 9)[..., None] * .10, 0, 1) * (1 - lnd); sea = sea * (1 - ice * .86) + (A(128, 138, 192) + T(n1, 11, 5, 80)[..., None] * 3 + T(n3, 40, 5, 80)[..., None] * 5) * ice * .86; sea += cst * A(120, 116, 150) * .34 * (1 - ice)
    lamb = np.clip((p @ (SUN / np.linalg.norm(SUN))) * .35 + .74, .5, 1.08).astype(f)[..., None]; lum = day.mean(-1, keepdims=True) / 255; gnd = day * (.60 + .12 * lum) * (1 + sh * (1.4 + .5 * lum)) * lamb
    out = sea * lamb * (1 - lnd) + gnd * lnd
    bl = cv2.GaussianBlur(lit, (0, 0), 3.2 * ss)[..., None]; out += (lit * A(255, 206, 128) * 1.15 + bl * A(190, 112, 52) * .9)
    am = (1 - np.exp(-.045 / np.maximum(vis, .04)))[..., None]; out = out * (1 - am * .75) + A(92, 98, 178) * am * .75; aa = np.clip((1 - per) * cam.f * ss / math.sqrt(cc - 1) + .5, 0, 1).astype(f)[..., None] * (b < 0)[..., None]; out = out * aa + sky * (1 - aa)
    hi = np.clip(out - 190, 0, None); out = out + cv2.GaussianBlur(hi, (0, 0), 8 * ss) * .5
    im = cv2.resize(out.astype(f), (W, H), interpolation=cv2.INTER_AREA); return 255 * (1 - np.exp(-np.clip(im, 0, None) / 255 * 1.35)) / (1 - math.exp(-1.35)) * .98
