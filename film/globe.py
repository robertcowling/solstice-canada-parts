"""globe.py: slate-blue relief globe with a year of real flights as gold light. earth(cam, flow, lit, dark) -> float RGB, 0..255"""
import math, os
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32; A = lambda *v: np.array(v, f); SS = float(os.environ.get("SS", 1.5))
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def vec(la, lo, up=0.): a, b = np.radians(la), np.radians(lo); return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1) * (1 + up)
class Cam:
    """Looks at a place from dist earth radii away, tipped back by tilt degrees, with the place at height cy on screen."""
    def __init__(s, lat, lon, dist, cy, tilt=0., fov=38.):
        u = vec(lat, lon); e = np.cross([0, 0, 1.], u); e /= np.linalg.norm(e); n = np.cross(u, e); t = math.radians(tilt); s.F = -u * math.cos(t) + n * math.sin(t); s.R = e; s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy; s.dist = dist; s.ppd = s.f / dist * math.pi / 180
    def project(s, p):
        """unit vectors (n,3) -> x, y, seen"""
        q = p - s.c; z = q @ s.F; zz = np.maximum(z, 1e-4); return W / 2 + s.f * (q @ s.R) / zz, s.cy - s.f * (q @ s.U) / zz, ((s.c - p) * p).sum(-1) > .02
    def at(s, la, lo): x, y, v = s.project(vec(la, lo)[None]); return float(x[0]), float(y[0]), bool(v[0])
@lru_cache(None)
def data():
    z = np.load(f"{HERE}/data/ground2.npz"); d = {"world": z["world"], "tib": z["tib"], "box": z["box"].astype(float), "block": np.load(f"{HERE}/data/block.npz")["m"]}
    a = np.load(f"{HERE}/data/flows.npz"); d["flow"] = [a[k].astype(f) for k in ("a0", "a1", "a2")]; d["world2"] = cv2.resize(d["world"], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); d["tib2"] = cv2.resize(d["tib"], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    b = d["block"].astype(f) / 255; d["edge"] = np.clip(1 - np.abs(cv2.GaussianBlur(b, (0, 0), 2.0) - .5) * 2.6, 0, 1); d["soft"] = cv2.GaussianBlur(b, (0, 0), 1.4); return d
@lru_cache(None)
def stars(): r = np.random.default_rng(3); v = r.normal(size=(4200, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(4200) ** 5
def pic(a, la, lo, x0, y1, q, wrap=False): return cv2.remap(a, ((lo - x0) * q - .5).astype(f), ((y1 - la) * q - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP if wrap else cv2.BORDER_CONSTANT, borderValue=0).astype(f)
def earth(cam, flow=1., lit=0., dark=0., edge=0., hole=0.):
    D = data(); ss = SS; w, h = int(W * ss), int(H * ss); X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / ss / cam.f, (cam.cy - (np.arange(h) + .5) / ss) / cam.f); d = cam.F + X[..., None] * cam.R + Y[..., None] * cam.U; d /= np.sqrt((d * d).sum(-1))[..., None]; b = d @ cam.c; cc = cam.c @ cam.c; di = b * b - (cc - 1); p = cam.c + (-b - np.sqrt(np.maximum(di, 0)))[..., None] * d; per = np.sqrt(np.maximum(cc - b * b, 1e-9)); limb = np.where(b < 0, per - 1, .5).astype(f)
    la, lo = np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1))), np.degrees(np.arctan2(p[..., 1], p[..., 0])); yy = np.linspace(0, 1, h, dtype=f)[:, None, None]
    sky = np.zeros((h, w, 3), f) + A(9, 10, 24) * (1 - yy) + A(16, 17, 38) * yy; v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * ss, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); st = np.zeros((h, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 800 + 40; sky += cv2.GaussianBlur(st, (0, 0), .75 * ss)[..., None] * A(.95, .95, 1)
    sky += np.exp(-np.maximum(limb, 0) / .010)[..., None] * A(112, 146, 236) * .9 + np.exp(-np.maximum(limb, 0) / .055)[..., None] * A(48, 58, 124) * .85
    far = cam.ppd * ss < 13; g = pic(D["world2"] if far else D["world"], la, lo, -180, 90, 10 if far else 20, True); x0, x1, y0, y1, q = D["box"]; k = (S(lo, x0, x0 + 3) * S(-lo, -x1, -x1 + 3) * S(la, y0, y0 + 3) * S(-la, -y1, -y1 + 3)).astype(f)[..., None]
    t2 = cam.ppd * ss < 30; g = g * (1 - k) + pic(D["tib2"] if t2 else D["tib"], la, lo, x0, y1, q / (2 if t2 else 1)) * k
    vis = np.clip(-(d * p).sum(-1), 0, 1).astype(f); l0 = g.mean(-1, keepdims=True); out = (l0 + (g - l0) * 1.0) * .86 * (1 - dark)
    if hole > .001: s = cv2.GaussianBlur(pic(D['soft'], la, lo, x0, y1, q), (0, 0), 5 * ss)[..., None]; out = out * (1 - hole * (1 - s) * (1 - A(.40, .46, .66))) + (out * .30 + A(16, 13, 9)) * s * hole   # the empty plateau, bright in a dimmer world
    if lit > .001:                                            # the block of land above 10,000 ft, warmed from inside
        s = pic(D["soft"], la, lo, x0, y1, q)[..., None]; out = out * (1 - lit * (1 - s) * (1 - A(.30, .36, .56))) + (out * A(.62, .34, .10) + A(20, 11, 3)) * s * lit
    if edge > .001: e = pic(D["edge"], la, lo, x0, y1, q); out += (e[..., None] * A(255, 206, 128) * 1.0 + cv2.GaussianBlur(e, (0, 0), 6 * ss)[..., None] * A(255, 150, 60) * .75) * edge
    if flow > .001:
        i = 0 if cam.ppd * ss > 26 else 1 if cam.ppd * ss > 13 else 2; a = pic(D["flow"][i], la, lo, -30, 78, 36 / 2 ** i); v = np.clip(a, 0, 1.15) ** 1.35; hot = np.clip(a - .62, 0, 1) ** 1.5; gl = cv2.GaussianBlur(v, (0, 0), 5 * ss)
        L = v[..., None] * A(224, 150, 74) * .82 + hot[..., None] * A(150, 150, 130) + gl[..., None] * A(150, 82, 32) * .34; out = out * (1 - .62 * (np.minimum(v, 1) * flow)[..., None]) + L * flow
    am = (1 - np.exp(-.045 / np.maximum(vis, .04)))[..., None]; out = out * (1 - am * .75) + A(74, 96, 172) * am * .75; aa = np.clip((1 - per) * cam.f * ss / math.sqrt(cc - 1) + .5, 0, 1).astype(f)[..., None] * (b < 0)[..., None]; out = out * aa + sky * (1 - aa)
    return cv2.resize(out.astype(f), (W, H), interpolation=cv2.INTER_AREA)
