"""globe.py: an indigo globe whose sea floor glows up through the water. earth(cam) -> float RGB, 0..255. Points may sit above the ground (up, in earth radii) and are hidden properly by the globe."""
import math, os
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32; A = lambda *v: np.array(v, f); SS = float(os.environ.get("SS", 1.5)); KM = 6371.0
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def vec(la, lo, up=0.): a, b = np.radians(la), np.radians(lo); return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1) * np.asarray(1 + np.asarray(up, float))[..., None]
class Cam:
    """Looks at a place from dist earth radii away, tipped back by tilt degrees and turned by turn degrees, with the place at height cy on screen."""
    def __init__(s, lat, lon, dist, cy, tilt=0., turn=0., fov=38.):
        u = vec(lat, lon); e = np.cross([0, 0, 1.], u); e /= np.linalg.norm(e); n = np.cross(u, e); q = math.radians(turn); n, e = n * math.cos(q) + e * math.sin(q), e * math.cos(q) - n * math.sin(q); t = math.radians(tilt); s.F = -u * math.cos(t) + n * math.sin(t); s.R = e; s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy; s.dist = dist; s.ppd = s.f / dist * math.pi / 180
    def project(s, p):
        """points (n,3) in earth radii -> x, y, seen"""
        q = p - s.c; z = q @ s.F; zz = np.maximum(z, 1e-4); L = np.linalg.norm(q, axis=-1); d = q / L[:, None]; b = d @ s.c; di = b * b - (s.c @ s.c - 1); hit = np.where((di > 0) & (b < 0), -b - np.sqrt(np.maximum(di, 0)), 1e9); return W / 2 + s.f * (q @ s.R) / zz, s.cy - s.f * (q @ s.U) / zz, (z > .01) & (L < hit + .004)
    def at(s, la, lo, up=0.): x, y, v = s.project(vec(np.array([la]), np.array([lo]), up)); return float(x[0]), float(y[0]), bool(v[0])
@lru_cache(None)
def data():
    r = lambda n: cv2.cvtColor(cv2.imread(f"{HERE}/data/{n}.jpg"), cv2.COLOR_BGR2RGB); a = {"pac": r("pac"), "world": r("world")}; a["pac2"] = cv2.resize(a["pac"], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); a["soft"] = cv2.GaussianBlur(a["pac"], (0, 0), 1.9); return a
@lru_cache(None)
def stars(): r = np.random.default_rng(3); v = r.normal(size=(5200, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(5200) ** 5
def pic(a, la, lo, x0, y1, q, wrap=False): return cv2.remap(a, ((lo - x0) * q - .5).astype(f), ((y1 - la) * q - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE).astype(f)
def earth(cam, t=0., dim=0., dive=0.):
    """dim: water darker, for lights on top. dive: sea floor brighter."""
    D = data(); ss = SS; w, h = int(W * ss), int(H * ss); X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / ss / cam.f, (cam.cy - (np.arange(h) + .5) / ss) / cam.f); d = cam.F + X[..., None] * cam.R + Y[..., None] * cam.U; d /= np.sqrt((d * d).sum(-1))[..., None]; b = d @ cam.c; cc = cam.c @ cam.c; di = b * b - (cc - 1); p = cam.c + (-b - np.sqrt(np.maximum(di, 0)))[..., None] * d; per = np.sqrt(np.maximum(cc - b * b, 1e-9)); limb = np.where(b < 0, per - 1, .5).astype(f)
    la, lo = np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1))), np.degrees(np.arctan2(p[..., 1], p[..., 0])); yy = np.linspace(0, 1, h, dtype=f)[:, None, None]
    sky = np.zeros((h, w, 3), f) + A(10, 8, 28) * (1 - yy) + A(18, 14, 44) * yy; v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * ss, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); st = np.zeros((h, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 800 + 40; sky += cv2.GaussianBlur(st, (0, 0), .75 * ss)[..., None] * A(.95, .92, 1)
    sky += np.exp(-np.maximum(limb, 0) / .009)[..., None] * A(134, 132, 246) * .95 + np.exp(-np.maximum(limb, 0) / .05)[..., None] * A(66, 48, 146) * .85
    g = pic(D["world"], la, lo, -180, 90, 10, True); l2 = np.where(lo > -60, lo - 360, lo); far = cam.ppd * ss < 20; k = (S(l2, -210, -204) * S(-l2, 60, 66) * S(la, -83.5, -80) * S(-la, -5, -1)).astype(f)[..., None]; n = float(S(cam.ppd, 34, 62)) * .8; a = D["pac2"] if far else D["pac"] if n < .01 else cv2.addWeighted(D["pac"], 1 - n, D["soft"], n, 0); g = g * (1 - k) + pic(a, la, l2, -210, 5, 12 if far else 24) * k
    vis = np.clip(-(d * p).sum(-1), 0, 1).astype(f); u = p.astype(f); sw = (np.sin(u[..., 0] * 31 + u[..., 1] * 17 + t * .5) + np.sin(u[..., 1] * 37 - u[..., 2] * 23 - t * .42) + np.sin(u[..., 2] * 29 + u[..., 0] * 13 + t * .36)) / 3      # light moving slowly through the water
    g = (g / 255) ** 1.42 * A(300, 244, 244); out = g * (1.02 + .16 * dive + .13 * sw[..., None]) * (1 - .5 * dim)
    am = (1 - np.exp(-.05 / np.maximum(vis, .04)))[..., None]; out = out * (1 - am * .75) + A(74, 62, 178) * am * .7; aa = np.clip((1 - per) * cam.f * ss / math.sqrt(cc - 1) + .5, 0, 1).astype(f)[..., None] * (b < 0)[..., None]; out = out * aa + sky * (1 - aa)
    return cv2.resize(out.astype(f), (W, H), interpolation=cv2.INTER_AREA)
