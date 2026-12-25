"""kit.py: easing, camera and lettering, taken from sahara-amazon/film.py."""
import math, os
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); W, H, FPS = 1080, 1920, 30; f = np.float32; A = lambda *v: np.array(v, f)
PAPER, STONE, CHAMP = (246, 245, 238), (190, 206, 220), (140, 240, 190)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def win(t, a, b, i=.35, o=.35): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
def vec(la, lo, up=0.): a, b = np.radians(la), np.radians(lo); return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1) * (1 + np.asarray(up))[..., None]
class Cam:
    """Looks at a place from dist earth radii away, tipped back by tilt degrees, with the place at height cy on screen."""
    def __init__(s, lat, lon, dist, cy, tilt=0., fov=38.):
        u = vec(lat, lon); e = np.cross([0, 0, 1.], u); e /= np.linalg.norm(e); n = np.cross(u, e); q = math.radians(tilt); s.F = -u * math.cos(q) + n * math.sin(q); s.R = e; s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy; s.dist = dist; s.ppd = s.f / dist * math.pi / 180; s.lat, s.lon = lat, lon
    def project(s, p):
        q = p - s.c; z = q @ s.F; zz = np.maximum(z, 1e-4); return W / 2 + s.f * (q @ s.R) / zz, s.cy - s.f * (q @ s.U) / zz, (((s.c - p) * p).sum(-1) > .015) & (z > 1e-3)
    def at(s, la, lo): x, y, v = s.project(vec(la, lo)[None]); return float(x[0]), float(y[0]), bool(v[0])
@lru_cache(None)
def stars(): r = np.random.default_rng(3); v = r.normal(size=(5200, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(5200) ** 5
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
@lru_cache(256)
def glyph(s, face, size, col, sh):
    ft = font(face, size); runs = [(x, k % 2) for k, x in enumerate(s.split("*")) if x]; tw = sum(ft.getlength(x) for x, _ in runs); w, h = int(tw) + 160, int(size * 1.6) + 110; m = Image.new("L", (w, h), 0); c = Image.new("RGB", (w, h), tuple(col)); d, e = ImageDraw.Draw(m), ImageDraw.Draw(c); x = 80.
    for r, hi in runs:
        d.text((x, h / 2), r, font=ft, fill=255, anchor="lm")
        if hi: e.rectangle([x - 3, 0, x + ft.getlength(r) + 1, h], fill=CHAMP)
        x += ft.getlength(r)
    m = np.asarray(m).astype(f) / 255; s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 3) * 1.6 + cv2.GaussianBlur(m, (0, 0), 16) * 1.7, 0, 1) * sh; return m, s1, np.asarray(c).astype(f), tw
def text(im, xy, s, size, col=PAPER, a=1., anchor="m", face="Inter-Bold", sh=.86):
    if a <= .01: return
    m, s1, c, tw = glyph(s, face, size, tuple(col), sh); h, w = m.shape; x = xy[0] - {"m": w / 2, "l": 80, "r": 80 + tw}[anchor]; y = xy[1] - h / 2; ix, iy = math.floor(x), math.floor(y); fx, fy = x - ix, y - iy
    if fx > .02 or fy > .02: T = np.float32([[1, 0, fx], [0, 1, fy]]); m, s1 = cv2.warpAffine(m, T, (w, h)), cv2.warpAffine(s1, T, (w, h))
    x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; k = s1[q][..., None] * a; r *= 1 - k; r += k * A(4, 8, 20); k = m[q][..., None] * a; r *= 1 - k; r += k * c[q]
def smooth(K, t):
    """monotone cubic through the keys, in log distance: no overshoot, no stops"""
    T = np.array([k[0] for k in K]); V = np.array([[k[1], k[2], math.log(k[3]), k[4], k[5]] for k in K], float); t = min(max(t, T[0]), T[-1]); d = np.diff(V, axis=0) / np.diff(T)[:, None]; g = np.zeros_like(V); g[0], g[-1] = d[0] * 0, d[-1] * 0
    for n in range(1, len(T) - 1): a, b = d[n - 1], d[n]; w1, w2 = 2 * (T[n + 1] - T[n]) + T[n] - T[n - 1], T[n + 1] - T[n] + 2 * (T[n] - T[n - 1]); g[n] = np.where(a * b > 0, (w1 + w2) / (w1 / np.where(a == 0, 1, a) + w2 / np.where(b == 0, 1, b)), 0)
    n = min(int(np.searchsorted(T, t, "right")) - 1, len(T) - 2); s = T[n + 1] - T[n]; u = (t - T[n]) / s; return V[n] * (1 + 2 * u) * (1 - u) ** 2 + V[n + 1] * u * u * (3 - 2 * u) + g[n] * s * u * (1 - u) ** 2 - g[n + 1] * s * u * u * (1 - u)
