"""real.py: the sixth cut's storm. Real cloud only: GOES-19's own pictures at first light on 3 October 2026, the end of the same night, darkened to night, and the satellite's flashes as soft light inside it. Nothing modelled, no drawn bolts.
    cloud(h, t, H) -> sheet for land.render;  counted(u) -> the light of the first u of the night's flashes"""
import math
from functools import lru_cache
import cv2, numpy as np
import sat as V, cloud as C, land as G
f32 = np.float32; A = lambda *a: np.array(a, f32); sm = V.sm; bl = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
MOON = A(.30, .43, .62)
def geo(x, y): return G.LO0 + x / G.K, np.degrees(np.arctan(np.sinh(np.radians(y / G.K + G.merc(G.LA0)))))
def at(m, box, q, lon, lat, how=cv2.INTER_CUBIC): return cv2.remap(m, ((lon - box[2]) * q - .5).astype(f32), ((box[1] - lat) * q - .5).astype(f32), how, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
SB, SQ = (5.0, 13.0, -75.4, -67.8), 220                                   # the storm pictures: box, pixels a degree
DAY = 276
STEPS = [f"{h}{m:02d}" for h, m in ((10, 40), (10, 50), (11, 0), (11, 10), (11, 20), (11, 30), (11, 40), (11, 50))]
@lru_cache(None)
def pic(i):
    """one real picture, evened out for the rising sun"""
    a = np.load(f"{C.D}/oct10/{DAY}_{STEPS[i]}.npy"); s = cv2.resize(a, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA); p = float(np.percentile(s, 98)); w = cv2.resize(bl(s, 26), a.shape[::-1], interpolation=cv2.INTER_LINEAR); lo = float(np.percentile(s, 1)); return np.clip((a - lo) / (.45 * p + .75 * w), 0, 1.6).astype(f32)
@lru_cache(None)
def flow(i):
    f = [cv2.resize((np.clip(bl(pic(k), 1.5) / 1.3, 0, 1) * 255).astype(np.uint8), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for k in (i, i + 1)]; o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); s = pic(i).shape[::-1]; u = lambda a: cv2.resize(bl(a, 5), s, interpolation=cv2.INTER_LINEAR) * 2; return u(o.calc(f[0], f[1], None)), u(o.calc(f[1], f[0], None))
def scene(h):
    """h: 0 = the first picture (6:40am at the lake), 1 = ten minutes on"""
    i = int(np.clip(h, 0, len(STEPS) - 1.001)); u = float(np.clip(h - i, 0, 1)); a, b = flow(i); y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(f32); w = lambda I, f, s: cv2.remap(I, x - f[..., 0] * s, y - f[..., 1] * s, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); v = u * u * (3 - 2 * u); return w(pic(i), a, u) * (1 - v) + w(pic(i + 1), b, 1 - u) * v
@lru_cache(3)
def tex(h):
    """how bright the real cloud is, its own light and shade lifted a little; and how much of the ground it hides"""
    l = np.maximum(scene(h), 0); f = l + (l - bl(l, 1.2)) * .8; b = bl(l, 14); f = np.clip(f * (1 + .7 * (l - b) / (b + .25)), 0, 3); f = 1.15 * (1 - np.exp(-f / 1.02)); H, W = l.shape; e = np.minimum(np.minimum.outer(np.arange(H), np.arange(W)), np.minimum.outer(np.arange(H)[::-1], np.arange(W)[::-1])).astype(f32); return f.astype(f32), ((.55 * sm(bl(l, 1.2), .30, .80) + .42 * sm(bl(l, 1.2), .55, 1.25)) * sm(e, 2, 260)).astype(f32)
def pulse(d, i):
    g = np.random.default_rng(i + 7); o = 0; t = 0.
    for k in range(int(g.integers(2, 5))): o = max(o, (1 if k == 0 else g.uniform(.45, .95)) * (0 if d < t else min((d - t) / .025 + .3, 1) * math.exp(-(d - t) / (.11 if k < 2 else .19)))); t += g.uniform(.06, .17)
    return o
def flashmap(t, H):
    T, la, lo, e, n = C.ev(); o, a_ = C.order(); m = 0
    for a, i, slow in H:
        d = t - a
        if not 0 <= d < 1.7: continue
        j = o[a_[i]:a_[i + 1]]; k = (T[j] - T[j].min()) * slow <= d; w = e[j[k]] ** .8; m = m + C.splat(la[j[k]], lo[j[k]], w / max(w.sum(), 1) * min(C.flashes()[2][i] ** .5 / 14, 3.2)) * pulse(d, i)
    return None if np.isscalar(m) else m.astype(f32)
def cloud(h, t=0., H=(), moon=1., cover=1., gain=1., gold=None):
    f, al = tex(round(h, 4)); m = flashmap(t, H)
    if m is not None: hot, near, far = bl(m, 1.6) * 26, bl(m, 4.5) * 95, bl(m, 13) * 330
    def sheet(x, y):
        lon, lat = geo(x, y); c = np.clip(at(f, SB, SQ, lon, lat, cv2.INTER_LANCZOS4), 0, 1.5); a = np.clip(at(al, SB, SQ, lon, lat, cv2.INTER_LINEAR), 0, 1) * cover; col = (c ** 1.35)[..., None] * MOON * moon
        if m is not None:
            s = [np.maximum(at(q, C.BOX, 60, lon, lat), 0) for q in (hot, near, far)]; thick = .16 + 1.5 * np.clip(c, 0, 1.2) ** 1.5      # the real cloud's own towers and gaps shape the light
            x_ = (s[0] * .45 + s[1] * 1.0 + s[2] * 1.5) * gain; x_ = 1.9 * x_ / (1 + .55 * x_) * thick * (.22 + .78 * a); lit = x_[..., None] * A(.50, .72, 1.02) + (x_ * x_)[..., None] * A(.20, .17, .10)
        if gold is not None: g = np.maximum(gold(lon, lat), 0) * (.30 + 1.05 * np.clip(c, 0, 1.2) ** 1.3)[..., None]; return col * a[..., None] + g, a * .85
        return col * a[..., None] + (lit if m is not None else 0), a
    return sheet
Q = 240; BOX = V.BOX
GB, GQ = (7.2, 12.4, -74.2, -69.2), 300
@lru_cache(None)
def night(): import lights; F = lights.fl(); F = F[np.argsort(F[:, 0], kind="stable")]; k = (F[:, 1] > GB[0]) & (F[:, 1] < GB[1]) & (F[:, 2] > GB[2]) & (F[:, 2] < GB[3]); F = F[k]; g = np.random.default_rng(3); j = g.normal(0, .016, (len(F), 2)); return F[:, 0], F[:, 1] + j[:, 0], F[:, 2] + j[:, 1]      # GLM places a flash to a few km: a small scatter hides its grid
def lay(la, lo, w):
    m = np.zeros((int((GB[1] - GB[0]) * GQ), int((GB[3] - GB[2]) * GQ)), f32); np.add.at(m, (np.clip(((GB[1] - la) * GQ).astype(int), 0, m.shape[0] - 1), np.clip(((lo - GB[2]) * GQ).astype(int), 0, m.shape[1] - 1)), w); return m
@lru_cache(2)
def counted(u):
    """every flash so far as one fine point of light where it was, added up like a long exposure: amber where few, white gold where most"""
    s, la, lo = night(); n = int(u * len(s)); w = (.10 + .75 * np.random.default_rng(5).pareto(1.35, len(s)).clip(0, 9)).astype(f32)[:n]; m = lay(la[:n], lo[:n], w); fresh = lay(la[:n], lo[:n], w * np.exp(-(n - 1 - np.arange(n)) / 900.))
    c = lay(la[:n], lo[:n], np.ones(n, f32)); d = bl(c, 7) * GQ * GQ / 1e5; k = d / (.9 + d); p = bl(m, .75) * 9; b = bl(m, 3.2) * 26; wide = bl(k, 34); q = (bl(fresh, 1.2) * 9 + bl(fresh, 9) * 60) * (1 - float(sm(np.float32(u), .75, 1.)))
    x = p[..., None] * (A(1.25, .62, .17) + k[..., None] * A(.15, .42, .55)) + b[..., None] * A(.62, .27, .065) + (k ** 1.6)[..., None] * A(1.15, .62, .22) * .95 + wide[..., None] * A(.34, .135, .035) * 1.2 + (q / (1.5 + q))[..., None] * A(.45, .62, .90) * .6; H, W = d.shape; e = sm(np.minimum(np.minimum.outer(np.arange(H), np.arange(W)), np.minimum.outer(np.arange(H)[::-1], np.arange(W)[::-1])).astype(f32), 2, 140)
    x = (x * .40 * np.asarray(e)[..., None]).astype(f32); return lambda lon, lat: at(x, GB, GQ, lon, lat, cv2.INTER_LINEAR)
