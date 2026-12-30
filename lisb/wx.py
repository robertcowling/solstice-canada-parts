"""wx.py: the weather, twice. Two full-width views of the night Earth, same scale, one above the other: rain through the year (GPCP), August pressure, wind and sea (ERA5)."""
import math
from functools import lru_cache
import cv2, numpy as np
import globe as G, film as F
HERE, W, f, A = G.HERE, G.W, np.float32, G.A; P = 960; MON = ("January", "February", "March", "April", "May", "June", "July", "August")
VIEW = dict(pw=(41.5, -25.5, 57, 640), cw=(41.5, -138.8, 57, 270), pc=(39.2, -11.6, 17.5, 640), cc=(37.75, -124.9, 17.5, 250))          # centre lat, lon, degrees across, row of the centre
SPOT = dict(p=F.LIS, c=F.SF); NAME = dict(p="Lisbon", c="San Francisco"); COL = dict(p=F.GOLD, c=F.COLD)
@lru_cache(None)
def cam(n): la, lo, d, cy = VIEW[n]; w = d * math.cos(math.radians(la)) * math.pi / 180; return G.Cam(la, lo, w / 2 / math.tan(math.radians(6)), 12, 480 + cy)
def xy(n, la, lo): x, y, _ = cam(n).project(la, lo); return x, y - 480
@lru_cache(None)
def grid(n):
    c = cam(n); X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / c.f, (c.cy - (np.arange(P) + 480.5)) / c.f); return G.ll(G.sphere(c, X, Y, 1.)[1])
@lru_cache(None)
def land(n):
    la, lo = grid(n); D = G.data(); o = cv2.remap(D["world_land"], ((lo + 180) / 360 * 4096 - .5).astype(f), ((90 - la) / 180 * 2048 - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f)
    for r in G.REG: w = G.inside(la, lo, r); o = o * (1 - w) + G.ring(D[f"ring_{r}_land"], la, lo, r) * w
    return o / 255
@lru_cache(None)
def base(n):
    c = cam(n); u = -c.F; G.SUN = u * .75 + np.array([0, 0, .25]) + c.R * -.35; im = G.earth(3., c); l = land(n); s = slice(480, 1440); lm = l[..., None]
    k = "pt" if n[0] == "p" else "ca"; sea = im[s].copy(); im[s] = np.clip(sea * (1 - lm) * A(.52, .56, .80) + sea * lm * 1.12, 0, 255)                                                  # a deeper, bluer sea, so the data can glow on it
    F.paint(im, c, k, F.AMBER if k == "pt" else F.BLUE, .34); e = np.zeros_like(im); g = np.hypot(cv2.Sobel(l, 5, 1, 0), cv2.Sobel(l, 5, 0, 1)); e = np.clip(g / 2.2, 0, 1)[..., None]; im[s] = im[s] * (1 - .55 * e) + A(196, 202, 236) * .55 * e
    F.line(im, c, F.shape(k), F.NC if k == "pt" else F.IC, .95, 3, glow=F.WG if k == "pt" else (90, 150, 255)); return im[s].copy()
@lru_cache(None)
def aug(): z = np.load(f"{HERE}/data/aug.npz"); return {k: z[k].astype(f) for k in z.files}
@lru_cache(None)
def fld(n, k):
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    a = aug()[k]; la, lo = grid(n)
    if k == "sst": bad = ~np.isfinite(a) | (a < 200); a = a[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))] - 273.15
    if k == "msl": a = gaussian_filter(a, (4, 4), mode=("nearest", "wrap")) / 100
    return cv2.remap(np.concatenate([a[:, -4:], a, a[:, :4]], 1).astype(f), ((lo % 360) * 4 + 4).astype(f), (np.clip(70 - la, 0, 49.9) * 4).astype(f), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
@lru_cache(None)
def edge(n): return G.S(grid(n)[0], 19.5, 25).astype(f)[..., None]          # the data stop at 20 north; fade there
@lru_cache(None)
def rainm(n, m):
    z = np.load(f"{HERE}/data/rain.npz"); a = np.log1p(z["mm"][m].astype(f) / 20); la, lo = grid(n); q = 8; a = np.concatenate([a[:, -3:], a, a[:, :3]], 1); b = cv2.GaussianBlur(cv2.resize(a, None, fx=q, fy=q, interpolation=cv2.INTER_CUBIC), (0, 0), q * .45)
    return cv2.remap(b, ((((lo % 360) - 1.25) / 2.5 + 3.5) * q - .5).astype(f), (((88.75 - la) / 2.5 + .5) * q - .5).astype(f), cv2.INTER_LINEAR)
def rain(n, m): i = int(min(max(m, 0), 6.999)); k = m - i; return np.expm1(rainm(n, i) * f(1 - k) + rainm(n, i + 1) * f(k)) * 20          # mm a month, sliding from one month into the next
RL = [22, 40, 60, 85, 115, 150, 200]; RC = [(0, 0, 0), (34, 74, 176), (38, 104, 214), (44, 140, 238), (62, 176, 250), (112, 206, 255), (168, 228, 255), (222, 244, 255)]; RA = [0, .42, .55, .64, .72, .78, .84, .88]
def steps(v, lv, soft=.10):
    """Which band each value is in, with an edge a pixel or two wide instead of a hard one."""
    gy, gx = np.gradient(v); g = np.hypot(gx, gy) + 1e-3; o = np.zeros_like(v)
    for L in lv: o += np.clip((v - L) / g / 1.6 + .5, 0, 1)
    return o
def look(o, tab): t = np.array(tab, f); i = np.clip(o, 0, len(t) - 1.001); j = i.astype(int); k = (i - j)[..., None] if t.ndim > 1 else i - j; return t[j] * (1 - k) + t[j + 1] * k
@lru_cache(None)
def drops(): return np.random.default_rng(3).random((900, 4))
def drizzle(p, v, t, a, e):
    lay = np.zeros((P, W), np.uint8)
    for x, y, s, q in drops():
        u = (q + t * (.9 + .5 * s)) % 1; X, Y = x * W, (y * P + 60 * u) % P; m = v[int(Y), int(min(X, W - 1))]
        if m > 45: b = min((m - 45) / 90, 1) * math.sin(math.pi * u); cv2.line(lay, (int(X * 16), int(Y * 16)), (int((X - 5) * 16), int((Y + 17) * 16)), int(210 * b), 2, cv2.LINE_AA, 4)
    p += lay.astype(f)[..., None] / 255 * A(190, 220, 255) * .55 * a * e
def rainlay(p, n, m, t, a, d=1.):
    if a <= .01: return
    v = rain(n, m); o = steps(v, RL); k = look(o, RA)[..., None].astype(f) * a * edge(n); p *= 1 - k; p += look(o, RC).astype(f) * k; drizzle(p, v, t, a * d, edge(n))
@lru_cache(None)
def iso(n):
    v = fld(n, "msl"); gy, gx = np.gradient(v); g = np.hypot(gx, gy) + 1e-4; o = np.zeros_like(v)
    for L in np.arange(1004, 1030, 2.): o = np.maximum(o, np.exp(-(((v - L) / g) / (1.9 if L % 4 else 2.4)) ** 2) * (.8 if L % 4 else 1))
    o = o * edge(n)[..., 0]; return o[..., None].astype(f), cv2.GaussianBlur(o, (0, 0), 7)[..., None].astype(f), cv2.GaussianBlur(np.clip((v - 1017) / 8, 0, 1), (0, 0), 12)[..., None].astype(f)
@lru_cache(None)
def high(n): v = fld(n, "msl").copy(); X, Y = np.meshgrid(np.arange(W), np.arange(P)); v[(X < 90) | (X > 700) | (Y < 60) | (Y > P - 60)] = 0; y, x = np.unravel_index(v.argmax(), v.shape); return x, y, v[y, x]
def isobars(p, n, a, t):
    if a <= .01: return
    l, g, h = iso(n); p += h * A(255, 148, 74) * .30 * a * (1 + .08 * math.sin(t * 2.4)); p += g * A(255, 176, 96) * .45 * a; k = l * a * .92; p *= 1 - k; p += k * A(255, 236, 206)
@lru_cache(None)
def tracks(n, N=620, K=84):
    """Paths along the real average August wind."""
    U, V = fld(n, "u"), fld(n, "v"); r = np.random.default_rng(12).random((N, 5)); xy_ = np.stack([r[:, 0] * W * 1.2 - W * .1, r[:, 1] * P * 1.3 - P * .15], 1); T = [xy_.copy()]
    for _ in range(K): j, i = np.clip(xy_[:, 0], 0, W - 1).astype(int), np.clip(xy_[:, 1], 0, P - 1).astype(int); u, v = U[i, j], V[i, j]; s = np.hypot(u, v) + .6; xy_ = xy_ + np.stack([u / s, -v / s], 1) * 7 * np.clip(s / 5, .55, 1.25)[:, None]; T.append(xy_.copy())
    return np.stack(T, 1), r
def silk(p, n, t, a, wet=None, L=36):
    """Long tapering threads that slide along the wind. wet: a rain field; a thread is blue while it is in the rain."""
    if a <= .01: return
    T, r = tracks(n); K = T.shape[1] - 1; lay = np.zeros((P * 2, W * 2, 3), np.uint8); lm = land(n)
    for q, g in zip(T, r):
        u = (g[2] + t * (.20 + .10 * g[3])) % 1; h = u * (K + L); life = math.sin(math.pi * u) ** .5; j0, j1 = max(int(h - L), 0), min(int(h), K)
        for j in range(j0, j1):
            k = ((j - (h - L)) / L); k = max(k, 0) ** 1.6 * life; x, y = q[j]
            if k < .04 or not (0 <= x < W and 0 <= y < P): continue
            c = (232, 238, 255) if wet is None or wet[int(y), int(x)] < 38 else (84, 184, 255); k *= 1 - .45 * lm[int(y), int(x)]
            cv2.line(lay, tuple(int(v * 32) for v in q[j]), tuple(int(v * 32) for v in q[j + 1]), tuple(int(v * k) for v in c), 2 + int(3 * g[4] * k), cv2.LINE_AA, 4)
    l = cv2.resize(lay, (W, P), interpolation=cv2.INTER_AREA).astype(f); l = (l * 1.25 + cv2.GaussianBlur(l, (0, 0), 5) * 1.3) * edge(n); p += l * a * (1 - p / 330).clip(.2, 1)
SB = list(range(12, 24)); SC = [(74, 60, 196), (52, 92, 226), (36, 128, 240), (30, 164, 240), (44, 196, 226), (84, 216, 196), (150, 226, 160), (214, 224, 124), (252, 206, 96), (255, 172, 78), (255, 134, 72), (250, 98, 76), (232, 70, 88)]
@lru_cache(None)
def coast(n): from scipy.ndimage import distance_transform_edt as D; return D(land(n) < .5).astype(f)
def sealay(p, n, u, a):
    """The August sea in one-degree bands. u 0: as warm by the coast as it is far out; 1: as it really is, cold beside the land."""
    if a <= .01: return
    v = fld(n, "sst"); w = np.maximum(v, 20.4 if n == "pc" else 18.4); k = np.clip(u * 1.7 - coast(n) / 640, 0, 1); k = k * k * (3 - 2 * k); m = ((1 - land(n)) * a * .74)[..., None].astype(f); c = look(steps(cv2.GaussianBlur(w + (v - w) * k, (0, 0), 3), SB), SC).astype(f); p *= 1 - m; p += c * m
def push(p, n, t, a):
    """Warm water sliding away from the shore."""
    if a <= .01: return
    lay = np.zeros((P, W), np.uint8)
    for i, la in enumerate((37.6, 38.6, 39.6, 40.6, 41.6) if n == "pc" else (35.4, 36.4, 37.4, 38.4, 39.4)):
        y = xy(n, la, VIEW[n][1])[1]; row = int(np.clip(y, 0, P - 1)); c = np.flatnonzero(land(n)[row] > .5); c = c[c > 400]
        if len(c) == 0: continue
        u = (t * .55 + i * .23) % 1; x = c[0] - 40 - 190 * u; cv2.arrowedLine(lay, (int(x * 16), int(y * 16)), (int((x - 110) * 16), int((y + 12) * 16)), int(255 * math.sin(math.pi * u)), 10, cv2.LINE_AA, 4, .34)
    m = lay.astype(f)[..., None] / 255 * a; h = cv2.GaussianBlur(m, (0, 0), 9)[..., None] * .8; p *= 1 - h; p += h * A(120, 30, 20); p *= 1 - m; p += m * A(255, 236, 214)
def stack(a, b):
    im = np.concatenate([a, b], 0); im[P - 3:P + 3] = A(10, 9, 24); Y = np.arange(P * 2, dtype=f)[:, None, None]; return im * (1 - .66 * np.exp(-((Y - 290) / 210) ** 2)) * (1 - .55 * np.exp(-((Y - 1520) / 150) ** 2))
def city(im, n, i, a=1., size=44): x, y = xy(n, *SPOT[n[0]]); F.pin(im, (x, y + i * P), NAME[n[0]], "r" if n == "cw" else "l", COL[n[0]], a, 0, size)
def rains(t):
    """January to July in one shot, then August's high pressure moves in."""
    M, w = F.M, F.word; HI = F.HI; ww = w("winters"); ju = w("july"); hd = w("hardly", M["match"]) - .1; m = 6 * F.ez(t, ww + .25, ju + .1) ; hp = w("high", M["match"]) - .15; m += F.ez(t, hp - .3, hp + .6); sw = w("steers") - .2; pa = F.ez(t, hp, hp + 1.); L = []
    for n in ("pw", "cw"):
        p = base(n).copy(); rainlay(p, n, m, t, .9 * F.ez(t, F.CL, F.CL + .6)); isobars(p, n, pa, t); silk(p, n, t, .95 * F.ez(t, hp + .3, hp + 1.2), rain(n, 7) if pa > 0 else None); L.append(p)
    im = stack(*L); q = 1 - F.ez(t, hp - .3, hp); mi = int(min(m + .5, 6)); 
    for i, n in enumerate(("pw", "cw")):
        city(im, n, i, 1, 40); v = F.RAIN["Lisbon" if i == 0 else "SF"]; j = min(int(m), 5); k = min(m - j, 1); mm = v[j] * (1 - k) + v[j + 1] * k; x, y = (235, 640) if i == 0 else (235, 1190)
        F.text(im, (x, y), f"{mm:.0f} mm" if mm >= 2.95 or i == 0 else f"{mm:.1f} mm", 104, F.PAPER, q * F.ez(t, F.CL + .3, F.CL + .7), face=F.T, sh=1.); F.text(im, (x, y + 74), f"{mm / 25.4:.1f} in" if mm > 2 else f"{mm / 25.4:.2f} in", 40, F.COLD, q * F.ez(t, F.CL + .3, F.CL + .7), sh=1.)
        if pa > .01: x, y, _ = high(n); y += i * P; F.text(im, (x, y - 14), "H", int(170 * (.8 + .2 * pa) + 5 * math.sin(t * 2.6)), (255, 186, 110), pa, face=F.T, sh=1.); F.text(im, (x, y + 84), "High pressure", 36, F.PAPER, pa, sh=1.)
    F.title(im, (("Even the weather", F.PAPER), ("matches.", F.GOLD)), F.win(t, F.CL + .1, w("wet") - .1, .25, .15), 250, 112, 114); F.title(im, ((f"Rain in {MON[mi]}", F.COLD if mi < 5 else F.GOLD),), F.win(t, w("wet") - .1, hp + .02, .2, .2), 290, 116)
    F.title(im, (("Summer high pressure", F.PAPER),), F.win(t, hp, F.WN + .1, .25, .2), 246, 104); F.title(im, (("steers the rain away.", F.GOLD),), F.win(t, sw, F.WN + .1, .25, .2), 356, 104); return im
def seas(t, temps=False):
    """Closer in: the wind runs down both coasts, the warm water leaves and the cold comes up."""
    M, w = F.M, F.word; WN = F.WN; pu = w("pushes") - .1; CO = w("cold", M["wind"]) - .1; u = 1 if temps else F.ez(t, CO - .1, CO + 2.); L = []
    for n in ("pc", "cc"): p = base(n).copy(); sealay(p, n, u, 1 if temps else F.ez(t, WN + .2, WN + 1.)); push(p, n, t, 0 if temps else F.win(t, pu, CO + 1., .3, .6)); silk(p, n, t, .55 if temps else .95 * F.ez(t, WN + .1, WN + .7)); L.append(p)
    im = stack(*L)
    for i, n in enumerate(("pc", "cc")):
        city(im, n, i, 1, 42)
        if temps: c, fh = (("19\u00b0C", "66\u00b0F"), ("14\u00b0C", "58\u00b0F"))[i]; x, y = 235, (650, 1190)[i]; F.text(im, (x, y), c, 150, F.PAPER, 1, face=F.T, sh=1.); F.text(im, (x, y + 100), fh, 56, F.PAPER, 1, sh=1.)
    if temps: c0 = F.CUTS[4]; k = w("colder") - .1; F.title(im, (("The sea in August", F.PAPER),), F.ez(t, c0 + .1, c0 + .3), 250, 108); F.title(im, (("Colder still.", F.COLD),), F.ez(t, k, k + .2), 364, 108); return im
    F.title(im, (("A wind down the coasts", F.PAPER),), F.win(t, WN + .1, pu, .2, .15), 300, 108); F.title(im, (("Warm water out.", F.ORANGE),), F.win(t, pu, F.CUTS[3], .2, .15), 246, 108); F.title(im, (("Cold water up.", F.COLD),), F.win(t, CO, F.CUTS[3], .2, .15), 358, 108); return im
