"""cloud.py: the real storm of 3 October 2026, by night. Cloud tops from GOES-19 infrared (a picture every ten minutes, carried along the cloud's own motion), lit from inside
by the lightning GOES-19 mapped, every pixel of every flash at its own time and place. NOAA, public domain.
    sheet(h, flashes) -> function(x, y) for land.render   |   py cloud.py pack"""
import glob, os, sys
from functools import lru_cache
import cv2, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); f32 = np.float32; BOX, Q0, Q = (6.2, 13.2, -75.2, -67.8), 60, 150; A = lambda *c: np.array(c, f32)
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def pack():
    e = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{D}/ev/*.npy"))]); ids, n = np.unique(e[:, 4], return_inverse=True); b = np.floor(e[:, 0] * 100).astype(np.int64); la, lo = np.round((e[:, 1] - 7) * 50).astype(np.int64), np.round((e[:, 2] + 74) * 50).astype(np.int64)
    u, j = np.unique(((n * 1 << 34) + 0) + ((b - b.min()) % (1 << 14) << 20) + (la << 10) + lo, return_inverse=True); E = np.bincount(j, e[:, 3]); f = np.zeros(len(u), np.int64); f[j] = np.arange(len(e)); o = np.argsort(e[f, 0]); f = f[o]
    np.savez_compressed(f"{D}/events.npz", t=(e[f, 0] * 100).astype(np.int32), la=(e[f, 1] * 1000).astype(np.int16), lo=((e[f, 2] + 72) * 1000).astype(np.int16), e=E[o].astype(np.float16), n=n[f].astype(np.int32))
    k = sorted(glob.glob(f"{D}/ir/*.npy")); np.savez_compressed(f"{D}/ir.npz", k=np.array([int(os.path.basename(p)[:3]) for p in k]), T=np.stack([np.clip(np.load(p) * 2 + 180, 0, 255) for p in k]).astype(np.uint8)); print(len(e), "->", len(f), len(k), [os.path.getsize(f"{D}/{x}.npz") >> 20 for x in ("events", "ir")])
@lru_cache(None)
def irs(): z = np.load(f"{D}/ir.npz"); return (z["k"] * 10 - 60) / 60 + .09, z["T"]
@lru_cache(12)
def pic(i): a = (irs()[1][i].astype(f32) - 180) / 2; return cv2.GaussianBlur(cv2.resize(a, None, fx=Q / Q0, fy=Q / Q0, interpolation=cv2.INTER_CUBIC), (0, 0), 1.0)
@lru_cache(12)
def flow(i):
    g = [np.clip((25 - pic(k)) / 105 * 255, 0, 255).astype(np.uint8) for k in (i, i + 1)]; o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); o.setFinestScale(1); return [cv2.GaussianBlur(o.calc(a, b, None), (0, 0), 7) for a, b in (g, g[::-1])]
@lru_cache(4)
def temp(h):
    H = irs()[0]; i = int(np.clip(np.searchsorted(H, h, "right") - 1, 0, len(H) - 2)); u = float(np.clip((h - H[i]) / (H[i + 1] - H[i]), 0, 1)); fa, fb = flow(i); y, x = np.mgrid[0:fa.shape[0], 0:fa.shape[1]].astype(f32); w = lambda I, f, s: cv2.remap(I, x - f[..., 0] * s, y - f[..., 1] * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); v = u * u * (3 - 2 * u); return w(pic(i), fa, u) * (1 - v) + w(pic(i + 1), fb, 1 - u) * v
@lru_cache(None)
def ev(): z = np.load(f"{D}/events.npz"); return z["t"] / 100., z["la"] / 1000., z["lo"] / 1000. - 72, z["e"].astype(f32), z["n"]
@lru_cache(None)
def flashes():
    """one row a flash: start, end, energy, lat, lon"""
    t, la, lo, e, n = ev(); m = n.max() + 1; E = np.maximum(np.bincount(n, e, m), 1e-6); s, z = np.full(m, 1e9), np.full(m, -1e9); np.minimum.at(s, n, t); np.maximum.at(z, n, t); return s, z, E, np.bincount(n, la * e, m) / E, np.bincount(n, lo * e, m) / E
@lru_cache(None)
def order(): n = ev()[4]; o = np.argsort(n, kind="stable"); return o, np.searchsorted(n[o], np.arange(n.max() + 2))
def splat(la, lo, w):
    h, wd = int((BOX[1] - BOX[0]) * 60), int((BOX[3] - BOX[2]) * 60); m = np.zeros((h, wd), f32); y, x = (BOX[1] - la) * 60 - .5, (lo - BOX[2]) * 60 - .5; ok = (x > 0) & (x < wd - 2) & (y > 0) & (y < h - 2); x, y, w = x[ok], y[ok], w[ok]; xi, yi = x.astype(int), y.astype(int); fx, fy = x - xi, y - yi
    for ox, oy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)): np.add.at(m, (yi + oy, xi + ox), w * k)
    return m
def decay(d, up=.016, dn=.10): return np.where(d < 0, 0, np.exp(-np.maximum(d, 0) / dn) * np.clip(d / up + .35, 0, 1))
def live(s, k=1.):
    """the storm at true speed: energy map s seconds after 00 GMT"""
    t, la, lo, e, _ = ev(); a, b = np.searchsorted(t, [s - .7, s + 1e-3]); return splat(la[a:b], lo[a:b], e[a:b] * decay(s - t[a:b]) * k)
def pick(t0, t1, hour, per=3.2, seed=2, near=(9.65, -71.65), wid=.9, emin=60, slow=1.35):
    """for the time lapse: a few whole flashes a second, each shown at close to true speed"""
    s, z, E, la, lo = flashes(); g = np.random.default_rng(seed); o = []; t = t0; used = set()
    while t < t1:
        h = hour(t) * 3600; k = np.where((np.abs(s - h) < 240) & (E > emin) & (z - s < 1.1))[0]; k = np.array([i for i in k if i not in used], int)
        if len(k): w = E[k] ** .8 * np.exp(-((la[k] - near[0]) ** 2 + (lo[k] - near[1]) ** 2) / (2 * wid ** 2)) + 1e-12; i = int(g.choice(k, p=w / w.sum())); used.add(i); o.append((t, i, slow))
        t += (.45 + .55 * g.exponential()) / per
    return o
def shown(t, H):
    """energy map for picked flashes at film time t"""
    T, la, lo, e, n = ev(); o, at = order(); s = flashes()[0]; m = 0
    for a, i, slow in H:
        if not 0 <= t - a < 2.4: continue
        j = o[at[i]:at[i + 1]]; d = (t - a) - (T[j] - s[i]) * slow; k = (d >= 0) & (d < .7); m = m + splat(la[j[k]], lo[j[k]], e[j[k]] * decay(d[k], dn=.12) / slow)
    return m
def murmur(h, w=.045):
    """the rest of the storm's flashes, smoothed into a faint glow"""
    s, z, E, la, lo = flashes(); k = np.exp(-((s / 3600 - h) / w) ** 2 / 2); j = k > .02; return splat(la[j], lo[j], E[j] ** .6 * k[j]) * .10
@lru_cache(1)
def fine(): return (np.load(f"{D}/vi_i5.npz")["T"].astype(f32) - 200) / 2, (4.9, 12.7, -75.6, -67.6), 300      # NOAA-21, 06:16 GMT, straight overhead: 375 m
def form(T, u, hi):
    """what the cloud looks like before any light falls on it: cover, relief, slopes"""
    bl = lambda a, s: cv2.GaussianBlur(a, (0, 0), s * u); T = cv2.GaussianBlur(T, (0, 0), .5) if hi else T; hh, ww = T.shape; c = np.clip((8 - T) / 92, 0, 1); al = sm(T, *((2, -34) if hi else (-6, -44))) * .95 + sm(T, 14, -14) * .05; rel = 0
    for s1, w, fl in (((.50, .52, .6), (1.3, .44, .8), (4.5, .30, 1.6)) if hi else ((2.0, .5, .9), (6, .5, 1.8))): d = bl(T, s1 * .45) - bl(T, s1 * 2.2); sd = np.sqrt(bl(d * d, s1 * 7)) + fl; rel = rel - w * np.clip(d / sd / 1.5, -1.3, 1.3)      # each scale evened out, so the flat tops show their grain too
    b1 = bl(T, .7 if hi else 2.2); gx, gy = cv2.Sobel(b1, cv2.CV_32F, 1, 0, scale=.125) * u, cv2.Sobel(b1, cv2.CV_32F, 0, 1, scale=.125) * u; hs = np.tanh((gx + gy * .8) / (3.0 if hi else 2.2)); base = np.maximum(.16 + .34 * c + .42 * np.maximum(hs, 0) * c - .16 * np.maximum(-hs, 0) + .22 * rel * (.3 + .7 * c), .02)
    yy, xx = np.arange(hh), np.arange(ww); e = np.minimum(np.minimum(yy, yy[::-1])[:, None], np.minimum(xx, xx[::-1])[None]); return [a.astype(f32) for a in (al * sm(e, 2 * u, 60 * u), rel, gx, gy, base)]
@lru_cache(1)
def fform(): return form(fine()[0], 2., True)
def sheet(h, light, amb=0, cover=.96, moon=1., gain=1., hi=False, grain=False):
    """land.render's cloud layer. hi: the sharp picture of 06:16 in place of the ten-minute ones"""
    T, B, q = fine() if hi else (temp(h), BOX, Q); hh, ww = T.shape; u = q / 150; al, rel, gx, gy, base = fform() if hi else form(T, u, False); al = al * cover; col = base[..., None] * A(.021, .040, .062) * moon
    def r(m, s):                                                          # the flash map is 60 pixels a degree on BOX
        m = cv2.GaussianBlur(np.asarray(m, f32), (0, 0), s); a = 60 / q; return cv2.warpAffine(m, np.array([[a, 0, (B[2] - BOX[2]) * 60 + a / 2 - .5], [0, a, (BOX[1] - B[1]) * 60 + a / 2 - .5]], f32), (ww, hh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
    lit = core = 0
    if not np.isscalar(light): lit = r(light, 2.6) * 14 + r(light, 7.0) * 26; core = r(light, 1.25) * 6
    if not np.isscalar(amb): lit = lit + r(amb, 5) * 18
    if not np.isscalar(lit):
        lit, core = np.maximum(lit, 0) * .012 * gain, np.maximum(core, 0) * .012 * gain; lx, ly = cv2.Sobel(lit, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(lit, cv2.CV_32F, 0, 1, scale=.125); n = np.sqrt(lx * lx + ly * ly) + 1e-3 / u; face = np.tanh((gx * lx + gy * ly) / n / 2.2)      # slopes facing the flash are brighter
        tex = np.clip(.60 + .62 * rel + .40 * face, .06, 2.0); x = lit * tex; x = x / (1 + .62 * x); k = core * np.clip(.65 + .7 * rel, .1, 1.6); k = k / (1 + .6 * k); g = np.clip(al * 1.15, .08, 1); col = col + (x[..., None] * A(.33, .49, .80) + (x * x)[..., None] * A(.36, .38, .35) + k[..., None] * A(.95, .98, 1.02)) * (g / np.maximum(al, .08))[..., None]
    col = (col * al[..., None]).astype(f32); al = al.astype(f32)
    import land as G
    def go(x, y): lon = G.LO0 + x / G.K; lat = np.degrees(np.arctan(np.sinh(np.radians(y / G.K + G.merc(G.LA0))))); X, Y = ((lon - B[2]) * q - .5).astype(f32), ((B[1] - lat) * q - .5).astype(f32); m = lambda a: np.maximum(cv2.remap(a, X, Y, cv2.INTER_LANCZOS4 if hi else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0), 0); o, a = m(col), np.minimum(m(al), .995); return (o * np.clip(1 + (.10 * G.noise(x * 2.1 + 3 * G.noise(x * .4, y * .4), y * 2.1) + .08 * G.noise(x * 5.3, y * 5.3 + 2 * G.noise(x * 1.1, y * 1.1)))[..., None] * a[..., None], .6, 1.5) if grain else o), a      # a little grain finer than the satellite's 375 m
    return go
if __name__ == "__main__": globals()[sys.argv[1]]()
