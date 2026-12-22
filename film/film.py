"""film.py: the second cut. Real photographs of the lake's lightning, real ground, one real night counted by satellite, no violet.
    py film.py --at SCALE t t t  -> ../out/t_*.jpg   |   py film.py --part i n  -> ../out/pNN.mp4"""
import math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
import storm as S, lights as L, land as G, photos as Q
HERE = os.path.dirname(os.path.abspath(__file__)); OUTD = os.path.join(HERE, "../out"); FPS, END = 30, 60.6; N = int(END * FPS); f32 = np.float32; sm = S.sm
CLOCK = [(14.98, -.55), (17.0, .7), (25.6, 6.6), (28.5, 7.1)]
def hour(t):
    if t < 14.98: return 2.75 + (t - 4.46) * .055
    x, y = zip(*CLOCK); return float(np.interp(t, x, y))
def e3(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)
def e5(u): u = min(max(u, 0), 1); return u * u * u * (u * (6 * u - 15) + 10)
# photographs: start, end, which, when the bolts strike (seconds into the shot), zoom from, to
SHOTS = [(0, 4.46, "strike", (-.10, 2.1), 1.00, 1.13), (9.90, 11.25, "spider", (.10,), 1.02, 1.09), (11.25, 12.60, "palms", (.10,), 1.09, 1.02), (12.60, 13.80, "claw", (.08,), 1.02, 1.09), (13.80, 14.98, "twin", (.08,), 1.08, 1.02),
         (46.50, 49.35, "sea", (.12, 1.55), 1.00, 1.08), (49.35, 52.45, "far", (.12, 1.65), 1.10, 1.02), (52.45, 56.35, "crown", (.15, 2.05), 1.01, 1.10), (56.35, 60.7, "branch", (.10, 1.75), 1.02, 1.12)]
CUTS = [4.46, 9.90, 11.25, 12.60, 13.80, 14.98, 28.45, 41.35, 46.5, 49.35, 52.45, 56.35]
def globe(t):
    u = (t - 4.46) / 5.44; k = e5((u - .02) / 1.02) * .93 + u * .07; d = math.exp(math.log(1.75) * (1 - k) + math.log(.115) * k); la, lo = 5 + 4.55 * min(k * 1.6, 1), -73 + 1.5 * min(k * 1.6, 1); h = hour(t); F = S.flashes(); r = .055; a, b = np.searchsorted(F[:, 0], [h - 1.0 * r, h]); dd = (h - F[a:b, 0]) / r
    far = np.concatenate([L.farlapse(h, .05, .045), np.stack([F[a:b, 1], F[a:b, 2], L.env(dd, .22) * L.st(F[a:b, 3]) * .30], 1)]); return S.render(S.look(la, lo, 0, 3 + 12 * k, d), h, t, L.lapse(t, hour, ()), far, SS=1.25, cities=.75, cl=.85 * (1 - .75 * sm(k, .6, 1)))
@lru_cache(None)
def heroes(): return L.heroes(16.4, 25.6, hour, 5.5, 4)
def night(t, sc=1.):
    """The basin from above through one real night: each real flash a cool white light, and a gold spark kept for every one."""
    c = G.cam(-6 + 1.2 * (t - 15), 14 - 1.0 * (t - 15), 372 - 5.0 * (t - 15), 0, 83.5, 42, .5); h = hour(t); q = 24; it = [(a, b, e * (1 - sm(t, 25.2, 26.4)), z, i) for a, b, e, z, i in L.lapse(t, hour, heroes())]; B = S.NEAR; hh, ww = int((B[1] - B[0]) * q), int((B[3] - B[2]) * q); m1, m2, m3 = (np.zeros((hh, ww), f32) for _ in range(3))
    for la, lo, a, z, i in it:
        if not (B[0] < la < B[1] and B[2] < lo < B[3]): continue
        y, x = int((B[1] - la) * q), int((lo - B[2]) * q); m2[y, x] += a * z / 18
        if i is not None: m1[y, x] += a
    lit = cv2.GaussianBlur(m1, (0, 0), 1.5) * 14 * .85 + cv2.GaussianBlur(m1, (0, 0), 4.2) * 110 * .30 + cv2.GaussianBlur(m2, (0, 0), 7.5) * 353 * .13; lit = lit / (1 + .35 * lit)
    def sheet(x, y):
        lon = G.LO0 + x / G.K; lat = np.degrees(np.arctan(np.sinh(np.radians(y / G.K + G.merc(G.LA0))))); f = lambda m: cv2.remap(m, ((lon - B[2]) / (B[3] - B[2]) * m.shape[1] - .5).astype(f32), ((B[1] - lat) / (B[1] - B[0]) * m.shape[0] - .5).astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        g = np.maximum(f(lit), 0); return (g[..., None] * np.array((.50, .72, 1.0), f32) * .42 + np.maximum(g - .7, 0)[..., None] * np.array((1.1, 1.05, 1.0), f32) * .8).astype(f32), np.zeros_like(g)
    im = G.render(c, night=1., sc=sc, t=t, sheet=sheet, lightk=.72 * (1 - .55 * sm(t, 24.6, 26.4))); la, lo, al = L.marks(t, hour, -1); P, R, U, F, f, cy = c; x, y = (lo - G.LO0) * G.K, (np.degrees(np.arcsinh(np.tan(np.radians(la)))) - G.merc(G.LA0)) * G.K; X, Y, Z = x - P[0], y - P[1], .3 - P[2]; z = X * F[0] + Y * F[1] + Z * F[2]; px, py = (G.W / 2 + f * (X * R[0] + Y * R[1] + Z * R[2]) / z) * sc, (cy - f * (X * U[0] + Y * U[1] + Z * U[2]) / z) * sc; hh, ww = im.shape[:2]; ok = (px > 1) & (px < ww - 2) & (py > 1) & (py < hh - 2); s = np.zeros((hh, ww), f32); xi, yi = px[ok].astype(int), py[ok].astype(int); fx, fy = px[ok] - xi, py[ok] - yi
    for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)): np.add.at(s, (yi + oy, xi + ox), w * al[ok])
    up = .55 + 1.3 * sm(t, 24.6, 26.4); p = cv2.GaussianBlur(s, (0, 0), .95 * max(sc, .6)) * 5.7; w = cv2.GaussianBlur(s, (0, 0), 9 * sc) * 60 * sc ** 0; im = im + up * ((1 - np.exp(-p * 1.2))[..., None] * np.array((1.25, 1.05, .74), f32) * .75 + (1 - np.exp(-w * .055))[..., None] * np.array((.62, .42, .18), f32) * .42); return G.finish(im, t, sc)
def basin(t, sc=1.):
    """Afternoon over the lake, then dusk, and the air draining off three sides of mountains."""
    u = (t - 28.45) / 12.9; k = .5 * u + .5 * e3(u); c = G.cam(14 - 8 * k, 232 - 74 * k, 205 - 28 * k, 184 - 2.5 * k, 43 + 7 * k); n = e3((t - 32.6) / 2.6); w = G.wind(e3((t - 34.3) / 1.6), t - 33.0) if t > 34.3 else None; return G.finish(G.render(c, night=n * .96, sc=sc, t=t, wind=w), t, sc)
def raw(t, sc=1.):
    if 4.46 <= t < 9.90: im = globe(t)
    elif 14.98 <= t < 28.45: im = night(t, sc)
    elif 28.45 <= t < 41.35: im = basin(t, sc)
    elif 41.35 <= t < 46.5: im = Q.above(t - 41.35, 5.15)
    else:
        a, b, k, hits, z0, z1 = next(s for s in SHOTS if s[0] <= t < s[1]); im = Q.photo(k, t - a, b - a, hits, z0, z1, long=1.35 if b - a > 2 else .9)
    return im if im.shape[0] == int(1920 * sc) else cv2.resize(im, (int(1080 * sc), int(1920 * sc)), interpolation=cv2.INTER_AREA)
def job(a): cv2.setNumThreads(1); return raw(*a)
if __name__ == "__main__":
    a = sys.argv[1:]; os.makedirs(OUTD, exist_ok=True)
    if a[0] == "--at":
        for t in map(float, a[2:]): cv2.imwrite(f"{OUTD}/t_{t:05.2f}.jpg", raw(t, float(a[1]))[..., ::-1], [1, 93]); print(t, flush=True)
    if a[0] == "--part":
        import imageio_ffmpeg; from multiprocessing import Pool
        i, n = int(a[1]), int(a[2]); fr = list(range(i, N, n)); [getattr(G, k)() for k in ("dem", "water", "base", "lights", "lightb", "demw", "shw", "threads")]; G.shade(245, 24); G.shade(120, 38); os.makedirs(f"{OUTD}/f", exist_ok=True)
        with Pool(min(3, os.cpu_count()), maxtasksperchild=40) as P:
            for f, im in zip(fr, P.imap(job, [(f / FPS, 1.) for f in fr])): cv2.imwrite(f"{OUTD}/f/{f:05d}.jpg", im[..., ::-1], [1, 96]); (f // n % 10 == 0) and print(f, flush=True)
