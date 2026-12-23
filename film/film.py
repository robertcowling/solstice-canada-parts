"""film.py: the second cut. Real photographs of the lake's lightning, real ground, one real night counted by satellite, no violet.
    py film.py --at SCALE t t t  -> ../out/t_*.jpg   |   py film.py --part i n  -> ../out/pNN.mp4"""
import math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
import storm as S, lights as L, land as G, planet as E, sat as V, cloud as C
HERE = os.path.dirname(os.path.abspath(__file__)); OUTD = os.path.join(HERE, "../out"); FPS, END = 30, 60.6; N = int(END * FPS); f32 = np.float32; sm = S.sm
CLOCK = [(14.98, 1.0), (17.0, 1.95), (25.6, 6.6), (28.5, 7.1)]
def hour(t):
    if t < 14.98: return 6.26 + t * .002
    if t > 46: return 6.268 + (t - 46.5) * .003
    x, y = zip(*CLOCK); return float(np.interp(t, x, y))
def e3(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)
def e5(u): u = min(max(u, 0), 1); return u * u * u * (u * (6 * u - 15) + 10)
CUTS = [11.30, 14.98, 28.45, 41.35, 46.5, 54.6]
FAR, NEAR = 3.7, .082
def fall(t):
    """0 to 11.3 s: one unbroken fall from deep space to the lake. Returns height in Earth radii, how far down (0 to 1)"""
    u = min(max(t / 11.1, 0), 1); k = .58 * u + .42 * e3(u); return math.exp(math.log(FAR) * (1 - k) + math.log(NEAR) * k), k
def rise(t):
    """54.6 to 60.6 s: back up again to the whole Earth"""
    u = min(max((t - 54.6) / 6.0, 0), 1); k = .22 * u + .78 * e3(u); k = 1 - k; return math.exp(math.log(3.0) * (1 - k) + math.log(NEAR) * k), k
def path(t): return fall(t) if t < 30 else rise(t)
def globecam(t): d, k = path(t); m = e3(k / .62); s = 1 if t < 30 else .9; return E.look(9.6 + 1.5 * (1 - m), -71.5 - 21 * s * (1 - m), d, roll=9 * s * (1 - m), cy=1010 - 10 * m)
def landcam(t): d, k = path(t); x, y = G.km(9.6, -71.5); return G.cam(x, y - 2, d * 6371 * .847, 0, 89.8, 42, .5208)
def globe(t, sc=1.):
    d, k = path(t); h = hour(t); g = float(sm(-math.log(d), -math.log(.205), -math.log(.130))); im = 0
    if g < 1: im = G.finish(E.render(globecam(t), 2.66 + t * .055 if t < 30 else 3.1 + (t - 54.6) * .02, t, sc, cl=.75), t, sc).astype(f32) * (1 - g)
    if g > 0: im = im + storm(landcam(t), t, h, C.shown(t, zpick(t > 30)), sc, .72, C.murmur(h, .06), gain=1.35, moon=1.7, hi=True).astype(f32) * g
    return np.clip(im, 0, 255).astype(np.uint8)
@lru_cache(None)
def zpick(b): return C.pick(46.4, 57.6, hour, 3.0, 9, (9.7, -72.05), .5) if b else C.pick(7.2, 11.3, hour, 3.0, 3, (9.7, -72.05), .5)
def basemap(c, t, sc, it, lk=.72, marks=None, up=1., sheet_=None):
    q = 24; B = S.NEAR; hh, ww = int((B[1] - B[0]) * q), int((B[3] - B[2]) * q); m1, m2 = np.zeros((hh, ww), f32), np.zeros((hh, ww), f32)
    for la, lo, a, z, i in it:
        if not (B[0] < la < B[1] and B[2] < lo < B[3]): continue
        y, x = int((B[1] - la) * q), int((lo - B[2]) * q); m2[y, x] += a * z / 18
        if i is not None: m1[y, x] += a
    lit = cv2.GaussianBlur(m1, (0, 0), 1.4) * 12.3 * .9 + cv2.GaussianBlur(m1, (0, 0), 3.6) * 81 * .22 + cv2.GaussianBlur(m2, (0, 0), 5.5) * 190 * .035; lit = lit / (1 + .35 * lit)
    def sheet(x, y):
        lon = G.LO0 + x / G.K; lat = np.degrees(np.arctan(np.sinh(np.radians(y / G.K + G.merc(G.LA0))))); g = np.maximum(cv2.remap(lit, ((lon - B[2]) * q - .5).astype(f32), ((B[1] - lat) * q - .5).astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0), 0); return (g[..., None] * np.array((.50, .72, 1.0), f32) * .42 + np.maximum(g - .6, 0)[..., None] * np.array((1.1, 1.05, 1.0), f32) * .9).astype(f32), np.zeros_like(g)
    im = G.render(c, night=1., sc=sc, t=t, sheet=sheet_ or sheet, lightk=lk)
    if marks is not None:
        la, lo, al = marks; P, R, U, F, f, cy = c; x, y = (lo - G.LO0) * G.K, (np.degrees(np.arcsinh(np.tan(np.radians(la)))) - G.merc(G.LA0)) * G.K; X, Y = x - P[0], y - P[1]; Z = .3 - P[2] - (X * X + Y * Y) / (2 * G.RE); al = al * (1 - sm(np.hypot(X, Y), 430, 560)); z = X * F[0] + Y * F[1] + Z * F[2]; px, py = (G.W / 2 + f * (X * R[0] + Y * R[1] + Z * R[2]) / z) * sc, (cy - f * (X * U[0] + Y * U[1] + Z * U[2]) / z) * sc; hh, ww = im.shape[:2]; ok = (px > 1) & (px < ww - 2) & (py > 1) & (py < hh - 2); s = np.zeros((hh, ww), f32); xi, yi = px[ok].astype(int), py[ok].astype(int); fx, fy = px[ok] - xi, py[ok] - yi
        for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)): np.add.at(s, (yi + oy, xi + ox), w * al[ok])
        p = cv2.GaussianBlur(s, (0, 0), .95 * max(sc, .6)) * 5.7; w = cv2.GaussianBlur(s, (0, 0), 9 * sc) * 60; im = im + up * ((1 - np.exp(-p * 1.2))[..., None] * np.array((1.25, 1.02, .66), f32) * .75 + (1 - np.exp(-w * .055))[..., None] * np.array((.62, .40, .15), f32) * .45)
    return G.finish(im, t, sc)
def storm(c, t, h, light, sc=1., lk=.72, amb=0, marks=None, up=1., cover=.96, moon=1., gain=1., hi=False, grain=False):
    """the ground at night under the real storm, lit from inside by its real flashes"""
    return basemap(c, t, sc, [], lk, marks, up, C.sheet(h, light, amb, cover, moon, gain, hi, grain))
T0 = 22636.9                                                             # 2:17am, a minute after NOAA-21 took the sharp picture
def close(t, sc=1.):
    """11.3 to 14.98 s: right over the storm at true speed"""
    u = (t - 11.3) / 3.68; k = .6 * u + .4 * e3(u); c = G.cam(-71 + 8 * k, -52 + 8 * k, 196 - 18 * k, 10 - 5 * k, 77, 42, .5); s = T0 + (t - 11.3); return storm(c, t, s / 3600, C.live(s), sc, .8, C.murmur(s / 3600) * .5, gain=1.0, hi=True, grain=True)
@lru_cache(None)
def npick(): return C.pick(15.6, 25.7, hour)
def night(t, sc=1.):
    """The basin from above through one real night: the storm grows over the lake, lit from inside, and a gold spark is kept for every flash."""
    c = G.cam(-6 + 1.2 * (t - 15), -40 - .8 * (t - 15), 360 - 5.0 * (t - 15), 0, 83.5, 42, .5); h = hour(t); q = sm(t, 24.6, 26.4); return storm(c, t, h, C.shown(t, npick()), sc, .85 - .3 * q, C.murmur(h, .06) * (1 - q), L.marks(t, hour, -1), .24 + 1.54 * q, cover=.95 - .4 * q, gain=1.4)
def basincam(t): u = (t - 28.45) / 12.9; k = .5 * u + .5 * e3(u); return G.cam(14 - 8 * k, 176 - 34 * k, 232 - 46 * k, 184 - 2.5 * k, 55 - 1.5 * k)
SUNS = [(91, 14), (94, 34), (100, 58), (180, 80), (260, 58), (266, 34), (268, 16)]                          # bearing and height through a September day at the lake
def lakehour(t): return 11.0 + 10.9 * min(max((t - 28.45) / 5.0, 0), 1)                              # 7am to nearly 6pm (GMT less four)
def basin(t, sc=1.):
    """One clear day over the lake, the water coloured by its measured temperature; then dusk, and the air draining off three sides of mountains towards it."""
    c = basincam(t); p = min(max((t - 28.45) / 5.0, 0), 1) * (len(SUNS) - 1); i = min(int(p), len(SUNS) - 2); k = p - i; a, b = SUNS[i], SUNS[i + 1]; sun = (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k); n = e3((t - 33.1) / 2.4); w = G.wind(e3((t - 34.6) / 1.6), t - 33.3) if t > 34.6 else None
    return G.finish(G.render(c, sun, night=n * .96, sc=sc, t=t, wind=w, haze=.42 + .2 * n, mix=(a, b, k), lake=(G.lakemap(lakehour(t)), 1.), ember=.22 - .06 * e3((t - 36) / 4), landk=.62), t, sc, expo=1 - .22 * (1 - n))
def out(t, sc=1.):
    """Night, gliding away north over the lit coast and out to sea, the storm still flashing behind."""
    u = (t - 46.5) / 8.1; k = .7 * u + .3 * e3(u); c = G.cam(6 + 30 * k, 128 + 128 * k, 176 - 22 * k, 199 + 2 * k, 52 - 18 * k); h = hour(t); return storm(c, t, h, C.shown(t, zpick(True)), sc, .85, C.murmur(h, .06), gain=1.5, hi=True)
def raw(t, sc=1.):
    if t < 11.30 or t >= 54.6: im = globe(t, sc)
    elif t < 14.98: im = close(t, sc)
    elif 46.5 <= t < 54.6: im = out(t, sc)
    elif 14.98 <= t < 28.45: im = night(t, sc)
    elif 28.45 <= t < 41.35: im = basin(t, sc)
    elif 41.35 <= t < 46.5: u = (t - 41.35) / 5.15; h = 19.05 + 2.95 * u; im = V.frame(h, 9.70 + .12 * u, -71.45 + .12 * u, 3.8 - .70 * e3(u), tw=V.tw(h))
    return im if im.shape[0] == int(1920 * sc) else cv2.resize(im, (int(1080 * sc), int(1920 * sc)), interpolation=cv2.INTER_AREA)
def job(a): return raw(*a)
if __name__ == "__main__":
    a = sys.argv[1:]; os.makedirs(OUTD, exist_ok=True)
    if a[0] == "--at":
        for t in map(float, a[2:]): cv2.imwrite(f"{OUTD}/t_{t:05.2f}.jpg", raw(t, float(a[1]))[..., ::-1], [1, 93]); print(t, flush=True)
    if a[0] == "--part":
        cv2.setNumThreads(1)      # before any drawing: a fork after OpenCV has started its own threads hangs for ever
        import imageio_ffmpeg; from multiprocessing import Pool
        i, n = int(a[1]), int(a[2]); cost = np.cumsum([18 if t < 11.3 or t >= 54.6 else 14 if t < 28.45 else 18 if t < 41.35 else 4 if t < 46.5 else 16 for t in (f / FPS for f in range(N))]); part = np.minimum((cost - 1) * n // cost[-1], n - 1); fr = [int(f) for f in np.flatnonzero(part == i)]; ts = [f / FPS for f in fr]
        if any(t < 41.35 or t >= 46.5 for t in ts): [getattr(G, k)() for k in ("dem", "water", "base", "lights", "lightb", "demw", "shw", "seaw", "colour", "wide")]; [G.shade(*s) for s in SUNS]; G.shade(120, 38); G.shade(245, 24)
        if any(34.3 < t < 41.35 for t in ts): G.threads()
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "13", "-pix_fmt", "yuv420p", f"{OUTD}/p{i:02d}.mp4"], stdin=subprocess.PIPE)
        with Pool(min(3, os.cpu_count())) as P:
            it = P.imap(job, [(t, 1.) for t in ts])
            for k in range(len(ts)): im = it.next(timeout=300); p.stdin.write(im.tobytes()); (k % 10 == 0) and print(k, len(fr), flush=True)
        p.stdin.close(); assert p.wait() == 0
