"""film.py: the second cut. Real photographs of the lake's lightning, real ground, one real night counted by satellite, no violet.
    py film.py --at SCALE t t t  -> ../out/t_*.jpg   |   py film.py --part i n  -> ../out/pNN.mp4"""
import math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
import storm as S, lights as L, land as G, photos as Q, planet as E, sat as V
HERE = os.path.dirname(os.path.abspath(__file__)); OUTD = os.path.join(HERE, "../out"); FPS, END = 30, 60.6; N = int(END * FPS); f32 = np.float32; sm = S.sm
CLOCK = [(14.98, -.55), (17.0, .7), (25.6, 6.6), (28.5, 7.1)]
def hour(t):
    if t < 14.98: return 2.62 + t * .055
    if t > 46: return 3.0 + (t - 46) * .028
    x, y = zip(*CLOCK); return float(np.interp(t, x, y))
def e3(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)
def e5(u): u = min(max(u, 0), 1); return u * u * u * (u * (6 * u - 15) + 10)
# photographs: start, end, which, when the bolts strike (seconds into the shot), zoom from, to
SHOTS = [(11.30, 12.55, "palms", (.08,), 1.00, 1.07), (12.55, 13.80, "spider", (.08,), 1.08, 1.01), (13.80, 14.98, "twin", (.08,), 1.01, 1.08), (51.00, 52.45, "sea", (.10,), 1.00, 1.06), (52.45, 54.60, "crown", (.12,), 1.01, 1.08)]
CUTS = [11.30, 12.55, 13.80, 14.98, 28.45, 41.35, 46.5, 51.0, 52.45, 54.6]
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
    d, k = path(t); h = hour(t); g = float(sm(-math.log(d), -math.log(.185), -math.log(.135))); im = 0
    if g < 1: im = G.finish(E.render(globecam(t), h, t, sc, cl=float(sm(math.log(d), math.log(.20), math.log(.62)))), t, sc).astype(f32) * (1 - g)
    if g > 0: im = im + basemap(landcam(t), t, sc, [(p, q, float(e), z, i) for p, q, e, z, i in L.lapse(t, hour, zheroes(t > 30))], lk=.72).astype(f32) * g
    return np.clip(im, 0, 255).astype(np.uint8)
@lru_cache(None)
def zheroes(b): return L.heroes(54.4, 57.5, hour, 5, 7) if b else L.heroes(7.5, 11.4, hour, 5, 3)
@lru_cache(None)
def heroes(): return L.heroes(16.4, 25.6, hour, 5.5, 4)
def basemap(c, t, sc, it, lk=.72, marks=None, up=1.):
    q = 24; B = S.NEAR; hh, ww = int((B[1] - B[0]) * q), int((B[3] - B[2]) * q); m1, m2 = np.zeros((hh, ww), f32), np.zeros((hh, ww), f32)
    for la, lo, a, z, i in it:
        if not (B[0] < la < B[1] and B[2] < lo < B[3]): continue
        y, x = int((B[1] - la) * q), int((lo - B[2]) * q); m2[y, x] += a * z / 18
        if i is not None: m1[y, x] += a
    lit = cv2.GaussianBlur(m1, (0, 0), 1.4) * 12.3 * .9 + cv2.GaussianBlur(m1, (0, 0), 3.6) * 81 * .22 + cv2.GaussianBlur(m2, (0, 0), 5.5) * 190 * .035; lit = lit / (1 + .35 * lit)
    def sheet(x, y):
        lon = G.LO0 + x / G.K; lat = np.degrees(np.arctan(np.sinh(np.radians(y / G.K + G.merc(G.LA0))))); g = np.maximum(cv2.remap(lit, ((lon - B[2]) * q - .5).astype(f32), ((B[1] - lat) * q - .5).astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0), 0); return (g[..., None] * np.array((.50, .72, 1.0), f32) * .42 + np.maximum(g - .6, 0)[..., None] * np.array((1.1, 1.05, 1.0), f32) * .9).astype(f32), np.zeros_like(g)
    im = G.render(c, night=1., sc=sc, t=t, sheet=sheet, lightk=lk)
    if marks is not None:
        la, lo, al = marks; P, R, U, F, f, cy = c; x, y = (lo - G.LO0) * G.K, (np.degrees(np.arcsinh(np.tan(np.radians(la)))) - G.merc(G.LA0)) * G.K; X, Y = x - P[0], y - P[1]; Z = .3 - P[2] - (X * X + Y * Y) / (2 * G.RE); al = al * (1 - sm(np.hypot(X, Y), 430, 560)); z = X * F[0] + Y * F[1] + Z * F[2]; px, py = (G.W / 2 + f * (X * R[0] + Y * R[1] + Z * R[2]) / z) * sc, (cy - f * (X * U[0] + Y * U[1] + Z * U[2]) / z) * sc; hh, ww = im.shape[:2]; ok = (px > 1) & (px < ww - 2) & (py > 1) & (py < hh - 2); s = np.zeros((hh, ww), f32); xi, yi = px[ok].astype(int), py[ok].astype(int); fx, fy = px[ok] - xi, py[ok] - yi
        for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)): np.add.at(s, (yi + oy, xi + ox), w * al[ok])
        p = cv2.GaussianBlur(s, (0, 0), .95 * max(sc, .6)) * 5.7; w = cv2.GaussianBlur(s, (0, 0), 9 * sc) * 60; im = im + up * ((1 - np.exp(-p * 1.2))[..., None] * np.array((1.25, 1.02, .66), f32) * .75 + (1 - np.exp(-w * .055))[..., None] * np.array((.62, .40, .15), f32) * .45)
    return G.finish(im, t, sc)
def night(t, sc=1.):
    """The basin from above through one real night: each real flash a soft cool light, and a gold spark kept for every one."""
    c = G.cam(-6 + 1.2 * (t - 15), 14 - 1.0 * (t - 15), 372 - 5.0 * (t - 15), 0, 83.5, 42, .5); it = [(a, b, e * (1 - sm(t, 25.2, 26.4)), z, i) for a, b, e, z, i in L.lapse(t, hour, heroes())]; return basemap(c, t, sc, it, .72 * (1 - .55 * sm(t, 24.6, 26.4)), L.marks(t, hour, -1), .62 + 1.25 * sm(t, 24.6, 26.4))
def basincam(t): u = (t - 28.45) / 12.9; k = .5 * u + .5 * e3(u); return G.cam(14 - 8 * k, 176 - 34 * k, 232 - 46 * k, 184 - 2.5 * k, 55 - 1.5 * k)
def basin(t, sc=1.):
    """Afternoon over the lake, then dusk, and the air draining off three sides of mountains."""
    c = basincam(t); n = e3((t - 32.6) / 2.6); w = G.wind(e3((t - 34.3) / 1.6), t - 33.0) if t > 34.3 else None; return G.finish(G.render(c, night=n * .96, sc=sc, t=t, wind=w, haze=.62), t, sc, expo=1 - .16 * (1 - n))
def out(t, sc=1.):
    """Night, gliding away north over the lit coast and out to sea, the lake still flashing behind."""
    u = (t - 46.5) / 4.5; k = .55 * u + .45 * e3(u); c = G.cam(4 - 10 * k, 150 + 150 * k, 150 - 62 * k, 183 - 3 * k, 45 - 19 * k); it = [(a, b, e, z * (11 if i is not None else 2), None) for a, b, e, z, i in L.lapse(t, hour, oheroes())]; return basemap(c, t, sc, it, .80, L.marks(t, hour, -1), .95)
@lru_cache(None)
def oheroes(): return L.heroes(46.5, 50.9, hour, 7.0, 9)
def raw(t, sc=1.):
    if t < 11.30 or t >= 54.6: im = globe(t, sc)
    elif 46.5 <= t < 51.0: im = out(t, sc)
    elif 14.98 <= t < 28.45: im = night(t, sc)
    elif 28.45 <= t < 41.35: im = basin(t, sc)
    elif 41.35 <= t < 46.5: u = (t - 41.35) / 5.15; h = 19.05 + 2.95 * u; im = V.frame(h, 9.70 + .12 * u, -71.45 + .12 * u, 3.8 - .70 * e3(u), tw=V.tw(h))
    else:
        a, b, k, hits, z0, z1 = next(s for s in SHOTS if s[0] <= t < s[1]); im = Q.photo(k, t - a, b - a, hits, z0, z1, long=1.35 if b - a > 2 else .9)
    return im if im.shape[0] == int(1920 * sc) else cv2.resize(im, (int(1080 * sc), int(1920 * sc)), interpolation=cv2.INTER_AREA)
def job(a): return raw(*a)
if __name__ == "__main__":
    a = sys.argv[1:]; os.makedirs(OUTD, exist_ok=True)
    if a[0] == "--at":
        for t in map(float, a[2:]): cv2.imwrite(f"{OUTD}/t_{t:05.2f}.jpg", raw(t, float(a[1]))[..., ::-1], [1, 93]); print(t, flush=True)
    if a[0] == "--part":
        cv2.setNumThreads(1)      # before any drawing: a fork after OpenCV has started its own threads hangs for ever
        import imageio_ffmpeg; from multiprocessing import Pool
        i, n = int(a[1]), int(a[2]); cost = np.cumsum([16 if t < 11.3 or t >= 54.6 else 11 if 14.98 <= t < 28.45 else 16 if 28.45 <= t < 41.35 else 14 if 46.5 <= t < 51 else 4 for t in (f / FPS for f in range(N))]); part = np.minimum((cost - 1) * n // cost[-1], n - 1); fr = [int(f) for f in np.flatnonzero(part == i)]; ts = [f / FPS for f in fr]
        if any(t < 11.3 or 14.98 <= t < 41.35 or 46.5 <= t < 51 or t >= 54.6 for t in ts): [getattr(G, k)() for k in ("dem", "water", "base", "lights", "lightb", "demw", "shw", "seaw", "colour", "wide")]; G.shade(245, 24); G.shade(120, 38)
        if any(34.3 < t < 41.35 for t in ts): G.threads()
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "13", "-pix_fmt", "yuv420p", f"{OUTD}/p{i:02d}.mp4"], stdin=subprocess.PIPE)
        with Pool(min(3, os.cpu_count())) as P:
            it = P.imap(job, [(t, 1.) for t in ts])
            for k in range(len(ts)): im = it.next(timeout=300); p.stdin.write(im.tobytes()); (k % 10 == 0) and print(k, len(fr), flush=True)
        p.stdin.close(); assert p.wait() == 0
