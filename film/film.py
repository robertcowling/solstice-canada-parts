"""film.py: the sixth cut. The storm is GOES-19's own picture at first light (real.py), lit by the night's real flashes, and the ship at 46.5 s (ship/sea.py, joined in by compose.py).
    py film.py --at SCALE t t t  -> ../out/t_*.jpg   |   py film.py --part i n  -> ../out/pNN.mp4"""
import math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
import storm as S, lights as L, land as G, planet as E, sat as V, cloud as C, real as R
HERE = os.path.dirname(os.path.abspath(__file__)); OUTD = os.path.join(HERE, "../out"); FPS, END = 30, 60.6; N = int(END * FPS); f32 = np.float32; sm = S.sm
CLOCK = [(14.98, 1.0), (17.0, 2.1), (22.9, 6.9), (23.6, 7.3), (28.5, 7.6)]
def hour(t):
    if t < 14.98: return 6.26 + t * .002
    if t > 46: return 6.268 + (t - 46.5) * .003
    x, y = zip(*CLOCK); return float(np.interp(t, x, y))
MN = .52
def sky(t): return .7 + 3.6 * min(max((t - 5.5) / 18, 0), 1) if t < 30 else 4.6 + .10 * (t - 54.6)       # which of the real pictures: ten minutes of sky in about five seconds
def e3(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)
def e5(u): u = min(max(u, 0), 1); return u * u * u * (u * (6 * u - 15) + 10)
CUTS = [11.30, 14.98, 28.45, 41.35, 46.5, 54.6]
FAR, NEAR = 2.75, .082
def fall(t):
    """0 to 11.3 s: one unbroken fall from deep space to the lake. Returns height in Earth radii, how far down (0 to 1)"""
    if t > 11.1: return NEAR * math.exp(-.18 * (1 - math.exp(-(t - 11.1)))), 1.      # and it comes gently to rest
    u = min(max(t / 11.1, 0), 1); k = .58 * u + .42 * e3(u); return math.exp(math.log(FAR) * (1 - k) + math.log(NEAR) * k), k
def rise(t):
    """54.6 to 60.6 s: back up again to the whole Earth"""
    u = min(max((t - 54.6) / 6.0, 0), 1); k = .5 * u + .5 * e3(u); k = 1 - k; return math.exp(math.log(2.9) * (1 - k) + math.log(.19) * k), k
def path(t): return fall(t) if t < 30 else rise(t)
def globecam(t): d, k = path(t); m = e3(k / .62); s = 1 if t < 30 else .9; return E.look(9.6 + 2.5 * (1 - m), -71.5 - (13 if t < 30 else 19) * (1 - m), d, roll=9 * s * (1 - m), cy=1010 - 10 * m)
def landp(t): d, k = path(t); x, y = G.km(9.6, -71.5); return x, y - 2, d * 6371 * .847, 0, 89.8, 42, .5208
def nightp(t): a = t - 15; q = e5((t - 22.3) / 3.4); m = lambda x, y: x + (y - x) * q; z = 1 - .05 * e3((t - 25.4) / 3.1); return m(-20 + 1.2 * a, -22), m(-44 - .8 * a, -108), m(345 - 5 * a, 250) * z, m(0, 3), m(83.5, 65), 42, .5
def landcam(t):
    """one camera all the way down: the fall leans over into the night's view of the lake without a cut"""
    if t > 30: return G.cam(*landp(t))
    q = e5((t - 9.4) / 6.0); return G.cam(*[float(a) * (1 - q) + float(b) * q for a, b in zip(landp(t), nightp(t))])
def lights(t): return .72 + .13 * e3((t - 9.4) / 5.5)
def picks(t): return list(zpick(True)) if t > 30 else [h for p in (zpick(False), cpick(), npick()) for h in p if -.1 < t - h[0] < 1.8]
def southlat(t, row): P, R, U, F, f, cy = landcam(t); y = P[1] - (row - cy) / f * P[2]; return np.degrees(np.arctan(np.sinh(np.radians(y / G.K + G.merc(G.LA0)))))
def south(t, sc): return np.asarray(sm(southlat(t, (np.arange(int(1920 * sc)) + .5) / sc), 5.55, 6.75), f32)[:, None, None]
@lru_cache(None)
def beats():
    """for the view from far out: the night's flashes over the lake, a whole night in twelve seconds, gathered into bursts"""
    g = np.random.default_rng(11); o = [(-.06, 1.)]; t = .30
    while t < 61: o.append((t, g.uniform(.45, 1.))); t += g.uniform(.24, .62)
    return o
def beacon(im, t, sc, boost=1.):
    """the lake as the brightest thing on the night side: a glow drawn far brighter than life, so it can be seen from space"""
    d, k = path(t); far = float(sm(np.float32(d), .20, .75)); 
    if far <= 0: return im
    x, y, v = S.project(globecam(t), S.pt(9.75, -71.6)); g = np.random.default_rng(5); H, W = im.shape[:2]; yy, xx = np.mgrid[0:H, 0:W].astype(f32); r = np.hypot(xx - x * sc, yy - y * sc) / sc; a = .30 + sum(w * (min((t - b) / .03 + .35, 1) * math.exp(-(t - b) / .20) if t >= b else 0) for b, w in beats()); a = min(a, 1.4) * far * boost; q = min(1 / d, 1.6) ** .5 * 2.3
    lit = (np.exp(-(r / (6.5 * q)) ** 2) * 1.5)[..., None] * np.array((1.05, 1., .95), f32) + (np.exp(-(r / (21 * q)) ** 1.5) * .62)[..., None] * np.array((1., .74, .42), f32) + (np.exp(-(r / (70 * q)) ** 1.1) * .26)[..., None] * np.array((1., .60, .28), f32); x_ = im.astype(f32) / 255; return np.clip((1 - (1 - x_) * np.exp(-lit * a * 2.5)) * 255, 0, 255).astype(np.uint8)
def globe(t, sc=1.): return beacon(globe_(t, sc), t, sc) if t < 30 else globe_(t, sc)
def globe_(t, sc=1.):
    d, k = path(t); h = hour(t); g = float(sm(-math.log(d), -math.log(.205), -math.log(.130))); im = 0
    if g > 0: g = g * south(t, sc)                                       # the close map and its cloud stop near 5 N: below that the globe stays
    if np.min(g) < 1: im = G.finish(E.render(globecam(t), 2.66 + t * .055 if t < 30 else 3.1 + (t - 54.6) * .02, t, sc, cl=.75, lk=.38 + .62 * float(1 - sm(np.float32(d), .25, 1.1))), t, sc).astype(f32) * (1 - g)
    if np.max(g) > 0: im = im + basemap(landcam(t), t, sc, [], lights(t) if t < 30 else .72, sheet_=R.cloud(sky(t), t, picks(t), moon=MN, gain=2.6)).astype(f32) * g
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
T0 = 22636.9                                                             # 2:17am, a minute after NOAA-21 took the sharp picture
@lru_cache(None)
def live(a, b, most=46):
    """the real flashes of film seconds a to b at true speed, the strongest of them"""
    s, z, E, la, lo = C.flashes(); k = np.flatnonzero((s > T0 - 1) & (s < T0 + b - a) & (E > 12) & (np.abs(la - 9.5) < 1.6) & (np.abs(lo + 71.9) < 1.7)); k = k[np.argsort(-E[k])][:most]; return [(a + float(s[i]) - T0, int(i), 1.) for i in k]
@lru_cache(None)
def cpick(): return C.pick(10.9, 14.9, hour, 3.2, 8)
def closecam(t): return landcam(t)
def close(t, sc=1.):
    """11.3 to 14.98 s: right over the storm at true speed"""
    return basemap(closecam(t), t, sc, [], lights(t), sheet_=R.cloud(sky(t), t, picks(t), moon=MN, gain=2.6))
@lru_cache(None)
def npick(): return C.pick(15.3, 23.1, hour, 3.6)
def nightcam(t): return landcam(t)
def tally(t): return e3((t - 23.15) / 2.35)                                                           # how much of the night has been counted: all of it on the word "thousand"
def night(t, sc=1.):
    """One real night from above: the storm grows over the lake under the Moon; then the cloud clears and every flash of it is laid down again at once, like one long exposure."""
    c = nightcam(t); q = e3((t - 22.5) / 1.0); u = tally(t); k = min(u * 12, 1) * (1 + .10 * math.exp(-max(t - 25.5, 0) / .5) * (t > 25.45)); g = R.counted(round(u, 4)) if u > 0 else None; gold = (lambda x, y: g(x, y) * k) if g else None; sh = R.cloud(sky(t), t, picks(t) if q < 1 else (), moon=MN * (1 - .55 * q), cover=1 - .35 * q, gain=2.6 * (1 - q), gold=gold)
    return G.finish(G.render(c, night=1., sc=sc, t=t, sheet=sh, lightk=.85 - .32 * q), t, sc)
def basincam(t): u = (t - 28.45) / 12.9; k = .5 * u + .5 * e3(u); return G.cam(14 - 8 * k, 176 - 34 * k, 232 - 46 * k, 184 - 2.5 * k, 55 - 1.5 * k)
SUNS = [(91, 14), (94, 34), (100, 58), (180, 80), (260, 58), (266, 34), (268, 16)]                          # bearing and height through a September day at the lake
def lakehour(t): return 11.0 + 10.9 * min(max((t - 28.45) / 5.0, 0), 1)                              # 7am to nearly 6pm (GMT less four)
def basin(t, sc=1.):
    """One clear day over the lake, the water coloured by its measured temperature; then dusk, and the air draining off three sides of mountains towards it."""
    c = basincam(t); p = min(max((t - 28.45) / 5.0, 0), 1) * (len(SUNS) - 1); i = min(int(p), len(SUNS) - 2); k = p - i; a, b = SUNS[i], SUNS[i + 1]; sun = (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k); n = e3((t - 33.1) / 2.4); w = G.wind(e3((t - 34.6) / 1.6), t - 33.3) if t > 34.6 else None
    return G.finish(G.render(c, sun, night=n * .96, sc=sc, t=t, wind=w, haze=.42 + .2 * n, mix=(a, b, k), lake=(G.lakemap(lakehour(t)), 1.), ember=.22 - .06 * e3((t - 36) / 4), landk=.62), t, sc, expo=1 - .22 * (1 - n))
def raw(t, sc=1.):
    if t < 11.30 or t >= 54.6: im = globe(t, sc)
    elif t < 14.98: im = close(t, sc)
    elif 46.5 <= t < 54.6: im = np.zeros((int(1920 * sc), int(1080 * sc), 3), np.uint8)      # the ship: compose.py puts it here
    elif 14.98 <= t < 28.45: im = night(t, sc)
    elif 28.45 <= t < 41.35: im = basin(t, sc)
    elif 41.35 <= t < 46.5: u = (t - 41.35) / 5.15; h = 19.05 + 2.95 * u; im = V.frame(h, 9.70 + .12 * u, -71.45 + .12 * u, 3.8 - .70 * e3(u), tw=V.tw(h))
    return im if im.shape[0] == int(1920 * sc) else cv2.resize(im, (int(1080 * sc), int(1920 * sc)), interpolation=cv2.INTER_AREA)
def new(t, sc=1.):
    import pace, sparks as Q; o = pace.old(t)
    if o is not None: return raw(o, sc)
    im = Q.frame(t - pace.SPK, sc); a, b = (t - pace.SPK) / .5, (pace.WHY - t) / .5
    if a < 1: k = a * a * (3 - 2 * a); im = (raw(pace.old(pace.SPK - .01), sc) * (1. - k) + im * k + .5).astype(np.uint8)
    if b < 1: k = b * b * (3 - 2 * b); im = (raw(pace.old(pace.WHY), sc) * (1. - k) + im * k + .5).astype(np.uint8)
    return im
def job(a): return new(*a)
if __name__ == "__main__":
    a = sys.argv[1:]; os.makedirs(OUTD, exist_ok=True)
    if a[0] == "--at":
        for t in map(float, a[2:]): cv2.imwrite(f"{OUTD}/t_{t:05.2f}.jpg", new(t, float(a[1]))[..., ::-1], [1, 93]); print(t, flush=True)
    if a[0] == "--patch":                                                    # the frames made again for the eighth cut, as pictures
        cv2.setNumThreads(1); from multiprocessing import Pool; import pace; i, n = int(a[1]), int(a[2]); fr = [k for k in range(int(round(pace.END * FPS))) if (o := pace.old(k / FPS)) is not None and (8.9 < o < 16.1 or o >= 54.6 - 1e-6)][i::n]
        [getattr(G, k)() for k in ("dem", "water", "base", "lights", "lightb", "demw", "shw", "seaw", "colour", "wide")]; [G.shade(*s) for s in SUNS]; G.shade(120, 38); G.shade(245, 24); [R.flow(k) for k in range(len(R.STEPS) - 1)]; R.night(); zpick(True); zpick(False); cpick(); npick()
        with Pool(min(3, os.cpu_count())) as P:
            it = P.imap(job, [(k / FPS, 1.) for k in fr])
            for k in fr: cv2.imwrite(f"{OUTD}/n_{k:04d}.png", it.next(timeout=300)[..., ::-1]); print(k, flush=True)
    if a[0] == "--part":
        cv2.setNumThreads(1)      # before any drawing: a fork after OpenCV has started its own threads hangs for ever
        import imageio_ffmpeg; from multiprocessing import Pool
        import pace; i, n = int(a[1]), int(a[2]); N = int(round(pace.END * FPS)); tt = [k / FPS for k in range(N)]; oo = [pace.old(t) for t in tt]
        cost = np.cumsum([10 if t is None else 34 if t < 11.3 or t >= 54.6 else 40 if t < 28.45 else 18 if t < 41.35 else .1 for t in oo]); part = np.minimum((cost - 1) * n // cost[-1], n - 1); fr = [int(k) for k in np.flatnonzero(part == i)]; tn = [tt[k] for k in fr]; ts = [oo[k] for k in fr if oo[k] is not None]
        if len(ts) < len(tn): import sparks; sparks.pts(); sparks.deck()
        if any(t < 41.35 or t >= 46.5 for t in ts): [getattr(G, k)() for k in ("dem", "water", "base", "lights", "lightb", "demw", "shw", "seaw", "colour", "wide")]; [G.shade(*s) for s in SUNS]; G.shade(120, 38); G.shade(245, 24)
        if any(t < 28.45 or t >= 54.6 for t in ts): [R.flow(i) for i in range(len(R.STEPS) - 1)]; R.night()
        if any(34.3 < t < 41.35 for t in ts): G.threads()
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "13", "-pix_fmt", "yuv420p", f"{OUTD}/p{i:02d}.mp4"], stdin=subprocess.PIPE)
        with Pool(min(3, os.cpu_count())) as P:
            it = P.imap(job, [(t, 1.) for t in tn])
            for k in range(len(tn)): im = it.next(timeout=300); p.stdin.write(im.tobytes()); (k % 10 == 0) and print(k, len(fr), flush=True)
        p.stdin.close(); assert p.wait() == 0
