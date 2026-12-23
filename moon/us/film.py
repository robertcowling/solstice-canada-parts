"""film.py: the United States supermoon film's plates: the globe, the big Moon, and the best-time line (exactly sunset + 30 minutes) sweeping west. No words here.
    py us/film.py --stills OUT t t t   half size   |   py us/film.py --part i n OUT"""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro, Slerp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); import moonsky as S, moonball as B  # noqa: E401,E402
FPS = 30; W, H = 1080, 1920; TOWN = json.load(open(os.path.join(HERE, "times_us.json")))
TM = json.load(open(os.path.join(HERE, "times.json")))          # film seconds: hook, best, newyork.., full, send, print, end
l1, l2, l3, l4, l5, l6 = (TM[k] for k in ("hook", "best", "newyork", "full", "send", "print")); PLATE = l6 + 1.0; N = int(round(PLATE * FPS))
# ---- this film's own colours and its own line, without touching the shared engine
S.BOX["usa"] = (-128, -64, 22, 52, 64); S.USE["us"] = ("usa",)
S.PAL["us"] = dict(night=(.20, .40, .66), base=(.014, .040, .086), moon=(.42, .72, 1.12), silver=(1.18, 1.0, .92), honey=(1.30, .62, .34), city=(1.55, 1.02, .46), air=(.16, .46, .62), dusk=(1.25, .46, .46), day=(2.75, 2.45, 2.20), sea=(.012, .052, .098), glint=(.50, .80, .95), sat=.50, top=(.005, .014, .034), bot=(.010, .046, .072))
S.RISE = .8333; S.moon = lambda h: -S.sun(h - .5)                # "moonlit" now means: at least half an hour after sunset. The line is sunset + 30 min.
UP, DOWN = l2 - .9, l3 - 1.5; CL = l4 + 4.75                      # CL: the forecast cloud, seen from above, until just before "send"
def ez(x): x = np.clip(x, 0, 1); return x * x * x * (x * (6 * x - 15) + 10)
def ramp(t, a, b): return float(ez((t - a) / (b - a)))
SW = [TM["newyork"] + .35, (TM["dallas"] + TM["denver"]) / 2, TM["losangeles"] + .4]       # the line's steady march west
#       t           lat    lon  head tilt dist  cy (lens shift: larger looks up into the sky)
KEYS = [(-.5, 37.2, -97.0, 0, 47, 1.02, 1265), (l2 - 1.0, 37.6, -96.0, 2, 49, .97, 1265), (UP + 1.7, 38.6, -92, 8, 60, .80, 1900), (DOWN, 38.8, -90, 8, 60, .78, 1900),
        (DOWN + 1.6, 38.4, -81.5, 0, 16, .95, 1010), (SW[0] + 2.4, 38.2, -84.0, 0, 16, .97, 1010), (SW[1], 38.0, -97.0, 0, 16, 1.08, 1010), (SW[2], 38.3, -112.0, 0, 17, 1.02, 1010), (l4 - .2, 38.4, -113.4, 0, 18, .99, 1010),
        (l4 + 1.8, 39.5, -108, 6, 58, .80, 2500), (CL - .6, 39.5, -100, 4, 50, .95, 2500), (CL + 1.0, 38.2, -96.5, 0, 18, 1.33, 1010), (l5 - .9, 38.2, -96.5, 0, 18, 1.28, 1010), (l5 + .7, 39.5, -100, 8, 58, .80, 2500), (PLATE + 1, 39.5, -99, 8, 58, .80, 2500)]
HOLD = [0, 2, 4, 7, 9, 11, 13]
#        film time : hours after 00:00 GMT 23 December
h_ = lambda n: TOWN[n]["h"]; CLOCK = [(-1, 23.0), (UP, 23.35), (DOWN - .02, 24.1), (DOWN, 21.0), (DOWN + 1.2, 21.45), (SW[0], h_("New York")), (SW[1], (h_("Dallas") + h_("Denver")) / 2), (SW[2], h_("Los Angeles")), (SW[2] + .75, h_("San Francisco") + .06), (CL - .5, 26.4), (PLATE + 1, 27.2)]
@lru_cache(None)
def path():
    n = N + 60; T = np.arange(n) / FPS; k = np.array(KEYS, float); M = []
    for _, la, lo, hd, *_r in KEYS: e, no, u = S.enu(la, lo); h = math.radians(hd); fw = e * math.sin(h) + no * math.cos(h); M.append(np.stack([np.cross(fw, u), fw, u], 1))
    i = np.clip(np.searchsorted(k[:, 0], T, "right") - 1, 0, len(k) - 2); u = np.clip((T - k[i, 0]) / (k[i + 1, 0] - k[i, 0]), 0, 1); hold = np.isin(i, HOLD); e = np.where(hold, u, ez(u) * .9 + u * .1)
    R = Slerp(np.arange(len(k)), Ro.from_matrix(np.array(M)))(np.clip(i + e, 0, len(k) - 1)).as_matrix(); lin = lambda c, f=lambda x: x: f(k[i, c]) * (1 - e) + f(k[i + 1, c]) * e; g = lambda a: gaussian_filter1d(a, 11, axis=0, mode="nearest")
    R = g(R.reshape(n, 9)).reshape(n, 3, 3); U, _, V = np.linalg.svd(R); return U @ V, g(lin(4)), np.exp(g(lin(5, np.log))), g(lin(6))
def cam(t):
    R, ti, di, cy = path(); x = min(max(t, 0) * FPS + 1e-6, len(ti) - 1.001); a = int(x); f = x - a; mx = lambda v: v[a] * (1 - f) + v[a + 1] * f; q, ti, di, cy = mx(R), mx(ti), mx(di), mx(cy); rt, fw, u = (q[:, j] / np.linalg.norm(q[:, j]) for j in range(3)); s, c = math.sin(math.radians(ti)), math.cos(math.radians(ti))
    p = u + di * (c * u - s * fw); F = u - p; F /= np.linalg.norm(F); r_ = np.cross(F, fw * c + u * s); r_ /= np.linalg.norm(r_); return p, r_, np.cross(r_, F), F, W / 2 / math.tan(math.radians(18)), cy
@lru_cache(None)
def clock():
    n = N + 60; T = np.arange(n) / FPS; h = np.interp(T, *zip(*CLOCK)); B_ = [0] + [int(math.ceil(c * FPS)) for c in (DOWN - .01,)] + [n]; return np.concatenate([gaussian_filter1d(h[a:b], 4, mode="nearest") for a, b in zip(B_, B_[1:])])
def hours(t): h = clock(); x = min(max(t, 0) * FPS + 1e-6, len(h) - 1.001); a = int(x); f = 0 if abs(h[a + 1] - h[a]) > 1 else x - a; return float(h[a] * (1 - f) + h[a + 1] * f)
def ball(t):
    """x, y, radius, honey, turn of the face. Drawn far larger than life."""
    if t < DOWN + 2:
        a = ramp(t, UP, UP + 1.9); v = ramp(t, DOWN - .1, DOWN + 1.4); u = np.clip((t + .4) / (UP + .9), 0, 1.2); d = np.clip((t - UP - 1.7) / (DOWN - UP), 0, 1)
        return 540, (1035 - 60 * u) * (1 - a) + (1040 - 22 * d) * a - 1700 * v, 325 + 12 * u + 14 * a + 8 * d, .95 - .30 * a - .12 * d, -52
    if t > l4 - .4: v = ramp(t, l4 - .2, l4 + 1.5) * (1 - ramp(t, CL - .5, CL + .8)) + ramp(t, l5 - .8, l5 + .7); u = max(0, t - l4 - 1); return 540, -520 + 1570 * v, 388 + 1.8 * u, .30 - .24 * ramp(t, l4, l4 + 3), -52 - .8 * u
LIFT = .66
@lru_cache(None)
def _fluff(): a = sum(S.noise(s, 40 + i) * w for i, (s, w) in enumerate(((34, 1.), (15, .62), (7, .38), (3.2, .2)))); return S.sm(a / a.std(), -1.8, 1.8).astype(np.float32)
S.fluff = _fluff                                                 # the same cloud texture as Britain's, sized for a whole continent
@lru_cache(None)
def grid(): j = json.load(open(os.path.join(HERE, "cloud_us.json"))); return j["lon"], j["lat"], {k: cv2.resize(np.array(j[k], np.float32) / 100, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC) for k in ("low", "mid", "high")}
def cloud(t):
    """ECMWF cloud, each place at its own best time (sunset + 30 minutes)."""
    on = ramp(t, CL - .2, CL + 1.2) * (1 - ramp(t, l5 - .6, l5 + .4))
    if on <= 0: return None
    lo, la, g = grid()
    def f(lon, lat): X, Y = ((lon - lo[0]) / (lo[1] - lo[0]) * 4 + 1.5).astype(np.float32), ((lat - la[0]) / (la[1] - la[0]) * 4 + 1.5).astype(np.float32); e = S.sm(np.minimum(np.minimum(lon - lo[0], lo[-1] - lon), np.minimum(lat - la[0], la[-1] - lat)), -.5, 3) * on; return [cv2.remap(g[k], X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).clip(0, 1) * e for k in ("low", "mid", "high")]
    return f
def frame(t, SS=1.25, scale=1.):
    c = cam(t); b = ball(t); im = S.frame(c, hours(t), t, "us", cloud(t), SS=SS, scale=scale, lift=LIFT, edge=1.15)
    if b is None: return im
    x, y, r, tint, roll = (float(v) for v in b); m = 1 - S.mask(c, 1., scale)
    return np.clip(B.draw(im, x * scale, y * scale, r * scale, tint=tint, glow=1.0, mask=m, roll=roll) + .5, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--stills":
        from PIL import Image
        os.makedirs(a[1], exist_ok=True)
        for t in map(float, a[2:]): Image.fromarray(frame(t, 1.25, .5)).save(f"{a[1]}/t_{t:05.2f}.jpg", quality=90); print(t, flush=True)
    if a[0] == "--part":
        import imageio_ffmpeg; from multiprocessing import Pool
        i, n = int(a[1]), int(a[2]); lo, hi = N * i // n, N * (i + 1) // n; os.makedirs(a[3], exist_ok=True)
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", f"{a[3]}/p{i:02d}.mp4"], stdin=subprocess.PIPE)
        with Pool(min(3, os.cpu_count())) as P:
            for k, im in enumerate(P.imap(frame, [f / FPS for f in range(lo, hi)])): p.stdin.write(im.tobytes()); (k % 10 == 0) and print(k, hi - lo, flush=True)
        p.stdin.close(); assert p.wait() == 0
