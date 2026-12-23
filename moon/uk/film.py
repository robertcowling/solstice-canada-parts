"""film.py: the UK supermoon film's plates: the globe, the big Moon, the moonrise line and the forecast cloud. No words here.
    py uk/film.py --stills OUT t t t   half size   |   py uk/film.py --part i n OUT"""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro, Slerp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); import moonsky as S, moonball as B  # noqa: E401,E402
FPS = 30; W, H = 1080, 1920; FACT = json.load(open(os.path.join(HERE, "../facts.json"))); TOWN = FACT["uk23"]
TM = json.load(open(os.path.join(HERE, "times.json")))          # film seconds: l1..l9 line starts, end, and the moment each town is named
l1, l2, l3, l4, l5, l6, l7, l8, l9 = (TM[f"l{i}"] for i in range(1, 10)); PLATE = l9 + .5; N = int(round(PLATE * FPS))
UP, DOWN = l3 - .9, l4 - 1.0                                     # the camera looks up at the Moon, and back down at the map
def ez(x): x = np.clip(x, 0, 1); return x * x * x * (x * (6 * x - 15) + 10)
def ramp(t, a, b): return float(ez((t - a) / (b - a)))
NAMED = ("Lerwick", "Edinburgh", "Manchester", "London", "Cardiff", "Penzance"); SW0, SW1 = TM["Lerwick"] + .2, TM["Penzance"] + 1.6
#       t           lat    lon  head tilt dist  cy (lens shift: larger looks up into the sky)   1: move at an even pace to the next
KEYS = [(-.5, 54.4, -3.0, 5, 58, .365, 1130, 1), (l3 - 1.0, 54.5, -3.0, 8, 59, .335, 1130, 0), (UP + 1.6, 54.8, -3, 9, 59, .33, 2650, 0), (DOWN, 57.6, -3.4, 5, 42, .30, 2650, 0), (DOWN + 1.7, 58.0, -3.2, 3, 36, .26, 1000, 0),
        (SW0, 57.6, -3.2, 2, 34, .248, 1000, 1), (SW1, 52.5, -3.1, -1, 33, .246, 1000, 0),
        (l5 + 1.5, 53.7, -3, 23, 59, .325, 1130, 1), (l6 - .7, 53.8, -3, 25, 60, .31, 1130, 0), (l6 + .8, 54.4, -3.4, 0, 30, .335, 1010, 1), (l7 + .4, 54.4, -3.4, 0, 30, .325, 1010, 1), (l8 - 1.1, 54.5, -3.4, 0, 31, .315, 1010, 0), (l8 + .5, 54.8, -3, 14, 48, .30, 2650, 1), (PLATE + 1, 54.8, -3, 14, 48, .30, 2650, 1)]
#        film time : hours after 00:00 GMT 23 December. It changes day only while the Earth is out of shot, or under the cloud.
R0 = {k: S.rise(TOWN[k]["lat"], TOWN[k]["lon"], 11.5, 16.5) for k in TOWN}
def crossings():
    """When the line reaches each named town: close to its name (no more than .55 s before, .5 s after), at as even a pace as that allows."""
    from scipy.optimize import minimize
    h = np.array([R0[k] for k in NAMED]); t0 = np.array([TM[k] for k in NAMED]); lead, end = (DOWN + .3, 12.6), (TM["Penzance"] + 2.2, 15.62)
    def cost(d): t = np.r_[lead[0], t0 + d, end[0]]; v = np.diff(np.r_[lead[1], h, end[1]]) / np.diff(t); return float((np.diff(np.log(v)) ** 2).sum())
    t = t0 + minimize(cost, np.zeros(6), bounds=[(-.55, .5)] * 6).x; return [lead] + list(zip(t.tolist(), h.tolist())) + [end]
CROSS = crossings()
CLOCK = [(-1, 17.0), (l3 + .3, 17.5), (DOWN - .02, 17.5), (DOWN, 12.45), (l5 - .1, 15.75), (l5 + 1.6, 17.0), (l6 + 1.3, 17.3), (l7, 20.6), (l7 + .02, 41.4), (PLATE + 1, 44.8)]
@lru_cache(None)
def path():
    n = N + 60; T = np.arange(n) / FPS; k = np.array(KEYS, float); M = []
    for _, la, lo, hd, *_r in KEYS: e, no, u = S.enu(la, lo); h = math.radians(hd); fw = e * math.sin(h) + no * math.cos(h); M.append(np.stack([np.cross(fw, u), fw, u], 1))
    i = np.clip(np.searchsorted(k[:, 0], T, "right") - 1, 0, len(k) - 2); u = np.clip((T - k[i, 0]) / (k[i + 1, 0] - k[i, 0]), 0, 1); hold = k[i, 7] > 0; e = np.where(hold, u, ez(u) * .9 + u * .1)
    R = Slerp(np.arange(len(k)), Ro.from_matrix(np.array(M)))(np.clip(i + e, 0, len(k) - 1)).as_matrix(); lin = lambda c, f=lambda x: x: f(k[i, c]) * (1 - e) + f(k[i + 1, c]) * e; g = lambda a: gaussian_filter1d(a, 11, axis=0, mode="nearest")
    R = g(R.reshape(n, 9)).reshape(n, 3, 3); U, _, V = np.linalg.svd(R); return U @ V, g(lin(4)), np.exp(g(lin(5, np.log))), g(lin(6))
def cam(t):
    R, ti, di, cy = path(); x = min(max(t, 0) * FPS + 1e-6, len(ti) - 1.001); a = int(x); f = x - a; mx = lambda v: v[a] * (1 - f) + v[a + 1] * f; q, ti, di, cy = mx(R), mx(ti), mx(di), mx(cy); rt, fw, u = (q[:, j] / np.linalg.norm(q[:, j]) for j in range(3)); s, c = math.sin(math.radians(ti)), math.cos(math.radians(ti))
    p = u + di * (c * u - s * fw); F = u - p; F /= np.linalg.norm(F); r_ = np.cross(F, fw * c + u * s); r_ /= np.linalg.norm(r_); return p, r_, np.cross(r_, F), F, W / 2 / math.tan(math.radians(18)), cy
@lru_cache(None)
def clock():
    n = N + 60; T = np.arange(n) / FPS; from scipy.interpolate import PchipInterpolator; h = np.interp(T, *zip(*CLOCK)); sw = PchipInterpolator(*zip(*([(DOWN, 12.45)] + CROSS + [(l5 + .1, 15.8), (l5 + 1.6, 17.0)]))); q = (T >= DOWN) & (T < l5 + 1.6); h[q] = sw(T[q]); B_ = [0] + [int(math.ceil(c * FPS)) for c in (DOWN - .01, l7 + .01)] + [n]; return np.concatenate([gaussian_filter1d(h[a:b], 4, mode="nearest") for a, b in zip(B_, B_[1:])])
def hours(t): h = clock(); x = min(max(t, 0) * FPS + 1e-6, len(h) - 1.001); a = int(x); f = 0 if abs(h[a + 1] - h[a]) > 1 else x - a; return float(h[a] * (1 - f) + h[a + 1] * f)
@lru_cache(None)
def grid(): j = json.load(open(os.path.join(HERE, "../data/cloud_uk.json"))); return j, {k: np.array(v, np.float32) / 100 for k, v in j.items() if k[:2] in ("23", "24")}
def cloud(t):
    on, x = ramp(t, l6 - .5, l6 + .9), ramp(t, l7 - .5, l7 + 1.5)
    if on <= 0: return None
    j, g = grid(); lo, la = np.array(j["lon"]), np.array(j["lat"])
    def at(k, u): u = min(max(u, 0), 3.999); i = int(u); return g[k][i] * (1 - u + i) + g[k][i + 1] * (u - i)
    a = {k: at(f"23_{k}", (t - l6) / (l7 + 1.5 - l6) * 4) * (1 - x) + at(f"24_{k}", (t - l7 + .5) / (PLATE - l7) * 4) * x for k in ("low", "mid", "high")}; a = {k: cv2.resize(v.astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC) for k, v in a.items()}
    def f(lon, lat): X, Y = ((lon - lo[0]) / (lo[1] - lo[0]) * 4 + 1.5).astype(np.float32), ((lat - la[0]) / (la[1] - la[0]) * 4 + 1.5).astype(np.float32); e = S.sm(np.minimum(np.minimum(lon - lo[0], lo[-1] - lon), np.minimum(lat - la[0], la[-1] - lat)), -.5, 2.5) * on; return [cv2.remap(a[k], X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).clip(0, 1) * e for k in ("low", "mid", "high")]
    return f
def ball(t):
    """x, y, radius, honey, strength of the big Moon. Drawn far larger than life."""
    if t < DOWN + 2:
        a = ramp(t, UP, UP + 1.7); v = ramp(t, DOWN - .1, DOWN + 1.5); up = 1 - (1 - np.clip((t + .3) / (UP + .9), 0, 1)) ** 1.4
        return 540, (842 - 62 * up) * (1 - a) + 950 * a - 1700 * v, 292 + 16 * up + 82 * a + 10 * np.clip((t - UP) / 5, 0, 1), .95 * (1 - ez(t / (UP + 1.2))) ** 1.1, 1.
    if l5 - .3 < t < l6 + 2: u = np.clip((t - l5 - .4) / (l6 - l5), 0, 1.4); v = ramp(t, l6 - .7, l6 + .7); return 770, 905 - 175 * u - 1500 * v, 205, .9 - .4 * min(u, 1), ramp(t, l5 + .2, l5 + 1.2)
    if t > l8 - 1.1: v = ramp(t, l8 - .9, l8 + .8); return 540, -500 + 1520 * v, 385 + 5 * (t - l8), .06, 1.
@lru_cache(None)
def shore(): return [np.array([S.pt(la, lo) for lo, la in r]) for r in json.load(open(os.path.join(HERE, "../data/uk_outline.json")))]
def lift_uk(im, c, scale, k):
    """The United Kingdom a little brighter than its neighbours, with a thin soft light along its coast."""
    if k <= .01: return im
    p, R, U, F, f, cy = c; m = np.zeros(im.shape[:2], np.uint8); ln = m.copy(); sh = 4
    for v in shore():
        q = v - p; z = q @ F
        if (z <= .01).any() or ((-q * v).sum(1) <= 0).mean() > .5: continue
        xy = np.stack([W / 2 + f * (q @ R) / z, cy - f * (q @ U) / z], 1) * scale; a = np.round(np.clip(xy, -4000, 6000) * 2 ** sh).astype(np.int32)[None]; cv2.fillPoly(m, a, 255, cv2.LINE_AA, sh); cv2.polylines(ln, a, True, 255, max(1, int(round(2 * scale))), cv2.LINE_AA, sh)
    m, ln = (cv2.GaussianBlur(x, (0, 0), s * scale).astype(np.float32)[..., None] / 255 for x, s in ((m, 1.2), (ln, .9))); g = im.astype(np.float32); glow = cv2.GaussianBlur(m[..., 0], (0, 0), 16 * scale)[..., None] * (1 - m)
    g = g * (1 + .17 * k * m) + np.array((226, 232, 255), np.float32) * (.17 * k * ln + .035 * k * glow); return g
def lift(t): return 1 - .55 * ramp(t, DOWN - .2, DOWN + 1) + .55 * ramp(t, l5, l5 + 1.3) - .85 * ramp(t, l6 - .6, l6 + .8)
def frame(t, SS=1.25, scale=1.):
    c = cam(t); b = ball(t); im = np.clip(lift_uk(S.frame(c, hours(t), t, "uk", cloud(t), SS=SS, scale=scale), c, scale, lift(t)), 0, 255)
    if b is None: return im.astype(np.uint8)
    x, y, r, tint, al = (float(v) for v in b); m = 1 - S.mask(c, 1., scale)
    return np.clip(B.draw(im, x * scale, y * scale, r * scale, tint=tint, glow=1.0, alpha=al, mask=m, roll=-24) + .5, 0, 255).astype(np.uint8)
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
