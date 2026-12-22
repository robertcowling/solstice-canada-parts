"""film.py: the Australian supermoon film's plates: the globe, the big Moon, dusk and the moonrise line behind it. No words here.
    py au/film.py --stills OUT t t t   half size   |   py au/film.py --part i n OUT"""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro, Slerp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); import moonsky as S, moonball as B  # noqa: E401,E402
FPS = 30; W, H = 1080, 1920; FACT = json.load(open(os.path.join(HERE, "../facts.json"))); TOWN = FACT["au24"]
TM = json.load(open(os.path.join(HERE, "times.json")))          # film seconds: l1..l7 line starts, end, and the moment each town is named
l1, l2, l3, l4, l5, l6, l7 = (TM[f"l{i}"] for i in range(1, 8)); PLATE = l7 + 1.0; N = int(round(PLATE * FPS))
UP, DOWN = l2 - .7, l3 - 1.3                                     # the camera looks up at the Moon, and back down at the map
def ez(x): x = np.clip(x, 0, 1); return x * x * x * (x * (6 * x - 15) + 10)
def ramp(t, a, b): return float(ez((t - a) / (b - a)))
#       t           lat    lon  head tilt dist  cy (lens shift: larger looks up into the sky)
KEYS = [(-.5, -27.5, 146.5, 57, 68, .27, 1330), (l2 - .8, -26.6, 148.5, 60, 70, .235, 1330), (UP + 1.6, -26.4, 149, 60, 70, .235, 2650), (DOWN, -33.2, 149.2, 12, 34, .56, 2650), (DOWN + 1.5, -34.6, 148.4, 4, 24, .53, 950),
        (TM["Melbourne"], -35.4, 149.6, 0, 22, .51, 930), (TM["Perth"] - .75, -35.5, 149.3, 0, 22, .515, 930), (TM["Perth"] + 1.25, -27.4, 131.8, 0, 27, .94, 930), (l5 - .6, -27.2, 131.4, 0, 28, .91, 930),
        (l5 + 1.7, -18.2, 147.4, 50, 66, .17, 1330), (l6 - .3, -17.0, 149.0, 54, 67, .16, 1330), (l6 + 1.5, -16.8, 149.4, 55, 67, .16, 2650), (PLATE + 1, -16.8, 149.4, 55, 67, .16, 2650)]
HOLD = [0, 4, 6, 8, 10]
#        film time : hours after 00:00 GMT 23 December (24 December's evening is 32 to 37). It steps back only while the Earth is out of shot.
R0 = {k: S.rise(v["lat"], v["lon"], 32.5, 37) for k, v in TOWN.items()}
CLOCK = [(-1, 34.0), (l2 + .4, 34.6), (DOWN - .02, 34.6), (DOWN, 32.35), (TM["Brisbane"] + .3, R0["Brisbane"]), (TM["Sydney"] + .2, R0["Sydney"]), (TM["Canberra"] + .2, R0["Canberra"]), (TM["Melbourne"] + .2, R0["Melbourne"]), (TM["Melbourne"] + .8, R0["Hobart"]), (TM["Perth"] + .95, R0["Perth"]), (l5, 36.6), (PLATE + 1, 38.2)]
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
        a = ramp(t, UP, UP + 1.7); v = ramp(t, DOWN - .1, DOWN + 1.4); up = 1 - (1 - np.clip((t + .3) / (UP + .9), 0, 1)) ** 1.5
        return 540, (1215 - 145 * up) * (1 - a) + 985 * a - 1700 * v, 405 + 10 * up + 5 * a + 8 * np.clip((t - UP) / 3, 0, 1), 1 - .72 * ez(t / (l3 - .6)), -121
    if t > l5 + .1: v = ramp(t, l6 - .3, l6 + 1.6); a = 1 - ramp(t, l5 + .1, l5 + 1.9); u = np.clip((t - l5) / (l6 - l5), 0, 1.3); return 540, (1060 - 60 * u - 1500 * a) * (1 - v) + 985 * v, 330 + 75 * v + 4 * max(0, t - l6), .10, -140 - 4 * u
def glitter(im, x, r, earth, t, tint, scale):
    """The Moon's path of light on the sea below it: broken, sideways-stretched sparkle, only where the picture is sea."""
    h, w = earth.shape; im = im.astype(np.float32); top = int(np.argmax(earth[:, int(np.clip(x, 0, w - 1))] > .5))
    if top <= 0 or top >= h - 4: return im
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32); d = (Y - top) / scale; k = np.exp(-((X - x) / (r * (.30 + np.clip(d, 0, None) / 900))) ** 2) * np.clip(d / 10, 0, 1) * np.exp(-np.clip(d, 0, None) / 420) * earth; sea = cv2.GaussianBlur(np.clip((im[..., 2] - im[..., 0] - 14) / 30, 0, 1), (0, 0), 1.2 * scale); q = 1 / scale / (.35 + np.clip(d, 0, None) / 420)
    n = S.nz(S.noise(2.2, 21), (X - x) * q * .55 + t * 9, (Y - top) * q * 2.4 - t * 6) + S.nz(S.noise(2.2, 22), (X - x) * q * .8 - t * 11, (Y - top) * q * 3.1 + t * 4); sp = np.clip(n * .5 + .15, 0, 2) ** 1.6
    return im + (k * sea * (.22 + .95 * sp))[..., None] * (np.array((255, 236, 226), np.float32) * (1 - tint) + np.array((255, 178, 84), np.float32) * tint) * .62
def frame(t, SS=1.25, scale=1.):
    c = cam(t); b = ball(t); im = S.frame(c, hours(t), t, "au", None, SS=SS, scale=scale, lift=.62)
    if b is None: return im
    x, y, r, tint, roll = (float(v) for v in b); m = 1 - S.mask(c, 1., scale)
    im = glitter(im, x * scale, r * scale, 1 - m, t, tint, scale)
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
