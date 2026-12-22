"""film.py: the camera, the clock and the lightning, timed to the voice.
    py film.py --at SCALE t t t  -> ../out/t_*.jpg   |   py film.py --part i n  -> ../out/pNN.mp4"""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
import storm as S, lights as L
HERE = os.path.dirname(os.path.abspath(__file__)); OUTD = os.path.join(HERE, "../out"); FPS, END = 30, 60.6; N = int(END * FPS)
CUTS = [4.46, 14.98, 28.45, 46.5]
#        t     lat    lon    head tilt dist   cy
KEYS = [(0, 9.62, -71.5, 204, 62, .046, 1010), (4.45, 9.58, -71.5, 192, 59, .054, 1010), (4.46, 7, -72, 0, 4, 1.62, 1010), (7.4, 9, -72, 0, 8, 1.25, 1010), (11.3, 9.75, -71.55, 0, 28, .105, 1030), (14.97, 9.75, -71.55, 5, 32, .088, 1030),
        (14.98, 9.75, -71.5, -8, 24, .088, 1010), (24.5, 9.75, -71.5, 4, 27, .080, 1010), (28.44, 9.72, -71.5, 8, 20, .072, 1010),
        (28.45, 9.5, -71.5, 176, 46, .074, 960), (34.0, 9.4, -71.5, 184, 50, .070, 960), (40.0, 9.3, -71.5, 190, 55, .066, 960), (46.49, 9.4, -71.5, 200, 60, .060, 1080),
        (46.5, 9.9, -71.5, 183, 78.5, .080, 1010), (55.6, 9.75, -71.5, 178, 75, .058, 1010), (60.6, 9.6, -71.5, 170, 62, .048, 1010)]
#        film second, GMT hour of 3 October 2026
CLOCK = [(0, 3.2), (4.45, 3.2 + 4.45 * 4 / 3600), (4.46, 2.75), (14.97, 3.40), (14.98, -.55), (17.0, .7), (25.6, 6.6), (28.44, 7.1), (28.45, -1.9), (33.6, -.9), (40.8, 1.75), (44.0, 2.55), (46.49, 3.15), (46.5, 3.5), (60.7, 3.5 + 14.2 * 4 / 3600)]
def hour(t): x, y = zip(*CLOCK); return float(np.interp(t, x, y))
def e5(u): u = np.clip(u, 0, 1); return u * u * u * (u * (6 * u - 15) + 10)
def ss(t, a, b): return float(S.sm(t, a, b))
@lru_cache(None)
def path():
    n = N + 60; T = np.arange(n) / FPS; k = np.array(KEYS, float); k[:, 5] = np.log(k[:, 5]); i = np.clip(np.searchsorted(k[:, 0], T, "right") - 1, 0, len(k) - 2); u = (T - k[i, 0]) / (k[i + 1, 0] - k[i, 0]); big = np.abs(k[i + 1, 5] - k[i, 5]) > .8; e = np.where(big, e5(u) * .93 + np.clip(u, 0, 1) * .07, np.clip(u, 0, 1))[:, None]
    P = k[i, 1:] * (1 - e) + k[i + 1, 1:] * e; B = [0] + [int(math.ceil(c * FPS)) for c in CUTS] + [n]; return np.concatenate([gaussian_filter1d(P[a:b], 8, axis=0, mode="nearest") for a, b in zip(B, B[1:])])
def cam(t): f = min(int(round(t * FPS)), len(path()) - 1); la, lo, hd, ti, d, cy = path()[f]; return S.look(la, lo, hd, ti, math.exp(d), cy=cy)
def day(t): return float(ss(t, 28.4, 28.41) * (1 - ss(t, 32.2, 35.2))) if t > 28.45 else 0.
@lru_cache(None)
def hero(): return L.heroes(4.6, 14.9, hour, 5.0, 3), L.heroes(16.5, 25.6, hour, 5.5, 4), L.heroes(39.5, 46.4, hour, 4.5, 5)
def scaled(items, k): return [(a, b, c * k, d, e) for a, b, c, d, e in items] if k > .001 else []
def lit(t):
    if t < 4.46: return L.real(t + .02, 3.2, 4, .24)
    if t < 14.97: return L.lapse(t, hour, hero()[0])
    if t < 28.44: return scaled(L.lapse(t, hour, hero()[1]), 1 - ss(t, 25.2, 26.4))
    if t < 46.49: return scaled(L.lapse(t, hour, hero()[2]), ss(t, 39.5, 41.5))
    return L.real(t - 46.5, 3.5, 4, .24)
def farlit(t):
    """Across the Americas: every flash in its place, popping at the pace of the clock."""
    F = S.flashes(); h, r = hour(t), max((hour(t + .1) - hour(t - .1)) / .2, 2e-3); a, b = np.searchsorted(F[:, 0], [h - 1.0 * r, h]); d = (h - F[a:b, 0]) / r; steady = L.farlapse(h, .05, .045); return np.concatenate([steady, np.stack([F[a:b, 1], F[a:b, 2], L.env(d, .22) * L.st(F[a:b, 3]) * .30], 1)])
def frame(t, SS=1.25, scale=1.):
    c = cam(t); dist = math.sqrt(float(c[0] @ c[0])) - 1; mk = marks = None; cl = 1.
    if 14.98 <= t < 28.45: marks = L.marks(t, hour, -1); cl = 1 - .93 * ss(t, 24.6, 26.6)
    if 28.45 <= t < 46.5: cl = 1 - .72 * (1 - ss(t, 39.3, 42.0))
    gain = 1.08 if t < 4.46 else 1.35 if t > 46.5 else 1.0
    return S.render(c, hour(t), t, lit(t), farlit(t) if dist > .10 else None, marks, SS=SS, scale=scale, cl=cl, day=day(t), gain=gain, mk=1 if marks is None else (.42 + 1.35 * ss(t, 24.6, 26.4)), cities=.62 if marks is None else .62 * (1 - .75 * ss(t, 24.4, 26.2)))
def job(a): cv2.setNumThreads(1); return frame(*a)
if __name__ == "__main__":
    a = sys.argv[1:]; os.makedirs(OUTD, exist_ok=True)
    if a[0] == "--at":
        for t in map(float, a[2:]): cv2.imwrite(f"{OUTD}/t_{t:05.2f}.jpg", frame(t, 1.25, float(a[1]))[..., ::-1], [1, 93]); print(t, flush=True)
    if a[0] in ("--part", "--draft"):
        import imageio_ffmpeg; from multiprocessing import Pool
        i, n = int(a[1]), int(a[2]); sc = 1. if a[0] == "--part" else .5; w, h = int(1080 * sc), int(1920 * sc); fr = list(range(i, N, n)) if len(a) > 3 else list(range(N * i // n, N * (i + 1) // n))
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "13", "-pix_fmt", "yuv420p", f"{OUTD}/p{i:02d}.mp4"], stdin=subprocess.PIPE)
        S.puffs()
        with Pool(min(4, os.cpu_count())) as P:
            for k, im in enumerate(P.imap(job, [(f / FPS, 1.25 if sc == 1 else 1., sc) for f in fr])): p.stdin.write(im.tobytes()); (k % 10 == 0) and print(k, len(fr), flush=True)
        p.stdin.close(); assert p.wait() == 0
