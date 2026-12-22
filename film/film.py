"""film.py: the camera's one unbroken journey through New Year, and when each time zone turns gold.
    py film.py --at t t t   (half size, data/t_*.jpg)  |  py film.py --part i n OUT"""
import math, os, subprocess, sys
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro, Slerp
import sky as S
HERE = os.path.dirname(os.path.abspath(__file__)); FPS, END = 30, 66.886; N = int(END * FPS)
#       t     lat   lon   head tilt dist
CUTS = [5.39, 7.43]                       # two hard cuts: to Britain in the morning, and back
KEYS = [(0, 1.9, -157.36, -24, 30, 0.0088), (1.6, 1.9, -157.36, -20, 31, 0.0125), (5.38, 3.0, -158.0, -4, 16, 0.95), (5.4, 54.4, -3, 0, 38, 0.42), (7.42, 54.2, -3, 0, 35, 0.35), (7.44, 6, -160, -26, 18, 0.9), (10.55, 1.93, -157.36, -22, 40, 0.0165), (13.0, 1.93, -157.36, -10, 38, 0.0135), (15.6, 3, -165, 0, 20, 1.1), (20.2, 1, -165, 0, 20, 1.02), (23.7, -25, 135, 0, 28, 1.08), (28.3, -27, 133.5, 0, 34, 0.94), (30.3, -31.2, 127.6, -14, 50, 0.24), (32.9, -31.3, 127.4, -20, 52, 0.19), (35.0, 36.6, 137.8, 14, 46, 0.36), (39.0, 36.2, 137.2, 6, 49, 0.29), (41.364, 21.6, 79.6, 0, 32, 0.68), (43.664, 21.2, 79.4, 0, 34, 0.6), (45.38, 40.4, -3.7, 0, 36, 0.36), (48.88, 40.6, -3.6, 0, 39, 0.3), (50.23, 53.6, -2.6, 0, 40, 0.29), (52.886, 53.2, -2.0, 0, 43, 0.23), (54.386, 41.2, -74, -8, 46, 0.26), (55.786, 41, -74.4, -10, 48, 0.23), (58.386, -14.1, -170.4, -26, 52, 0.085), (60.886, -14.1, -170.4, -18, 54, 0.066), (62.986, 2, -157.4, -10, 54, 0.095), (66.886, 2, -157.4, 0, 56, 0.062)]
#      local midnight, GMT hours after 00:00 on 31 December : film second it turns gold
ON = [(10, 10.85), (10.25, 20.9), (11, 21.2), (12, 22.0), (13, 25.95), (13.5, 26.45), (14, 26.95), (14.5, 27.45), (15, 33.95), (15.25, 29.5), (16, 32.35), (17, 38.7), (17.5, 39.0), (18, 39.4), (18.25, 39.7), (18.5, 40.114), (19, 42.964), (19.5, 43.364), (20, 43.764), (20.5, 44.164), (21, 43.23), (22, 44.03), (23, 45.48), (24, 50.386), (25, 53.086), (26, 53.386), (27, 53.686), (27.5, 53.886), (28, 54.186), (29, 55.886), (30, 56.386), (31, 56.886), (32, 57.286), (33, 57.486), (33.5, 57.586), (34, 57.886), (35, 58.836), (36, 59.886), (99, 1000000.0)]
CLOCK = [(0, 10.05), (13, 10.3), (20, 11.4), (24, 13), (28.5, 16), (33, 16.2), (39.864, 18.5), (44.864, 21), (50.386, 24), (53.986, 24.6), (55.786, 26), (58.486, 35), (67.486, 35.2)]
def ez(u): u = np.clip(u, 0, 1); return u * u * u * (u * (6 * u - 15) + 10)
@lru_cache(None)
def path():
    """Eased moves joined and smoothed so the camera never quite stops and never jolts."""
    n = N + 60; T = np.arange(n) / FPS; k = np.array(KEYS, float); M = []
    for _, la, lo, hd, *_r in KEYS: e, no, u = S.enu(la, lo); h = math.radians(hd); fw = e * math.sin(h) + no * math.cos(h); M.append(np.stack([np.cross(fw, u), fw, u], 1))
    i = np.clip(np.searchsorted(k[:, 0], T, "right") - 1, 0, len(k) - 2); u = (T - k[i, 0]) / (k[i + 1, 0] - k[i, 0]); gap = np.array([math.acos(min(1, float(M[a][:, 2] @ M[a + 1][:, 2]))) for a in range(len(k) - 1)]); hold = gap < .012; e = np.where(hold[i], np.clip(u, 0, 1), ez(u) * .92 + np.clip(u, 0, 1) * .08)
    R = Slerp(np.arange(len(k)), Ro.from_matrix(np.array(M)))(np.clip(i + e, 0, len(k) - 1)).as_matrix(); lin = lambda c, f=lambda x: x: f(k[i, c]) * (1 - e) + f(k[i + 1, c]) * e; ti, di = lin(4), lin(5, np.log)
    ang = gap[i]; lift = np.where(hold[i], 0, np.clip(ang * .75, 0, 1.0) * np.sin(math.pi * np.clip(e, 0, 1)) ** 1.0); di = np.log(np.exp(di) + lift * .9); ti = ti * (1 - .55 * np.clip(lift, 0, 1))
    B = [0] + [int(math.ceil(c * FPS)) for c in CUTS] + [n]
    def g(a): return np.concatenate([gaussian_filter1d(a[p:q], 6.5, axis=0, mode="nearest") for p, q in zip(B, B[1:])])
    R = g(R.reshape(n, 9)).reshape(n, 3, 3); U, _, V = np.linalg.svd(R); return U @ V, g(ti), np.exp(g(di))
def cam(t):
    R, ti, di = path(); x = min(max(t, 0) * FPS + 1e-6, len(ti) - 1.001); a = int(x); f = x - a; f = 0 if any(a < c * FPS <= a + 1 for c in CUTS) else f; q = R[a] * (1 - f) + R[a + 1] * f; ti, di = ti[a] * (1 - f) + ti[a + 1] * f, di[a] * (1 - f) + di[a + 1] * f; rt, fw, u = (q[:, j] / np.linalg.norm(q[:, j]) for j in range(3)); s, c = math.sin(math.radians(ti)), math.cos(math.radians(ti))
    p = u + di * (c * u - s * fw); F = u - p; F /= np.linalg.norm(F); r_ = np.cross(F, fw * c + u * s); r_ /= np.linalg.norm(r_); return p, r_, np.cross(r_, F), F, S.W / 2 / math.tan(math.radians(18)), 1040
def hours(t): return float(np.interp(t, *zip(*CLOCK)))
def arrive(t):
    if t < CUTS[0]: t += 11.2                 # the opening shows Kiritimati already in 2027
    def f(mid): s = np.array([min((abs(m - a), b) for a, b in ON)[1] if m < 90 else 1e6 for m in mid]); d = t - s; return np.clip(d / .35, 0, 1), np.where(d < 0, 0, np.clip(d / .12, 0, 1) * np.exp(-np.maximum(d, 0) / .55))
    return f
def frame(t, SS=1.25, scale=1.): return S.frame(cam(t), hours(t), t, arrive(t), SS=SS, scale=scale)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--at":
        from PIL import Image
        for t in map(float, a[1:]): Image.fromarray(frame(t, 1.25, .6)).save(f"{HERE}/data/t_{t:05.2f}.jpg", quality=90)
    if a[0] == "--part":
        import imageio_ffmpeg; from multiprocessing import Pool
        i, n = int(a[1]), int(a[2]); f0 = int(os.environ.get('FROM', 0)); lo, hi = f0 + (N - f0) * i // n, f0 + (N - f0) * (i + 1) // n; os.makedirs(a[3], exist_ok=True)
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "13", "-pix_fmt", "yuv420p", f"{a[3]}/p{i:02d}.mp4"], stdin=subprocess.PIPE)
        with Pool(min(3, os.cpu_count())) as P:
            for k, im in enumerate(P.imap(frame, [f / FPS for f in range(lo, hi)])): p.stdin.write(im.tobytes()); (k % 10 == 0) and print(k, hi - lo, flush=True)
        p.stdin.close(); assert p.wait() == 0
