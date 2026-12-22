"""film.py: the camera's one unbroken journey through New Year, and when each time zone turns gold.
    py film.py --at t t t   (half size, data/t_*.jpg)  |  py film.py --part i n OUT"""
import math, os, subprocess, sys
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro, Slerp
import sky as S
HERE = os.path.dirname(os.path.abspath(__file__)); FPS, END = 30, 71.4; N = int(END * FPS)
#       t     lat   lon   head tilt dist
KEYS = [(0, 54.6, -3, 0, 40, .50), (4.7, 54.2, -3, 0, 34, .34), (6.9, 48, -85, 0, 12, 1.5), (9.5, 2, -157.4, -20, 56, .085), (13.0, 2, -157.4, -8, 54, .060), (15.6, 3, -165, 0, 20, 1.10), (20.2, 1, -165, 0, 20, 1.02),
        (23.7, -25, 135, 0, 28, 1.08), (28.3, -27, 133.5, 0, 34, .94), (30.3, -31.2, 127.6, -14, 50, .24), (32.9, -31.3, 127.4, -20, 52, .19), (35.0, 36.6, 137.8, 14, 46, .36), (39.0, 36.2, 137.2, 6, 49, .29),
        (41.0, 27.8, 85.4, 10, 58, .20), (44.9, 27.9, 86.2, 3, 61, .165), (47.0, 21.6, 79.6, 0, 32, .68), (49.3, 21.2, 79.4, 0, 34, .60), (51.0, 9.4, 40.2, 0, 34, .50), (52.8, 9.2, 40, 0, 37, .44), (54.6, 53.6, -2.6, 0, 40, .29), (57.4, 53.2, -2.0, 0, 43, .23),
        (58.9, 41.2, -74, -8, 46, .26), (60.3, 41, -74.4, -10, 48, .23), (62.9, -14.1, -170.4, -26, 52, .085), (65.4, -14.1, -170.4, -18, 54, .066), (67.5, 2, -157.4, -10, 54, .095), (71.4, 2, -157.4, 0, 56, .062)]
#      local midnight, GMT hours after 00:00 on 31 December : film second it turns gold
ON = [(10, 10.85), (10.25, 20.9), (11, 21.2), (12, 22.0), (13, 25.95), (13.5, 26.45), (14, 26.95), (14.5, 27.45), (15, 33.95), (15.25, 29.5), (16, 32.35), (17, 38.4), (17.5, 39.2), (18, 39.7), (18.25, 40.35), (18.5, 45.75), (19, 48.6), (19.5, 49.0), (20, 49.4), (20.5, 49.8), (21, 50.6), (22, 51.9), (23, 52.8),
      (24, 54.9), (25, 57.6), (26, 57.9), (27, 58.2), (27.5, 58.4), (28, 58.7), (29, 60.4), (30, 60.9), (31, 61.4), (32, 61.8), (33, 62.0), (33.5, 62.1), (34, 62.4), (35, 63.35), (36, 64.4), (99, 1e6)]
CLOCK = [(0, 10.0), (13, 10.2), (20, 11.4), (24, 13), (28.5, 16), (33, 16.2), (40, 18.25), (45.5, 18.5), (50.5, 21), (54.9, 24), (58.5, 24.6), (60.3, 26), (63, 35), (72, 35.2)]
def ez(u): u = np.clip(u, 0, 1); return u * u * u * (u * (6 * u - 15) + 10)
@lru_cache(None)
def path():
    """Eased moves joined and smoothed so the camera never quite stops and never jolts."""
    n = N + 60; T = np.arange(n) / FPS; k = np.array(KEYS, float); M = []
    for _, la, lo, hd, *_r in KEYS: e, no, u = S.enu(la, lo); h = math.radians(hd); fw = e * math.sin(h) + no * math.cos(h); M.append(np.stack([np.cross(fw, u), fw, u], 1))
    i = np.clip(np.searchsorted(k[:, 0], T, "right") - 1, 0, len(k) - 2); u = (T - k[i, 0]) / (k[i + 1, 0] - k[i, 0]); hold = np.array([Ro.from_matrix(M[a].T @ M[a + 1]).magnitude() < .06 for a in range(len(k) - 1)]); e = np.where(hold[i], np.clip(u, 0, 1), ez(u) * .92 + np.clip(u, 0, 1) * .08)
    R = Slerp(np.arange(len(k)), Ro.from_matrix(np.array(M)))(np.clip(i + e, 0, len(k) - 1)).as_matrix(); lin = lambda c, f=lambda x: x: f(k[i, c]) * (1 - e) + f(k[i + 1, c]) * e; ti, di = lin(4), lin(5, np.log)
    ang = np.array([Ro.from_matrix(M[a].T @ M[a + 1]).magnitude() for a in range(len(k) - 1)])[i]; lift = np.where(hold[i], 0, np.clip(ang * .75, 0, 1.0) * np.sin(math.pi * np.clip(e, 0, 1)) ** 1.0); di = np.log(np.exp(di) + lift * .9); ti = ti * (1 - .55 * np.clip(lift, 0, 1))
    g = lambda a: gaussian_filter1d(a, 6.5, axis=0, mode="nearest"); R = g(R.reshape(n, 9)).reshape(n, 3, 3); U, _, V = np.linalg.svd(R); return U @ V, g(ti), np.exp(g(di))
def cam(t):
    R, ti, di = path(); x = min(max(t, 0) * FPS, len(ti) - 1.001); a = int(x); f = x - a; q = R[a] * (1 - f) + R[a + 1] * f; ti, di = ti[a] * (1 - f) + ti[a + 1] * f, di[a] * (1 - f) + di[a + 1] * f; rt, fw, u = (q[:, j] / np.linalg.norm(q[:, j]) for j in range(3)); s, c = math.sin(math.radians(ti)), math.cos(math.radians(ti))
    p = u + di * (c * u - s * fw); F = u - p; F /= np.linalg.norm(F); r_ = np.cross(F, fw * c + u * s); r_ /= np.linalg.norm(r_); return p, r_, np.cross(r_, F), F, S.W / 2 / math.tan(math.radians(18)), 1040
def hours(t): return float(np.interp(t, *zip(*CLOCK)))
def arrive(t):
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
        i, n = int(a[1]), int(a[2]); lo, hi = N * i // n, N * (i + 1) // n; os.makedirs(a[3], exist_ok=True)
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "13", "-pix_fmt", "yuv420p", f"{a[3]}/p{i:02d}.mp4"], stdin=subprocess.PIPE)
        with Pool(min(3, os.cpu_count())) as P:
            for k, im in enumerate(P.imap(frame, [f / FPS for f in range(lo, hi)])): p.stdin.write(im.tobytes()); (k % 10 == 0) and print(k, hi - lo, flush=True)
        p.stdin.close(); assert p.wait() == 0
