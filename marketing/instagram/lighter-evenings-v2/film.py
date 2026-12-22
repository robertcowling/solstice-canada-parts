"""film.py: the globe shots of the American evenings film, as clean plates. Few shots, each one slow drift in a single direction.

    py film.py --stills OUT SCALE SS t t t     look at frames
    py film.py --chunk I N OUT.mp4             one part, for the GitHub runners"""
import json, os, subprocess, sys
from datetime import date
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import earth as E  # noqa: E402
from earth import eye, orbit, project, pt, daynum, W, H  # noqa: E402
FPS = 30; X = .8                                               # X: a long, soft dissolve, centred on each cut
M = json.load(open(os.path.join(HERE, "voice/marks.json")))    # film seconds at which each thought starts
#      wide dusk  New York   Los Angeles  the Sun    same day  mornings  by February  the print
CUT = [0.0, M["ny"], M["la"], M["why"], M["day"], M["turn"], M["feb"], M["print"]]; SLIDE, LAST = 4, 7
PLATE_END = CUT[LAST] + X; N = int(round(PLATE_END * FPS))
D = lambda y, m, d: daynum(date(y, m, d))
D4, D8, D22, J4, J31 = D(2026, 12, 4), D(2026, 12, 8), D(2026, 12, 22), D(2027, 1, 4), D(2027, 1, 31); D1 = D8
NY, LA = (40.71, -74.01), (34.05, -118.24)
def ez(x): x = min(max(x, 0.), 1.); return x * x * (3 - 2 * x)
def ln(t, a, b): return min(max((t - a) / (b - a), 0.), 1.)
def soft(x): return 1 - (1 - x) ** 1.6
def when(i, t):
    """(day number, UTC minute) in shot i. UTC runs past midnight on the same day number. Eastern is UTC-5, Pacific UTC-8."""
    u = lambda f=.0, g=.0: ln(t, CUT[i] - .3 + f, CUT[i + 1] + .3 - g)
    if i == 0: return D22, 21 * 60 + 5 + 205 * u()             # dusk crosses the country: 4:05pm in New York to 4:30pm in Los Angeles
    if i == 1: return D8, 21 * 60 + 14 + 14.45 * soft(u(0, 1.2))
    if i == 2: return D4, 24 * 60 + 33 + 10.45 * soft(u(0, 1.0))
    if i == 3: return D22, 21 * 60 + 54 + 14 * u()          # the Sun low over the edge, clear of the words
    if i == 4: return D22, 17 * 60
    if i == 5: return J4, 12 * 60 + 6 + 14.45 * soft(u(0, 1.5))
    if i == 6: return J31, 21 * 60 + 40 + 205 * u()
O, EY = "orbit", "eye"
#    kind  region  from (lat, lon, heading, tilt, distance, fov, cy) or (lat, lon, height, azimuth, elevation, fov, cy)      to
CAM = {0: (O, "N", (37.5, -95.5, 0, 31, .74, 42, 1190), (37.8, -97.5, 0, 31, .70, 42, 1190)),
       1: (O, "N", (40.75, -74.9, -20, 46, .150, 38, 1080), (40.75, -74.5, -17, 46, .132, 38, 1080)),
       2: (O, "L", (34.35, -118.0, 14, 46, .150, 38, 1080), (34.25, -118.3, 11, 46, .132, 38, 1080)),
       3: (EY, "N", (42.6, -70.6, .060, 236, -13.5, 46, 900), (42.4, -71.0, .056, 236, -13.0, 46, 900)),
       5: (O, "N", (41.1, -73.8, 8, 46, .150, 38, 1080), (41.0, -74.0, 5, 46, .135, 38, 1080)),
       6: (O, "N", (37.8, -97.5, 0, 31, .70, 42, 1190), (37.5, -96.0, 0, 31, .74, 42, 1190))}
CLEAR = dict(grain=.003, lift=.25)
def scene(i, t):
    k, reg, a, b = CAM[i]; u = ln(t, CUT[i] - X / 2, CUT[i + 1] + X / 2); q = tuple(p + (r - p) * u for p, r in zip(a, b))      # one steady speed, no start or stop
    kw = dict(skyw=.42, glint=.42, seaq=330., wave=.25, lights=.4, tau=.030, deep=.30, expo=1.35, **CLEAR) if k == EY else dict(tau=.012, deep=.40, expo=1.45 if i in (0, 6) else 1.6, glint=.38, wave=.2, **CLEAR)
    return (orbit if k == O else eye)(*q), reg, kw
def plate(t, scale=1.0, SS=2):
    def one(i):
        if i == SLIDE: return np.zeros((int(H * scale), int(W * scale), 3), np.uint8)        # drawn in compose.py
        cam, reg, kw = scene(i, t); d, m = when(i, t); E.region(reg); return E.shade(cam, float(d), m, T=t, SS=SS, scale=scale, **kw)
    i = max(k for k in range(LAST) if CUT[k] <= t or k == 0)
    for k in range(1, LAST):
        if abs(t - CUT[k]) < X / 2:
            if SLIDE in (k - 1, k): return one(k if k - 1 == SLIDE else k - 1)                # compose.py makes this dissolve
            u = ez((t - CUT[k]) / X + .5); return np.clip(one(k - 1) * (1 - u) + one(k) * u, 0, 255).astype(np.uint8)
    return one(i)
def main():
    a = sys.argv
    if a[1] == "--stills":
        os.makedirs(a[2], exist_ok=True); sc, ss = float(a[3]), float(a[4])
        for t in a[5:]: Image.fromarray(plate(float(t), sc, ss)).save(os.path.join(a[2], f"p{float(t):05.2f}.png")); print(t, flush=True)
    if a[1] == "--chunk":
        import imageio_ffmpeg
        i, n = int(a[2]), int(a[3]); f0, f1 = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                              "-c:v", "libx264", "-preset", "medium", "-crf", "11", "-pix_fmt", "yuv444p", a[4]], stdin=subprocess.PIPE)
        for f in range(f0, f1):
            p.stdin.write(plate(f / FPS).tobytes())
            if (f - f0) % 10 == 0: print(f, f1, flush=True)
        p.stdin.close(); assert p.wait() == 0
if __name__ == "__main__": main()
