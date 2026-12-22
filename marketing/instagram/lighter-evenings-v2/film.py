"""film.py: the globe shots of the recut, as clean plates. One flowing shot for each thought, about five seconds, cut on the phrase.

    py film.py --stills OUT SCALE SS t t t     look at frames
    py film.py --chunk I N OUT.mp4             one part, for the GitHub runners"""
import os, subprocess, sys, time
from datetime import date
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../v2"))
from earth import eye, orbit, project, pt, shade, daynum, W, H  # noqa: E402
FPS = 30; X = .5                                               # X: dissolve, centred on each cut
#      dusk sunset 22Dec 8am   sunrise noon slider light  Jan   bars  the print
CUT = [0.0, 3.9, 10.95, 15.1, 18.3, 24.5, 27.9, 33.85, 37.5, 43.4, 46.8]; SLIDE, LAST = 6, 10
PLATE_END = CUT[LAST] + X; N = int(round(PLATE_END * FPS))
D = lambda y, m, d: daynum(date(y, m, d))
D1, D13, D22, D30, J15, J31 = D(2026, 12, 1), D(2026, 12, 13), D(2026, 12, 22), D(2026, 12, 30), D(2027, 1, 15), D(2027, 1, 31)
LONDON = (51.507, -.128)
def ez(x): x = min(max(x, 0.), 1.); return x * x * (3 - 2 * x)
def ln(t, a, b): return min(max((t - a) / (b - a), 0.), 1.)
def soft(x): return 1 - (1 - x) ** 1.8                          # quick away, easing in at the end
def mix(a, b, u): return tuple(p + (q - p) * u for p, q in zip(a, b))
def when(i, t):
    """(day number, UTC minute) in shot i at film time t. The titles read their dates and clocks from here."""
    if i == 0: return D22, 15 * 60 + 32 + 82 * ln(t, -.3, 4.2)
    if i == 1: return D13, 15 * 60 + 33 + 18 * soft(ln(t, 3.7, 9.6))
    if i == 2: return D22, 15 * 60 + 44 + 10 * soft(ln(t, 10.8, 13.9))
    if i == 3: return D13 + 17 * ez(ln(t, 15.1, 17.7)), 8 * 60
    if i == 4: return D30, 7 * 60 + 46 + 20 * soft(ln(t, 18.2, 23.4))
    if i == 5: return D1, 720
    if i == 6: return D1 + 45 * ez(ln(t, 28.1, 33.0)), 720
    if i in (7, 8): return D13 + 49 * soft(ln(t, 33.9, 41.0)), 16 * 60 + 47
    if i == 9: return D30 + 32 * ez(ln(t, 43.5, 46.2)), 7 * 60 + 40
O, E = "orbit", "eye"
#    kind  from (lat, lon, heading, tilt, distance, fov, cy) or (lat, lon, height, azimuth, elevation, fov, cy)       to
CAM = {0: (O, (54.9, -4.0, -8, 46, .37, 34, 1130), (53.9, -2.8, 4, 42, .255, 34, 1130)),
       1: (E, (54.6, 6.4, .095, 236, -19.5, 46, 900), (53.3, 3.4, .031, 232, -9.3, 46, 900)),
       2: (O, (51.7, -1.5, 24, 49, .165, 38, 1080), (51.6, -.6, 8, 45, .120, 38, 1080)),
       3: (O, (54.1, -2.7, 12, 44, .32, 34, 1130), (53.5, -1.7, 2, 42, .255, 34, 1130)),
       4: (E, (54.7, -8.6, .095, 127, -19.5, 46, 900), (53.4, -5.6, .038, 131, -9.7, 46, 900)),
       5: (O, (52.4, -3.0, -12, 45, .225, 36, 1080), (53.1, -2.3, 3, 41, .265, 36, 1080)),
       7: (E, (54.4, 3.6, .036, 236, -9.8, 46, 900), (53.4, 2.0, .029, 238, -9.0, 46, 900)),
       8: (O, (54.7, -5.0, 10, 45, .36, 34, 1130), (52.5, -1.6, -8, 45, .175, 36, 1100)),
       9: (O, (54.0, -2.4, -6, 44, .32, 34, 1130), (53.6, -1.8, 4, 41, .26, 34, 1130))}
def scene(i, t):
    k, a, b = CAM[i]; u = (t - CUT[i]) / (CUT[i + 1] - CUT[i]); u = .75 * u + .25 * ez(u)
    clear = dict(grain=.003, lift=.25)                          # no veil: clean air, true darks, crisp ground
    return (orbit if k == O else eye)(*mix(a, b, u)), (dict(skyw=.42, glint=.42, seaq=330., tau=.030, deep=.30, expo=1.35, **clear) if k == E else dict(tau=.012, deep=.45, expo=1.55, glint=.38, wave=.45, **clear))
def plate(t, scale=1.0, SS=2):
    def one(i):
        if i == SLIDE: return np.zeros((int(H * scale), int(W * scale), 3), np.uint8)        # drawn in compose.py
        cam, kw = scene(i, t); d, m = when(i, t); return shade(cam, float(d), m, T=t, SS=SS, scale=scale, **kw)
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
