"""film.py: the globe shots of the recut, as clean plates. One new picture about every three seconds, each cut on a phrase.

    py film.py --stills OUT SCALE SS t t t     look at frames
    py film.py --chunk I N OUT.mp4             one part, for the GitHub runners"""
import os, subprocess, sys, time
from datetime import date
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../v2"))
from earth import eye, orbit, project, pt, shade, daynum, W, H  # noqa: E402
FPS = 30; X = .3                                               # X: dissolve, centred on each cut
#       0    1     2    3    4      5      6     7     8      9     10    11    12     13 = the print
CUT = [0.0, 3.35, 5.9, 9.5, 12.95, 15.75, 18.2, 21.1, 24.05, 29.35, 32.5, 35.0, 37.65, 40.6]; SLIDE, LAST = 8, 13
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
    if i == 0: return D22, 15 * 60 + 25 + 100 * ln(t, -.3, 3.6)
    if i in (1, 2): return D13, 15 * 60 + 21 + 30 * soft(ln(t, 3.3, 8.45))
    if i == 3: return D22, 15 * 60 + 36 + 18 * soft(ln(t, 9.4, 11.5))
    if i == 4: return D13 + 17 * ez(ln(t, 13.1, 15.1)), 8 * 60
    if i in (5, 6): return D30, 7 * 60 + 36 + 30 * soft(ln(t, 15.7, 20.1))
    if i == 7: return D1, 720
    if i == 8: return D1 + 45 * ez(ln(t, 24.3, 28.5)), 720
    if i in (9, 10): return D13 + 49 * ln(t, 29.6, 34.6), 16 * 60 + 47
    if i == 11: return J31, 16 * 60 + 47
    if i == 12: return D30 + 32 * ez(ln(t, 37.8, 39.6)), 7 * 60 + 40
O, E = "orbit", "eye"
#    kind  from (lat, lon, heading, tilt, distance, fov, cy) or (lat, lon, height, azimuth, elevation, fov, cy)       to
CAM = {0: (O, (54.9, -4.2, -10, 47, .40, 34, 1130), (53.6, -2.4, 6, 41, .235, 34, 1130)),
       1: (O, (51.75, -.2, -78, 60, .085, 40, 1060), (51.6, -.5, -66, 56, .058, 40, 1060)),
       2: (E, (54.2, 5.2, .040, 232, -10.4, 46, 900), (53.3, 3.4, .030, 232, -9.2, 46, 900)),
       3: (O, (51.7, -1.6, 28, 50, .165, 38, 1080), (51.6, -.6, 8, 45, .115, 38, 1080)),
       4: (O, (54.2, -2.8, 14, 44, .33, 34, 1130), (53.3, -1.4, 0, 41, .235, 34, 1130)),
       5: (O, (52.6, -2.6, 118, 62, .11, 40, 1080), (51.9, -1.0, 104, 60, .078, 40, 1080)),
       6: (E, (54.3, -7.4, .048, 132, -10.6, 46, 900), (53.4, -5.6, .038, 131, -9.6, 46, 900)),
       7: (O, (52.2, -3.2, -16, 46, .22, 36, 1080), (53.2, -2.2, 4, 40, .27, 36, 1080)),
       9: (E, (54.4, 3.6, .036, 236, -9.8, 46, 900), (53.4, 2.0, .029, 238, -9.0, 46, 900)),
       10: (O, (54.6, -5.0, 10, 45, .36, 34, 1130), (53.8, -3.2, -4, 41, .26, 34, 1130)),
       11: (O, (51.75, .4, -40, 58, .10, 40, 1080), (51.6, -.1, -24, 52, .075, 40, 1080)),
       12: (O, (54.0, -2.4, -6, 44, .32, 34, 1130), (53.6, -1.8, 4, 41, .26, 34, 1130))}
def scene(i, t):
    k, a, b = CAM[i]; u = (t - CUT[i]) / (CUT[i + 1] - CUT[i]); u = .75 * u + .25 * ez(u)
    return (orbit if k == O else eye)(*mix(a, b, u)), (dict(skyw=.42, glint=.42, seaq=330.) if k == E else dict(seaq=700.) if i in (1, 5, 11) else {})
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
