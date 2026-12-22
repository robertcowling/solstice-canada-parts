"""film.py: the globe scenes of the lighter-evenings Reel, as clean plates (no words on them).

    py film.py --stills OUT [SCALE SS] t t t     look at frames
    py film.py --chunk I N OUT.mp4               one part, for the GitHub runners
compose.py adds the titles, the print and the sound. Everything here is timed to the existing voice take."""
import os, subprocess, sys, time
from datetime import date, timedelta
import numpy as np
from PIL import Image
from earth import eye, orbit, project, pt, shade, sun_vec, daynum, W, H
FPS = 30
# scene starts in film seconds (voice/words.json + 0.6 s)
CUT = [0.0, 4.35, 11.40, 15.75, 19.02, 25.45, 34.85, 44.65, 48.35]; X = .5           # X: cross-dissolve, centred on each cut
PLATE_END = CUT[8] + X; N = int(round(PLATE_END * FPS))
D = lambda y, m, d: daynum(date(y, m, d))
D1, D13, D22, D30, J15, J31 = D(2026, 12, 1), D(2026, 12, 13), D(2026, 12, 22), D(2026, 12, 30), D(2027, 1, 15), D(2027, 1, 31)
LONDON = (51.507, -.128)
def ez(x): x = min(max(x, 0.), 1.); return x * x * (3 - 2 * x)
def mix(a, b, u): return tuple(p + (q - p) * u for p, q in zip(a, b))
def go(t, t0, t1, a, b): return a + (b - a) * ez((t - t0) / (t1 - t0))

def when(i, t):
    """(day number, UTC minute) shown in scene i at film time t. The titles read their dates and clocks from here."""
    if i == 0: return D22, 15 * 60 + 33 + 84 * t / 4.6
    if i == 1: return D13, go(t, 4.1, 9.4, 15 * 60 + 21, 15 * 60 + 51)
    if i == 2: return D22, go(t, 11.2, 13.8, 15 * 60 + 30, 15 * 60 + 54)
    if i == 3: return go(t, 16.0, 18.7, D13, D30), 8 * 60
    if i == 4: return D30, go(t, 18.8, 23.0, 7 * 60 + 40, 8 * 60 + 6)
    if i == 5: return go(t, 26.6, 32.9, D1, J15), 720
    if i == 6: return go(t, 36.0, 41.5, D13, J31), 16 * 60 + 47
    if i == 7: return go(t, 44.9, 47.0, D30, J31), 7 * 60 + 40

def scene(i, t):
    u = (t - CUT[i]) / (CUT[i + 1] - CUT[i]); kw = {}
    if i == 0: cam = orbit(*mix((54.9, -3.6, -6, 44, .34, 34, 1130), (54.4, -3.0, 3, 42, .285, 34, 1130), u))
    if i == 1: cam = eye(*mix((54.4, 5.5, .040, 232, -10.2, 46, 900), (54.0, 4.6, .034, 232, -9.6, 46, 900), u)); kw = dict(skyw=.42, glint=.55, seaq=330.)
    if i == 2: cam = orbit(*mix((51.75, -.5, -4, 44, .150, 38, 1080), (51.7, -.4, 4, 42, .128, 38, 1080), u))
    if i == 3: cam = orbit(*mix((54.0, -2.2, 6, 43, .30, 34, 1130), (53.7, -1.8, 0, 42, .275, 34, 1130), u))
    if i == 4: cam = eye(*mix((54.3, -7.4, .048, 132, -10.6, 46, 900), (53.9, -6.6, .042, 131, -10, 46, 900), u)); kw = dict(skyw=.42, glint=.55, seaq=330.)
    if i == 5:
        cam = eye(*mix((61.5, 2.2, .0115, 182.7, 1.7, 22.5, 960), (61.2, 2.0, .011, 182.2, 1.7, 21, 960), u)); d = when(5, t)[0]
        gh = [k for k in (0, 9, 18, 27, 36) if D1 + k < d - 2.5]
        kw = dict(skyw=.50, skyk=.50, ghosts=[(sun_vec(D1 + k, 720), min(1., (d - 2.5 - D1 - k) / 1.5) * .85) for k in gh], expo=1.0, sun_disc=.75, glint=.42, seaq=700., tint=(1.02, .74, .68))
    if i == 6: cam = orbit(*mix((54.5, -4.2, 4, 43, .325, 34, 1130), (54.1, -3.8, -3, 42, .285, 34, 1130), u))
    if i == 7: cam = orbit(*mix((54.0, -2.4, -4, 43, .30, 34, 1130), (53.8, -2.0, 1, 42, .285, 34, 1130), u))
    return cam, kw
def plate(t, scale=1.0, SS=2):
    def one(i): cam, kw = scene(i, t); d, m = when(i, t); return shade(cam, float(d), m, T=t, SS=SS, scale=scale, **kw)
    i = max(k for k in range(8) if CUT[k] <= t or k == 0)
    for k in range(1, 8):
        if abs(t - CUT[k]) < X / 2:
            u = ez((t - CUT[k]) / X + .5); return np.clip(one(k - 1) * (1 - u) + one(k) * u, 0, 255).astype(np.uint8)
    return one(i)
def main():
    a = sys.argv
    if a[1] == "--stills":
        os.makedirs(a[2], exist_ok=True); sc, ss = float(a[3]), float(a[4])
        for t in a[5:]:
            t0 = time.time(); Image.fromarray(plate(float(t), sc, ss)).save(os.path.join(a[2], f"p{float(t):05.2f}.png")); print(t, round(time.time() - t0, 1), flush=True)
    if a[1] == "--chunk":
        import imageio_ffmpeg
        i, n = int(a[2]), int(a[3]); f0, f1 = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                              "-c:v", "libx264", "-preset", "medium", "-crf", "11", "-pix_fmt", "yuv444p", a[4]], stdin=subprocess.PIPE)
        t0 = time.time()
        for f in range(f0, f1):
            p.stdin.write(plate(f / FPS).tobytes())
            if (f - f0) % 10 == 0: print(f, f1, round(time.time() - t0), flush=True)
        p.stdin.close(); assert p.wait() == 0
if __name__ == "__main__": main()
