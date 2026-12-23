"""film.py: the Australia supermoon film's plates: the globe, the big Moon, and nightfall spreading west (towns are timed to an hour after sunset). No words here.
    py oz/film.py --stills OUT t t t   half size   |   py oz/film.py --part i n OUT"""
import queue  # noqa: F401  the built-in one, loaded first: this folder also holds a queue.py (it queues the post), which must never run from here
import json, math, os, subprocess, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..")]; import moonsky as S, moonball as B, sky_oz as Y  # noqa: E401,E402
FPS = 30; W, H = 1080, 1920; TOWN = json.load(open(os.path.join(HERE, "times_oz.json")))
TM = json.load(open(os.path.join(HERE, "times.json")))          # film seconds: hook, best, first and second spoken city, full, send, print, end
l1, l2, l3, l4, l5, l6 = (TM[k] for k in ("hook", "best", "first", "full", "send", "print")); PLATE = l6 + 1.0; N = int(round(PLATE * FPS))
# ---- five held shots, each with one slow drift, joined by dissolves. No pans, tilts or drops between them.
S.RISE = .8333; S.moon = lambda h: -S.sun(h - 1)                 # used only to time things: "up" = an hour after sunset
FADE = .9; DOWN = min(l3 - 1.35, TM["best_end"] + .1); CL = TM["clear"] - .25               # DOWN: the map arrives. CL: the state map arrives
CUT = [DOWN, l4 + .38, CL, l5 - .25]                             # where each dissolve is half way
SW = [TM["first"] + .15, TM["mid"] + .12, TM["second"] - .05]; ENDS = ("Brisbane", "Sydney", "Melbourne"); FROM = (33.0, 33.05)       # FROM: the hour when the map arrives. one unbroken march west, a city as each is named
h_ = lambda n: TOWN[n]["h"]; 
#        (lat, lon, heading, tilt, dist, lens shift) at the start and the end of each shot
SHOT = [((-33.0, 133.7, 0, 26, 1.02, 1330), (-32.6, 133.5, 0, 25.4, 1.00, 1330)), ((-27.5, 135.5, 0, 0, 1.09, 1030),) * 2, ((-30, 140, 4, 57, .82, 2500), (-30, 138.5, 4, 57, .81, 2500)), ((-27.5, 135.5, 0, 0, 1.09, 1030),) * 2, ((-30, 138, 6, 57, .82, 2500), (-30, 136.5, 6, 57, .81, 2500))]
SPAN = [(-FADE, CUT[0] + FADE), (CUT[0] - FADE, CUT[1] + FADE), (CUT[1] - FADE, CUT[2] + FADE), (CUT[2] - FADE, CUT[3] + FADE), (CUT[3] - FADE, PLATE + 1)]
def smooth(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)
def shot(t): return sum(t >= c for c in CUT)
def cam(t, k=None):
    k = shot(t) if k is None else k; a, b = SPAN[k]; u = min(max((t - a) / (b - a), 0), 1); A, B_ = SHOT[k]
    if k == 1: x = np.linspace(a, b, 240); v = S.sm(x, SW[0] - .8, SW[0] + 1.8) * (1 - S.sm(x, SW[-1] - 1.6, SW[-1] + .9)); u = float(np.interp(t, x, np.cumsum(v) / v.sum()))        # one unhurried drift west, easing in and out
    q = [p * (1 - u) + r * u for p, r in zip(A, B_)]; return S.orbit(*q[:5], cy=q[5])
def hours(t, k=None):
    k = shot(t) if k is None else k; a, b = SPAN[k]; u = min(max((t - a) / (b - a), 0), 1)
    if k == 1: return float(np.interp(t, [a, DOWN + .2, *SW, SW[-1] + .5, SW[-1] + 1.95, b], [*FROM, *(h_(n) for n in ENDS), h_("Adelaide"), h_("Perth"), h_("Perth") + .1]))
    return (32.85 + .5 * u, 0, 38.0 + .25 * u, 39.0, 38.6 + .25 * u)[k]
def ball(t, k):
    """x, y, radius, honey, turn of the face. Drawn far larger than life."""
    a, b = SPAN[k]; u = (t - a) / (b - a)
    if k == 0: return 540, 968 - 60 * (1 - (1 - min(max(t / b, 0), 1)) ** 2.2), 296 + 14 * u, .95 - .30 * u, -52
    if k in (2, 4): return 540, 1052 - 14 * u, (388 if k == 2 else 396) + 8 * u, .26 - .14 * u, -52 - 3 * u
def one(t, k, SS, scale):
    c = cam(t, k); b = ball(t, k); im = Y.frame(c, hours(t, k), t, SS=SS, scale=scale, lights=.30 if k == 3 else 1.)
    if b is None: return im.astype(np.float32)
    x, y, r, tint, roll = (float(v) for v in b); return B.draw(im, x * scale, y * scale, r * scale, tint=tint, glow=1.0, mask=1 - S.mask(c, 1., scale), roll=roll)
def mix(t):
    """The shot, the one it is dissolving into, and how far through."""
    for i, c in enumerate(CUT):
        if abs(t - c) < FADE / 2: return i, i + 1, smooth((t - c) / FADE + .5)
    return shot(t), None, 0.
def frame(t, SS=1.25, scale=1.):
    i, j, u = mix(t); im = one(t, i, SS, scale)
    if j is not None: im = im * (1 - u) + one(t, j, SS, scale) * u
    return np.clip(im + .5, 0, 255).astype(np.uint8)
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
