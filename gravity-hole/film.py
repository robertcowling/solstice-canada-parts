"""film.py: "South of India, the sea drops by more than a hundred metres." The real geoid, stretched 10,000 times, then shown as it really is, then cut open.
py film.py --stills OUT.jpg t t .. | --one OUT.jpg t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
cv2.setNumThreads(int(os.environ.get("CVT", 3))); HERE, W, H, FPS, f, A, S = G.HERE, G.W, G.H, 30, np.float32, G.A, G.S
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); END = M["nobody"] + .05
GOLD, PAPER, ICE, ROSE, HOT = (255, 216, 146), (250, 247, 240), (160, 204, 255), (255, 178, 140), (255, 190, 104); LA, LO = G.HOLE; X10 = 10000.; DEEP = -106.9
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after - .01)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.35, o=.35): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
def text(im, xy, s, size, col=PAPER, a=1., anchor="mm", face="Inter-Bold", sh=.85):
    if a <= .01 or not s: return
    ft = font(face, size); w, h = int(ft.getlength(s)) + 120, int(size * 1.6) + 90; x, y = xy; ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]; m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m")
    fx, fy = x - ax, y - h / 2; ix, iy = math.floor(fx), math.floor(fy); m = cv2.warpAffine(np.asarray(m), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f) / 255
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.6) * 1.6 + cv2.GaussianBlur(m, (0, 0), 14) * 1.5, 0, 1) * sh; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; k = s1[q][..., None] * a; r *= 1 - k; r += k * A(9, 7, 22) * .8; m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
def title(im, L, a, y=286, size=104, step=112):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=.9)
def lay(): return np.zeros((H * 2, W * 2, 3), np.uint8)
def add(im, l, blur=0., gain=1.):
    l = cv2.resize(l, (W, H), interpolation=cv2.INTER_AREA).astype(f) * gain; im += (l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.4 if blur else 0)) * (1 - im / 330).clip(.12, 1)
def seg(l, x, y, k, col, w):
    for i in range(len(x) - 1):
        c = (k[i] + k[i + 1]) / 2
        if c > .015 and -200 < x[i] < W + 200 and -200 < y[i] < H + 200 and -200 < x[i + 1] < W + 200 and -200 < y[i + 1] < H + 200: cv2.line(l, (int(x[i] * 32), int(y[i] * 32)), (int(x[i + 1] * 32), int(y[i + 1] * 32)), tuple(int(min(v * c, 255)) for v in col), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
def glow(im, x, y, r, col, a, big=2.6):
    k = int(r * big * 2.4) + 2; x0, x1, y0, y1 = max(0, int(x - k)), min(W, int(x + k)), max(0, int(y - k)), min(H, int(y + k))
    if x1 <= x0 or y1 <= y0 or a <= .01: return
    Yy, Xx = np.ogrid[y0:y1, x0:x1]; d = np.hypot(Xx + .5 - x, Yy + .5 - y); s = im[y0:y1, x0:x1]; s += (np.exp(-(d / (r * big)) ** 2) * .55 * a)[..., None] * A(*col); c = (np.clip(r - d + .5, 0, 1) * a)[..., None]; s *= 1 - c; s += c * A(255, 248, 232)
# ---------- the flight: seconds -> lat, lon, distance, height on screen, tilt, bearing
B = M; T_ST, T_IN, T_SA, T_GU, T_TR, T_WHY, T_PU, T_WK, T_ID, T_SEND = (M[k] for k in ("statue", "india", "sail", "guinea", "true", "why", "pull", "weaker", "idea", "send")); T_REAL = word("this", T_TR)
KEY = [(0, 1.5, 79.5, 1.16, 900, 54, -4), (M["hook_end"], 3.0, 79, .94, 900, 56, 0), (T_ST + 1.5, LA, LO, .52, 800, 54, 0), (M["statue_end"], LA, LO, .50, 800, 53, 5), (T_IN + 1.3, 5.5, 78.5, .98, 880, 38, 3), (M["india_end"], 5.5, 78.5, .94, 880, 36, 0),
       (T_SA + 1.4, 1, 82, .95, 900, 52, 8), (T_GU + .2, -2, 96, 1.12, 910, 50, 12), (M["guinea_end"] - .9, -5, 143, 1.24, 930, 48, 0), (T_REAL - .2, -1, 118, 1.75, 960, 36, 0), (T_REAL + 1.7, 4, 92, 1.95, 960, 26, 0), (T_WHY, 5, 88, 1.85, 960, 26, 0),
       (T_PU + .6, -2, 128, 1.55, 930, 40, 0), (T_PU + 2.6, -3, 134, 1.45, 930, 42, 0), (M["pull_end"] - .8, 2, 82, 1.22, 910, 50, 0), (M["weaker_end"] - .4, 3.6, 79, 1.0, 900, 58, 0), (T_ID + 2.6, LA, LO, 1.16, 730, 81, 0), (M["idea_end"], LA, LO, 1.10, 730, 81, 0), (T_SEND + 1.5, 2, 81, 1.35, 940, 50, 0), (END + .6, 2, 82, 1.6, 940, 44, 0)]
@lru_cache(None)
def spline():
    from scipy.interpolate import PchipInterpolator
    k = np.array(KEY, float); assert (np.diff(k[:, 0]) > .2).all(), np.diff(k[:, 0]); k[:, 3] = np.log(k[:, 3]); return PchipInterpolator(k[:, 0], k[:, 1:]), k[0, 0], k[-1, 0]
def flight(t):
    p, a, b = spline(); g = np.linspace(-.6, .6, 13); w = np.exp(-(g / .34) ** 2); v = (np.stack([p(np.clip(t + x, a, b)) for x in g]) * w[:, None]).sum(0) / w.sum(); v[2] = math.exp(v[2]); return v
T_GR = word('gravity', T_WHY)
def stretch(t): return X10 * (1 - ez(t, T_REAL - .75, T_REAL + .95) * (1 - ez(t, T_GR - .1, T_PU + .9)))
def cutoff(t): k = ez(t, T_ID - .1, T_ID + 2.3) * (1 - ez(t, T_SEND - .1, T_SEND + 1.3)); return 9. if k < .002 else 1.16 * (1 - k)
# ---------- the voyage
@lru_cache(None)
def route():
    P = np.array([(7, 60), (5.4, 69), (LA, LO), (1.5, 88), (-5.5, 97), (-9.8, 107), (-11.0, 118), (-11.2, 129), (-10.3, 141.9), (-11.6, 148), (-11.4, 153.5), (-8.2, 154.0), (-5.42, 150.6)], float); from scipy.interpolate import PchipInterpolator
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.linspace(0, d[-1], 700); s = PchipInterpolator(d, P)(q); return s[:, 0], s[:, 1], np.interp(d[2], q, np.arange(700)) / 699
def ship(im, cam, t, X, a, dep):
    """a gold track over the sea, its head the ship; returns the height of the sea under it"""
    la, lo, mid = route(); u = np.interp(t, [T_SA - .1, T_GU + .1, M["guinea_end"] - .5], [.0, mid + .02, 1.]); u = max(u, 0); n = 699 * u; i = max(int(n), 1); j = np.arange(max(0, i - 420), i + 1); y0, x0 = np.interp(n, np.arange(700), la), np.interp(n, np.arange(700), lo); h = float(G.geoid(y0, x0)[0])
    if a > .01:
        a1, o1 = np.r_[la[j], y0], np.r_[lo[j], x0]; x, y, d, v = cam.project(G.vec(a1, o1, G.up(a1, o1, X, 1.2))); ix, iy = np.clip(x, 0, W - 1).astype(int), np.clip(y, 0, H - 1).astype(int); v = v & (d < dep[iy, ix] + .03); k = np.linspace(0, 1, len(x)) ** 1.1 * v
        l = lay(); seg(l, x, y, k, (255, 206, 128), 4.2); add(im, l, 7, a); v[-1] and glow(im, x[-1], y[-1], 9, GOLD, a, 4.)
    return h
# ---------- the statue, true to scale against the depth of the dip
@lru_cache(None)
def lady():
    p = cv2.imread(f"{HERE}/data/liberty.png", -1).astype(f); r = p[..., 2::-1]; al = p[..., 3:] / 255; y = np.linspace(0, 1, r.shape[0], dtype=f)[:, None, None]; r = (r - 128) * 1.12 + 122; r = r * (A(1.04, .98, 1.10) * (1 - y) + A(.60, .58, .95) * y) + A(6, 4, 16); return np.dstack([r * al, al * 255])
def statue(im, cam, X, a, grow):
    if a <= .01: return
    x0, y0, _ = cam.at(LA, LO, float(G.up(LA, LO, X)[0])); x1, y1, _ = cam.at(LA, LO, float(G.up(LA, LO, X, 92.99 * grow)[0])); p = lady(); h = max(y0 - y1, 4); k = h / p.shape[0]; w = p.shape[1] * k; q = cv2.resize(p, None, fx=min(k * 2, 1), fy=min(k * 2, 1), interpolation=cv2.INTER_AREA) if k < .5 else p; s = k * p.shape[0] / q.shape[0]
    sh = np.zeros((H, W), f); cv2.ellipse(sh, (int(x0 * 16), int((y0 - 3) * 16)), (int(w * .56 * 16), int(w * .16 * 16)), 0, 0, 360, 1., -1, cv2.LINE_AA, 4); im *= 1 - cv2.GaussianBlur(sh, (0, 0), 14)[..., None] * .6 * a
    o = cv2.warpAffine(q, np.float32([[s, 0, x0 - w * .48], [0, s, y0 - h]]), (W, H), flags=cv2.INTER_LINEAR); al = o[..., 3:] / 255 * a; im *= 1 - al; im += o[..., :3] * a; return x0, y0, y1
def level(im, cam, X, a):
    """where the sea would sit on a perfectly smooth Earth, and a measure down to the floor of the dip"""
    if a <= .01: return
    l = lay(); lo = np.linspace(LO - 17, LO + 17, 121); x, y, _, _ = cam.project(G.vec(np.full_like(lo, LA), lo, 0.)); k = np.sin(np.linspace(0, np.pi, 121)) ** .45 * (np.arange(121) % 6 < 4); seg(l, x, y, k, (255, 216, 146), 2.6)
    q = np.linspace(0, 1, 30); lo2 = LO + 4.2; x2, y2, _, _ = cam.project(G.vec(np.full(30, LA), np.full(30, lo2), (DEEP * X / G.RE) * q)); seg(l, x2, y2, np.ones(30), (255, 216, 146), 2.6)
    for e in (0, -1): cv2.line(l, (int((x2[e] - 13) * 2), int(y2[e] * 2)), (int((x2[e] + 13) * 2), int(y2[e] * 2)), (255, 216, 146), 5, cv2.LINE_AA)
    add(im, l, 4, a); text(im, (x2[15] + 24, y2[15]), "107 m", 62, GOLD, a, "l", sh=1.); return x, y
# ---------- words
def phrases():
    """captions from the voice itself: break at every stop, and long runs in two"""
    o, g = [], []
    for i, (a, b, w) in enumerate(WORDS):
        g.append((a, b, w)); s = " ".join(x[2] for x in g); nx = WORDS[i + 1] if i + 1 < len(WORDS) else None
        if w[-1] in ".?!" or (w[-1] == "," and len(s) > 9) or nx is None or (len(s) + 1 + len(nx[2]) > 27): o.append([g[0][0], g[-1][1], s]); g = []
    i = 1
    while i < len(o):                                                # no word left alone on a line
        p, s = o[i - 1][2], o[i][2]
        if len(s) < 8 and p[-1] not in ".?!," and len(p) + len(s) < 34: o[i - 1] = [o[i - 1][0], o[i][1], p + " " + s]; o.pop(i)
        else: i += 1
    return [(a, o[i + 1][0] if i + 1 < len(o) else 999, b, s) for i, (a, b, s) in enumerate(o)]
PH = phrases()
def caption(im, t, y=1484):
    for a, n, e, s in PH:
        if a < M["statue"] - .1 or a >= M["send"] - .1: continue     # the title says these
        b = min(n, e + .55)
        if a - .06 <= t < b - .06: k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, 54, PAPER, k, sh=1.)
def shade(im, lo=.62): Y = np.linspace(0, 1, H, dtype=f)[:, None, None]; im *= 1 - (.42 * np.clip((.30 - Y) / .30, 0, 1) + lo * np.clip((Y - .68) / .22, 0, 1))
def tag(im, cam, X, la, lo, s, size, col, a, dx=0, dy=0, anchor="m", face="Gloock-Regular"):
    x, y, v = cam.at(la, lo, float(G.up(la, lo, X)[0]))
    a *= float(S(W - 60 - x - dx - font(face, size).getlength(s) / 2, 0, 70))                     # never cut by the edge
    if v and a > .01: text(im, (x + dx, y + dy), s, size, col, a, anchor, face=face, sh=1.)
def cutface(im, cam, an, r, s, size, col, a, anchor="m"):
    """a label on the cut: an is the angle east of the dip, r how far from the centre"""
    p = (G.PU * math.cos(an) + G.PE * math.sin(an)) * r; x, y, _, _ = cam.project(p[None]); text(im, (float(x[0]), float(y[0])), s, size, col, a, anchor, sh=1.)
def scene(t):
    la, lo, dist, cy, tilt, head = flight(t); cam = G.Cam(la, lo, dist, cy, tilt, head, 36.); X = stretch(t); q = X / X10; off = cutoff(t); T_SANK, T_PL, T_LT = word("sank", T_ID), word("stirred", T_ID), word("lighter", T_ID)
    rim = win(t, T_IN + .2, T_SA + .5, .8, .6); im, dep = G.earth(cam, X=X, off=off, tm=t, rings=S(q, .02, .5), rim=rim, tint=float(q), slab=ez(t, T_SANK - .9, T_SANK + 2.4), plume=max(0., min(1., (t - T_PL + .2) / 3.4)))
    # the statue on the floor of the dip
    st = win(t, T_ST + .35, T_IN + .5, .5, .5); level(im, cam, X, win(t, T_ST + .2, T_IN + .3, .6, .4)); statue(im, cam, X, st, .15 + .85 * ez(t, T_ST + .35, T_ST + 1.6))
    v = win(t, T_SA - .1, T_TR + .7, .4, .6); h = ship(im, cam, t, X, v, dep); shade(im)
    # titles
    title(im, (("South of India,", PAPER), ("the sea drops", PAPER), ("over 100 metres", GOLD)), 1 - ez(t, T_ST - .25, T_ST + .1), 270, 108, 118)
    title(im, (("The Statue of Liberty", PAPER), ("would fit inside", GOLD)), win(t, T_ST + .12, T_IN - .05), 286, 98, 112)
    title(im, (("Almost as big", PAPER), ("as India", GOLD)), win(t, T_IN + .02, T_SA - .05), 286, 116, 120); title(im, (("You'd never", PAPER), ("feel it", GOLD)), win(t, T_SA + .02, T_GU - .02), 286, 116, 120)
    k = win(t, T_GU + .05, T_TR - .05); title(im, (("Sea level here", PAPER), (f"{'+' if h > 0 else chr(8722)}{abs(h):.0f} m", ROSE if h > 0 else ICE)), k, 286, 92, 138)
    title(im, (("Stretched", PAPER), ("10,000 times", GOLD)), win(t, T_TR + .02, T_REAL - .02), 286, 116, 120); title(im, (("What it really", PAPER), ("looks like", GOLD)), win(t, T_REAL + .02, T_WHY - .05), 286, 116, 120)
    g_ = word("gravity", T_WHY); title(im, (("So why?", PAPER),), win(t, T_WHY + .02, g_ - .02, .3, .2), 330, 140); title(im, (("Gravity isn't", PAPER), ("the same everywhere", GOLD)), win(t, g_, T_WK - .05), 286, 94, 108)
    title(im, (("Why weaker", PAPER), ("here?", GOLD)), win(t, T_WK + .02, T_ID - .05), 286, 120, 124); title(im, (("One idea:", PAPER), ("a lost ocean", ICE)), win(t, T_ID + .02, T_PL - .05), 286, 116, 120); title(im, (("Hot, light rock", HOT), ("pulls less", PAPER)), win(t, T_PL, T_SEND - .05), 286, 112, 118)
    title(im, (("Send this to someone", PAPER), ("who thinks the sea", PAPER), ("is flat", GOLD)), win(t, T_SEND + .02, END + .4), 262, 94, 106)
    # names on the globe
    e = 1 - ez(t, T_ST - .2, T_ST + .2); tag(im, cam, X, 17.5, 77.5, "India", 74, PAPER, e); tag(im, cam, X, 17.5, 77.5, "India", 84, PAPER, win(t, T_IN + .5, T_SA + .1)); tag(im, cam, X, 1.5, 78.5, "the dip", 62, GOLD, win(t, T_IN + .7, T_SA + .1), dy=0)
    p = win(t, T_ST + 1.4, T_IN + .1)
    if p > .01: x, y, _ = cam.at(LA, LO, float(G.up(LA, LO, X, 55.)[0])); text(im, (x - 118, y), "93 m", 62, PAPER, p, "r", sh=1.); x, y, _ = cam.at(LA, LO, 0.); text(im, (x, y - 40), "sea level on a perfectly smooth Earth", 34, GOLD, p, sh=1.)
    tag(im, cam, X, -4.6, 140.5, "New Guinea", 68, PAPER, win(t, T_GU + .9, T_TR + .3), dy=-56); tag(im, cam, X, 18, 77.5, "India", 66, PAPER, win(t, T_REAL + .5, T_GR + .1))
    s1, s2 = word("piles", T_PU), word("sinks", T_PU); tag(im, cam, X, 2.5, 140, "Stronger", 84, PAPER, win(t, word("stronger", T_PU) - .1, word("where", s1) + .5)); tag(im, cam, X, LA - 3, LO, "Weaker", 84, PAPER, win(t, word("weaker", T_PU) - .1, T_WK + 1.6))
    # names on the cut
    c = win(t, T_ID + 2.3, T_SEND + .1, .6, .4); cutface(im, cam, .272, .775, "old sea floor", 44, ICE, c * ez(t, T_SANK + .7, T_SANK + 1.4), "r"); cutface(im, cam, -.27, .70, "hot rock", 48, HOT, c * ez(t, T_PL + .9, T_PL + 1.5), "r"); cutface(im, cam, 0, .475, "Earth's core", 44, (92, 34, 24), 0.)
    x, y, _ = cam.at(LA, LO, float(G.up(LA, LO, X)[0])); text(im, (x, y - 178), "the dip", 58, PAPER, c * .98, face="Gloock-Regular", sh=1.)
    text(im, (W / 2, 1404), "What lies below is drawn, and simplified.", 27, PAPER, .9 * c, sh=1.); text(im, (W / 2, 1404), "Height stretched 10,000 times", 27, PAPER, .85 * (1 - ez(t, T_REAL - .8, T_REAL - .4) * (1 - ez(t, T_PU + .7, T_PU + 1.1))) * ez(t, .2, .7) * (1 - c), sh=1.); text(im, (W / 2, 1404), "True shape: nothing stretched", 27, PAPER, .9 * win(t, T_REAL + .7, T_GR + .1), sh=1.)
    return im
CRED = "Sea height: EGM2008 geoid, NGA, against the smooth WGS84 Earth."
def finish(im, t):
    im = np.clip(im, 0, None); hi = np.clip(im - 205, 0, None); im = im + cv2.GaussianBlur(hi, (0, 0), 8) * .28; im = 255 * (1 - np.exp(-im / 255 * 1.45)) / (1 - math.exp(-1.45)); n = np.random.default_rng(int(t * 30) % 7).normal(0, .9, (H, W, 1)); return np.clip(im + n, 0, 255).astype(np.uint8)
def frame(t): im = scene(t); caption(im, t); text(im, (W / 2, 1566), "warmsector.com", 31, PAPER, .92, sh=.8); text(im, (W / 2, 1610), CRED, 20, PAPER, .62, sh=.8); return finish(im, t)
def cover():
    cam = G.Cam(2.0, 79.5, 1.04, 1190, 54, -3, 36.); im, _ = G.earth(cam, X=X10, tm=2.); shade(im, .4); text(im, (W / 2, 396), "South of India,", 124, PAPER, 1., face="Gloock-Regular"); text(im, (W / 2, 530), "the sea drops", 124, PAPER, 1., face="Gloock-Regular"); text(im, (W / 2, 676), "107 metres", 146, GOLD, 1., face="Gloock-Regular"); [tag(im, cam, X10, 17.5, 77.5, "India", 92, PAPER, 1.) for _ in (0, 1)]; text(im, (W / 2, 1560), "warmsector.com", 44, PAPER, .95); return finish(im, 0)
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills":
        L = [cv2.resize(frame(float(s)), (540, 960), interpolation=cv2.INTER_AREA) for s in sys.argv[3:]]; n = 6; L += [L[0] * 0] * (-len(L) % n if len(L) > n else 0); cv2.imwrite(sys.argv[2], np.vstack([np.hstack(L[i:i + n]) for i in range(0, len(L), n)])[..., ::-1], [1, 90])
    if k == "--one": cv2.imwrite(sys.argv[2], frame(float(sys.argv[3]))[..., ::-1], [1, 94])
    if k == "--cover": cv2.imwrite(sys.argv[2], cover()[..., ::-1], [1, 94])
    if k == "--part":
        import imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n; p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", o], stdin=subprocess.PIPE)
        for j in range(a, b): p.stdin.write(frame(j / FPS).tobytes())
        p.stdin.close(); assert p.wait() == 0; print("part", i, a, b)
