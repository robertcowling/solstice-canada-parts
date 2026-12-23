"""film.py: "Venice is further north than Minneapolis." Italy's outline goes round the world on Venice's latitude.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); P = json.load(open(f"{HERE}/data/facts.json"))["places"]
END = M["nobody_end"] + .55; GOLD, PAPER, COLD, WARM = (255, 214, 140), (255, 250, 242), (176, 208, 255), (255, 178, 120); ICE = (14, 38, 84); LA, LO = P["Venice"]
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after)
T_MIN, T_M6, T_HAR, T_M16, T_HOME, T_P5 = word("minneapolis", M["minneapolis"]), word("six"), word("harbin"), word("sixteen"), word("venice", M["home"]), word("five", M["home"])
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.3, o=.3): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
def path(keys, t):
    """One smooth move through the keys, without stopping at each."""
    from scipy.interpolate import PchipInterpolator
    k = np.array(keys, float); return tuple(PchipInterpolator(k[:, 0], k[:, 1:])(min(max(t, k[0, 0]), k[-1, 0])))
# ---------- words
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
def text(im, xy, s, size, col=PAPER, a=1., anchor="mm", face="Inter-Bold", sh=.8):
    if a <= .01: return
    ft = font(face, size); w, h = int(ft.getlength(s)) + 120, int(size * 1.6) + 90; x, y = xy; ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]; m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m")
    fx, fy = x - ax, y - h / 2; ix, iy = math.floor(fx), math.floor(fy); m = cv2.warpAffine(np.asarray(m), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f) / 255
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.6) * 1.7 + cv2.GaussianBlur(m, (0, 0), 13) * 1.5, 0, 1) * sh; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; dark = col == ICE; k = s1[q][..., None] * a * (.92 if dark else 1); r *= 1 - k; r += k * (A(246, 250, 255) if dark else A(8, 18, 44) * .8); m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
def strokes(im, L, blur=0., gain=1.):
    """L: (points, alphas, width, colour) in screen pixels, drawn at twice the size, added as light."""
    lay = np.zeros((H * 2, W * 2, 3), np.uint8)
    for pts, al, w, c in L:
        for (x0, y0), (x1, y1), a in zip(pts, pts[1:], al):
            if a > .01 and -300 < x0 < W + 300 and -300 < x1 < W + 300 and -300 < y0 < H + 300: cv2.line(lay, (int(x0 * 32), int(y0 * 32)), (int(x1 * 32), int(y1 * 32)), tuple(int(v * min(a, 1)) for v in c), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
    l = cv2.resize(lay, (W, H), interpolation=cv2.INTER_AREA).astype(f) * gain; g = l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.7 if blur else 0); im[:] = im + g * (1 - im / 300).clip(.15, 1)
def seg(cam, la, a, b, n=120, up=0.):
    o = []; cur = []
    for lo in np.linspace(a, b, n):
        x, y, v = cam.project(la, lo, up)
        if v: cur.append((x, y))
        elif cur: o.append(cur); cur = []
    return o + ([cur] if cur else [])
def dot(im, x, y, r, col, a):
    if a <= .01 or not (-r * 7 < x < W + r * 7 and -r * 7 < y < H + r * 7): return
    Y, X = np.ogrid[max(0, int(y - r * 7)):min(H, int(y + r * 7)), max(0, int(x - r * 7)):min(W, int(x + r * 7))]; d = np.hypot(X + .5 - x, Y + .5 - y); s = im[max(0, int(y - r * 7)):min(H, int(y + r * 7)), max(0, int(x - r * 7)):min(W, int(x + r * 7))]
    if s.size == 0: return
    s *= 1 - (np.exp(-(d / (r * 2.1)) ** 2) * .45 * a)[..., None]; s += (np.exp(-(d / (r * 2.4)) ** 2) * .45 * a)[..., None] * A(*col); k = (np.clip(r - d + .5, 0, 1) * a)[..., None]; s *= 1 - k; s += k * A(*col); k = (np.clip(r * .45 - d + .5, 0, 1) * a)[..., None]; s *= 1 - k; s += k * 255
def place(im, cam, la, lo, name, side, col, a, sub=None, size=44, dx=26, dy=0, r=9):
    x, y, v = cam.project(la, lo)
    if not v or a <= .01: return
    dot(im, x, y, r, col, a); s = 1 if side == "l" else -1; text(im, (x + dx * s, y + dy), name, size, col, a, side, sh=.95)
    if sub: text(im, (x + dx * s, y + dy + size * 1.02), sub, int(size * .96), col, a, side, sh=.95)
def near_end(b):
    """True when the sentence is one or two words from finishing: keep them together."""
    n = [w for w in WORDS if w[0] >= b - .01][:2]; return any(re.search(r"[.?!]$", w[2]) for w in n)
def left(b):
    """Words still to come in this sentence."""
    n = [w for w in WORDS if w[0] >= b - .01]; return next((i + 1 for i, w in enumerate(n) if re.search(r"[.?!]$", w[2])), 9)
def phrases():
    o, cur = [], []
    for a, b, w in WORDS:
        cur.append((a, b, w))
        if re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") or len(cur) >= 4 and left(b) >= (2 if len(" ".join(x[2] for x in cur)) > 24 else 3) and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(0, M["hook_end"] + .2), (M["send"] - .1, M["send_end"] + .3), (M["url"] - .2, 99)]
def caption(im, t, y=1470):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06 and not any(q0 <= a < q1 for q0, q1 in QUIET):
            k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, 54 if font("Inter-Bold", 54).getlength(s) < 960 else 48, PAPER, k, sh=1.)
def brand(im, a=.92): text(im, (W / 2, 1562), "warmsector.com", 31, PAPER, a, sh=.7)
@lru_cache(None)
def gusts():
    r = np.random.default_rng(8); return r.random((170, 5))
def wind(im, cam, t, lon0, lon1, la0, la1, col, a, stop=None, speed=.30, up=.006):
    L = []
    for g in gusts():
        la = la0 + (la1 - la0) * g[0]; u = (g[1] + t * speed * (.7 + .6 * g[2])) % 1; pts, al = [], []
        for q in np.linspace(max(0, u - .16), u, 14):
            lo = lon0 + (lon1 - lon0) * q; l2 = la + .9 * math.sin(q * 5 + g[3] * 6) * (.5 + g[4]); x, y, v = cam.project(l2, lo, up); pts.append((x, y)); k = (q - u + .16) / .16; k = k * math.sin(math.pi * min(max(u, 0), 1)) ** .6 * v
            if stop: k *= 1 - G.S(lo, stop - 4, stop + (la - 50) * -.55)
            al.append(k * .8 * (.5 + .5 * g[2]))
        L.append((pts, al, 1.8 + 1.2 * g[4], col))
    strokes(im, L, 4, a)
# ---------- moves
HOME_T = T_HOME + .75                                        # touches down as "Edinburgh" is said
def down(im, cam, t, lon0, lon1, la0, la1, a, stop=None, speed=.34):
    """Cold air running south; with stop, it piles up and fades at that latitude."""
    L = []
    for g in gusts():
        lo0 = lon0 + (lon1 - lon0) * g[0]; u = (g[1] + t * speed * (.7 + .6 * g[2])) % 1; pts, al = [], []
        for q in np.linspace(max(0, u - .18), u, 14):
            la = la0 + (la1 - la0) * q; lo = lo0 + 1.1 * math.sin(q * 5 + g[3] * 6) * (.5 + g[4])
            if stop: lo += (1 if g[3] > .5 else -1) * 5 * max(0, (stop + 2.5 - la) / 2.5) ** 2
            x, y, v = cam.project(la, lo, .004); pts.append((x, y)); k = (q - u + .18) / .18 * math.sin(math.pi * min(max(u, 0), 1)) ** .6 * v
            if stop: k *= G.S(la, stop - .4, stop + 1.2)
            al.append(k * .8 * (.5 + .5 * g[2]))
        L.append((pts, al, 1.8 + 1.4 * g[4], COLD))
    strokes(im, L, 4, a)
def slide(t): return -path([(0, 0), (M["turn"] + 1.0, 0), (T_MIN + .15, 105.6), (T_M6 + .5, 106.6), (T_HAR + .1, 244.6), (T_M16 + .5, 246.6), (HOME_T, 360)], t)[0]
def lift(t): return 0.
MID = (T_M6 + .5 + T_HAR + .1) / 2
# Britain is always the middle of the picture while it travels: t, lat, degrees east of Edinburgh, distance, screen y, tilt
CAM = [(0, 47, -52.5, 1.72, 1235, 0), (M["hook_end"], 47, -51, 1.62, 1225, 0), (M["turn"] + 2.2, 44, -4, 1.0, 1185, 15), (T_MIN + .15, 42.6, 0, .60, 1190, 20), (T_M6 + .5, 42.8, 0, .52, 1190, 21),
       (MID, 46, 0, .98, 1170, 13), (T_HAR + .1, 43.0, 0, .60, 1190, 20), (T_M16 + .5, 43.0, 0, .52, 1190, 21), ((T_M16 + HOME_T) / 2 + .2, 44, 0, .74, 1185, 18), (HOME_T, 42.6, 0, .50, 1190, 21), (T_P5 + .6, 42.6, -.3, .42, 1190, 21), (M["send_end"], 42.8, -.6, .42, 1190, 21),
       (M["alps"] + .4, 46.6, -.8, .34, 1150, 20), (word("north", M["alps"]), 46.4, -.8, .32, 1150, 20), (word("mediterranean") + .5, 40.8, .5, .52, 1160, 20), (M["alps_end"], 40.6, .8, .55, 1160, 20), (M["wall"] + 1.1, 50.5, -106.5, .74, 1160, 20), (M["wall_end"], 49.5, -106, .70, 1160, 20), (M["same"] + 1.3, 62, -1, 2.05, 1120, 0), (END + .3, 62, 5, 1.94, 1120, 0)]
STOPS = [("Minneapolis", "\u22126°C", T_MIN - .2, T_M6 - .3, T_M6 + 1.0), ("Across the Pacific", None, word("across") - .1, 99, T_HAR - .15), ("Harbin, China", "\u221216°C", T_HAR, T_M16 - .3, M["home"] + .1), ("Home, Venice", "+5°C", T_HOME - .1, T_P5 - .3, M["feel_end"] + .3)]
def deg(v): return f"{v:+d}°C".replace("-", "\u2212").replace("+0", "0").replace("\u22120", "0")
def title(im, L, a, y=300, size=122, step=116, sh=.8):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=sh)
def line(im, cam, a, a0=-180., a1=180., w=2.2, blur=5):
    if a > .01: strokes(im, [(q, [.95] * len(q), w, (244, 190, 112)) for q in seg(cam, LA, a0, a1, 420)], blur, a)
def scene(t):
    lat, off, dist, cy, tilt = path(CAM, t); s, l = slide(t), lift(t); cam = G.Cam(lat, LO + s + off, dist, 42, cy, tilt); hit = max(t - HOME_T, 0); home = t >= HOME_T
    trip = ez(t, M["turn"] + .5, M["turn"] + 1.6) * (1 - ez(t, HOME_T - .3, HOME_T + .3)); glow = .55 + .55 * trip + (.95 * math.exp(-hit * 2.2) if home else 0); out = ez(t, M["turn"] - .5, M["turn"] + .2) * (1 - ez(t, HOME_T + .1, HOME_T + 1.1)); l = 0.; im = G.earth(t, cam, s, 0., 0., outline=out)
    # the 56th parallel: first drawn from Edinburgh to Moscow, then all the way
    if t < M["turn"] + 1.2: line(im, cam, 1 - ez(t, M["turn"] + .4, M["turn"] + 1.2), LO, LO + .6 + (P["Minneapolis"][1] - LO - 4) * ez(t, .0, 2.4), 3.0, 7)
    line(im, cam, (.78 - .33 * trip) * ez(t, M["turn"], M["turn"] + 1.0) * (1 - .8 * ez(t, HOME_T, HOME_T + .8) + .95 * ez(t, M["same"] - .2, M["same"] + .8)))
    if trip > .01:                                            # a bright wake, so the eye never loses Britain
        n = 60; tail = min(-s, 46.); pts, al = [], []
        for q in np.linspace(1, 0, n):
            x, y, v = cam.project(LA, LO + s + 1.5 + tail * q, l * .30); pts.append((x, y)); al.append((1 - q) ** 1.6 * v * trip)
        strokes(im, [(pts, al, 7.0, (255, 196, 112)), (pts, al, 2.6, (255, 244, 214))], 9, 1.)
    if home and hit < 1.3:
        q = ez(hit, 0, 1.2); r = 60 + 430 * hit ** .6; Y, X = np.mgrid[:H, :W].astype(f); cx, cy2, _ = cam.project(42.6, 12.3); im += (np.exp(-((np.hypot(X - cx, (Y - cy2) / .92) - r) / (26 + 60 * hit)) ** 2) * 90 * (1 - q))[..., None] * A(1, .80, .56)
    # the wind that brings the warmth ashore
    a = win(t, M["alps"] - .1, M["alps_end"] + .2, .5, .6)
    if a > .01: down(im, cam, t, -6, 28, 57, 45.6, a, stop=46.9); q = a * win(t, M["alps"], word("mediterranean") - .1, .3, .4); x, y, v = cam.project(46.6, 9.6); text(im, (x, y - 8), "The Alps", 50, PAPER, q, sh=1.)
    a = win(t, word("mediterranean") - .1, M["alps_end"] + .3, .4, .4)
    for n, la, lo in (("17°C", 39.2, 6.6), ("18°C", 36.6, 18.6)): x, y, v = cam.project(la, lo); text(im, (x, y), n, 50, WARM, a * v, sh=1.)
    a = win(t, M["wall"] + .3, M["same"] + .4, .5, .5)
    if a > .01: down(im, cam, t, -112, -80, 70, 43, a, speed=.42)
    # places
    e = ez(t, HOME_T, HOME_T + .3); x, y, v = cam.project(LA, LO + s, l * .42); near = max(1 - ez(dist, 1.3, 1.7), float(t < M["turn"] + 1))
    if v and t < M["same"] - .1: k = near * (1 - win(t, M["alps"] + .1, 99, .3)) if "frozen" in M else near; dot(im, x, y, 9, GOLD, k); r0 = 34 + 4 * math.sin(t * 5); Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - r0) / 3.2) ** 2) * 150 * k * out)[..., None].astype(f) * A(1, .86, .56); text(im, (x - 26 - 18 * out, y - 12 - 58 * (1 - ez(t, M["turn"] - .3, M["turn"] + .3))), "Venice", 46, GOLD, k, "r", sh=1.)
    place(im, cam, *P["Minneapolis"], "Minneapolis", "l", COLD, win(t, -1, M["turn"] + 1.6), sub="\u22126°C \u00b7 45.0°N", dx=-40, dy=62, size=42)
    q = max(win(t, T_MIN - .3, T_M6 + 1.0), win(t, M["wall"] + .5, M["same"], .4, .3)); place(im, cam, *P["Minneapolis"], "Minneapolis", "l", COLD, q, dx=26, dy=46 if t < 20 else -4, size=42)
    place(im, cam, *P["Harbin"], "Harbin", "l", COLD, win(t, T_HAR - .1, M["home"] + .2), dx=26, dy=-34, size=42)
    q = 1 - ez(t, M["turn"] - .3, M["turn"] + .1); x, y, v = cam.project(LA, LO + s); text(im, (x - 26, y - 22), "+5°C \u00b7 45.4°N", 40, WARM, q, "r", sh=1.)
    ha = 1 - ez(t, M["hook_end"] + .1, M["hook_end"] + .5); title(im, (("Venice is", PAPER), ("further north", GOLD), ("than Minneapolis.", PAPER)), ha, y=290, size=112, step=112)
    text(im, (W / 2, 616), "So why isn't it frozen?", 46, WARM, ha * ez(t, 1.5, 2.1), sh=.9)
    for n, v, t0, t1, t2 in STOPS:
        a = win(t, t0, t2, .3, .3)
        if a > .01:
            text(im, (W / 2, 292), n, 84, PAPER, a, face="Gloock-Regular", sh=.9); b = ez(t, t1, t1 + .25) * a; c = WARM if (v or "").startswith("+") else COLD
            if b > .01 and v: text(im, (W / 2, 428), v, 150, c, b, sh=.9); text(im, (W / 2, 530), "December average", 32, PAPER, b, sh=.9)
    title(im, (("Send this to", PAPER), ("someone in", PAPER), ("Minnesota.", GOLD)), win(t, M["send"] - .05, M["send_end"] + .45, .25))
    title(im, (("Alps in the way.", COLD),), win(t, M["alps"] - .05, word("mediterranean") - .25, .3), size=108)
    title(im, (("Warm sea.", WARM),), win(t, word("mediterranean") - .1, M["alps_end"] + .3, .3), size=112)
    title(im, (("No wall.", COLD),), win(t, M["wall"] - .05, M["same"] - .1, .3), size=112)
    b = ez(t, M["same"] - .05, M["same"] + .35); title(im, (("Same line.", PAPER), ("Same month.", GOLD)), b, y=262, size=112, step=112)
    if t > M["same"]:
        for i, (n, la, lo, v, side, dx, dy) in enumerate((("Venice", LA, LO, "+5°C", "l", 26, 40), ("Minneapolis", 45, -93.3, "\u22126°C", "l", 26, 4), ("Harbin", 45.8, 126.5, "\u221216°C", "r", 26, 4))):
            q = ez(t, M["same"] + .9 + i * .16, M["same"] + 1.25 + i * .16); x, y, _ = cam.project(la, lo); sg = 1 if side == "l" else -1; dot(im, x, y, 8, WARM if v[0] == "+" else COLD, q); text(im, (x + sg * dx, y + dy - 18), n, 36, PAPER, q, side, sh=1.); text(im, (x + sg * dx, y + dy + 26), v, 46, WARM if v[0] == "+" else COLD, q, side, sh=1.)
    return im
def cover():
    cam = G.Cam(47, LO - 52, 1.62, 42, 1270, 0); im = G.earth(3., cam, 0, 0, 0); line(im, cam, .9, -97, LO, 3.6, 7); place(im, cam, LA, LO, "Venice", "r", GOLD, 1, dx=0, dy=-64, size=60, r=12); place(im, cam, *P["Minneapolis"], "Minneapolis", "l", PAPER, 1, dx=-50, dy=76, size=60, r=12); title(im, (("Venice is", PAPER), ("further north", GOLD), ("than Minneapolis.", PAPER)), 1, 310, 108, 114, 1.); brand(im); return np.clip(im, 0, 255).astype(np.uint8)
def frame(t):
    im = scene(t); caption(im, t); brand(im); g = np.random.default_rng(int(t * FPS)).normal(0, 1.5, (H // 2, W // 2, 1)).astype(f); im += cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]; return np.clip(im, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    cv2.setNumThreads(3)
    if sys.argv[1] == "--one":
        Image.fromarray(frame(float(sys.argv[3]))).save(sys.argv[2], quality=93)
    if sys.argv[1] == "--cover": Image.fromarray(cover()).save(sys.argv[2], quality=94)
    if sys.argv[1] == "--stills":
        o = [cv2.resize(frame(float(t)), (540, 960), interpolation=cv2.INTER_AREA) for t in sys.argv[3:]]; Image.fromarray(np.hstack(o)).save(sys.argv[2], quality=92)
    if sys.argv[1] == "--part":
        import imageio_ffmpeg
        i, n = int(sys.argv[2]), int(sys.argv[3]); N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k / FPS).tobytes()); print(k, flush=True)
        p.stdin.close(); assert p.wait() == 0
