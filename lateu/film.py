"""film.py: "Rome is further north than New York." The whole of Europe slides across the Atlantic, every city on its own latitude, then home again.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); FA = json.load(open(f"{HERE}/data/facts.json")); C = FA["cities"]; SL = FA["slide_deg_west"]
END = M["nobody_end"] + .55; GOLD, PAPER, COLD, WARM = (255, 214, 140), (255, 250, 242), (176, 208, 255), (255, 178, 120); ICE = (14, 38, 84); NY = (40.713, -74.006)
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after)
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
PH = phrases(); QUIET = [(0, M["hook_end"] + .2), (M["send"] - .1, M["send_end"] + .3), (M["same"] - .1, M["same_end"] + .1), (M["nobody"] - .1, M["nobody_end"] + .1), (M["url"] - .2, 99)]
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
CUT = M["slid"] - .16                                        # the opening shows Europe landing; then the whole trip from the start
GO, LAND = M["slid"] + .15, word("every", M["slid"]) - .1; BACK, HOME_T = M["home"] + .2, M["warm"] - .1
def glide(t, a, b): x = min(max((t - a) / (b - a), 0), 1); return x * x * (3 - 2 * x) * .6 + ez(x) * .4    # softer than ez: no lurch in the middle of a long slide
def slide(t):
    if t < CUT: return path([(0, -78.5), (1.5, -SL), (9, -SL)], t)[0]
    if t < BACK: return -SL * ez(t, GO - .9, LAND + .1)
    return -SL * (1 - glide(t, BACK, HOME_T))
OPEN = [(0, 45, -70, .98, 1290, 0), (CUT, 44, -74.5, .78, 1300, 0)]
T_BAR, T_10, T_15, T_20 = word("barcelona"), word("ten", M["paris"]), word("fifteen"), word("twenty")
CAM = [(CUT, 46, -34, 1.62, 1140, 0), (GO, 46.5, -36, 1.58, 1140, 0), (LAND, 48, -76, 1.10, 1150, 5), (M["slid_end"] - .9, 48, -78, 1.02, 1150, 6), (M["us"] + .75, 41.6, -87.2, .56, 1130, 14), (M["us_end"], 41.8, -86.4, .53, 1130, 14),
       (word("deep"), 47.6, -85.2, .56, 1120, 14), (T_10 + .3, 48, -85, .53, 1120, 14), (M["london"] + .7, 50.6, -86.6, .55, 1120, 14), (T_15 + .4, 51, -86.7, .53, 1120, 14), (word("hudson"), 55.6, -88.4, .56, 1120, 13), (T_20 + .3, 56, -88.6, .54, 1120, 13),
       (M["edinburgh_end"] + 1.0, 50.2, -80, 1.0, 1130, 4), (BACK, 50.2, -79, .98, 1130, 4), (HOME_T, 50.2, 6.8, .98, 1130, 4), (M["warm_end"], 50.4, 6.4, .90, 1130, 5), (M["same_end"], 50.4, 5.8, .90, 1130, 5), (M["wind"] + 1.4, 50, -16, 1.02, 1130, 4), (M["wind_end"], 50.5, -11, .98, 1130, 4), (M["send_end"], 51, -3, .92, 1130, 4), (M["nobody"] + .9, 52, -2, 1.95, 1120, 0), (END + .3, 52, 3, 1.88, 1120, 0)]
def hold(keys, t):
    """Eased from key to key, so the picture rests at each city."""
    for a, b in zip(keys, keys[1:]):
        if t < b[0]:
            if a[0] == BACK: k = glide(t, a[0], b[0]); return tuple(p + (q - p) * k for p, q in zip(a[1:], b[1:]))
            k = ez(t, a[0], b[0]) * .82 + (t - a[0]) / (b[0] - a[0]) * .18; k = max(0, k); return tuple(p + (q - p) * k for p, q in zip(a[1:], b[1:]))
    return keys[-1][1:]
def deg(v): return f"{round(v):+d}°".replace("-", "\u2212").replace("+0", "0").replace("\u22120", "0")
def title(im, L, a, y=300, size=122, step=116, sh=.8):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=sh)
def tint(k): return tuple(int(a + (b - a) * k) for a, b in zip(COLD, WARM))
# name: side, dx, dy
TAG = {"Reykjavik": ("l", 18, 0), "Oslo": ("r", 16, -4), "Stockholm": ("l", 16, 24), "Helsinki": ("l", 16, -10), "Edinburgh": ("r", 16, -4), "Dublin": ("r", 16, 0), "London": ("r", 16, 10), "Copenhagen": ("l", 16, 0), "Berlin": ("l", 16, -4), "Warsaw": ("l", 10, 34), "Paris": ("l", 16, 4), "Madrid": ("l", -70, -34), "Lisbon": ("r", 16, 0), "Barcelona": ("l", 10, 32), "Rome": ("l", 16, 4), "Athens": ("r", 16, 6)}
def tag(im, cam, n, s, a, big=0.):
    """A city with its temperature: where it lands, turning to home's as Europe comes back."""
    la, lo, th = C[n]["home"]; tl = C[n]["lands"][2]; k = ez(s / -SL, .42, .02) if False else 1 - ez(-s / SL, .03, .45); x, y, v = cam.project(la, lo + s)
    if not v or a <= .01: return
    val = tl + (th - tl) * k; col = tint(ez(val, -4, 4)); side, dx, dy = TAG[n]; sg = 1 if side == "l" else -1; sz = int(33 + 9 * big); dot(im, x, y, 7 + 2 * big, col, a); ft = font("Inter-Bold", sz); nm, d = n + " ", deg(val); wn, wd = ft.getlength(nm), ft.getlength(d); x0 = x + dx if sg > 0 else x - dx - wn - wd
    text(im, (x0, y + dy), nm, sz, PAPER, a, "l", sh=1.); text(im, (x0 + wn, y + dy), d, sz, col, a, "l", sh=1.)
def lands(im, cam, n, s, where, a, side="r", dy=0):
    la, lo, _ = C[n]["home"]; x, y, v = cam.project(la, lo + s)
    if a <= .01: return
    r0 = 34; Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - r0) / 3.2) ** 2) * 150 * a)[..., None].astype(f) * A(1, .86, .56); dot(im, x, y, 10, GOLD, a); sg = 1 if side == "l" else -1; text(im, (x + sg * 50, y + dy - 22), n, 54, GOLD, a, side, sh=1.); text(im, (x + sg * 50, y + dy + 30), where, 38, PAPER, a, side, sh=1.)
def parallel(im, cam, la, a, a0=-150, a1=40, w=2., c=(244, 190, 112)):
    if a > .01: strokes(im, [(q, [.95] * len(q), w, c) for q in seg(cam, la, a0, a1, 260)], 5, a)
def card(im, n, v, a, b, before=None):
    text(im, (W / 2, 292), n, 92, PAPER, a, face="Gloock-Regular", sh=.9)
    if b > .01:
        c = WARM if v > 0 else COLD; s = deg(v) + "C"
        if before is None: text(im, (W / 2, 430), s, 156, c, b, sh=.9)
        else:
            f1, f2 = font("Inter-Bold", 96), font("Inter-Bold", 156); w1, w2 = f1.getlength(deg(before)), f2.getlength(s); g = 118; x = W / 2 - (w1 + g + w2) / 2; text(im, (x, 440), deg(before), 96, COLD, b * .85, "l", sh=.9); ax = x + w1 + 26; strokes(im, [([(ax, 444), (ax + 62, 444)], [b], 5, PAPER), ([(ax + 42, 424), (ax + 64, 444), (ax + 42, 464)], [b, b], 5, PAPER)]); text(im, (x + w1 + g, 430), s, 156, c, b, "l", sh=.9)
        text(im, (W / 2, 536), "December average", 34, PAPER, b, sh=.9)
def scene(t):
    op = t < CUT; lat, lon, dist, cy, tilt = hold(OPEN if op else CAM, t); s = slide(t); hit = t - HOME_T; home = hit >= 0
    cam = G.Cam(lat, lon, dist, 42, cy, tilt); im = G.earth(t, cam, s, 0., 0., outline=1. if hit < 0 else 1 - .62 * ez(hit, .3, 1.6))
    if op:
        q = ez(t, .15, .7); parallel(im, cam, C["Rome"]["home"][0], q * .9, -110, -50, 2.4); x, y, _ = cam.project(C["Rome"]["home"][0], C["Rome"]["home"][1] + s); dot(im, x, y, 12, GOLD, 1); text(im, (x + 30, y - 34), "Rome", 66, GOLD, 1, "l", sh=1.); x, y, _ = cam.project(*NY); dot(im, x, y, 12, COLD, 1); text(im, (x + 30, y + 38), "New York", 60, COLD, 1, "l", sh=1.)
        title(im, (("Rome is", PAPER), ("further north", GOLD), ("than New York.", PAPER)), 1, y=236, size=124, step=118); return im
    # sliding out: the latitude lines the cities stay on, and a wake behind Europe
    mv = win(t, GO + .1, LAND + .5, .5, .8) + win(t, BACK, HOME_T + .3, .4, .5); a = max(win(t, GO, M["us"] + .3, .5, .5), .8 * win(t, BACK - .2, HOME_T + .4, .4, .5))
    for n in ("Rome", "Paris", "London", "Edinburgh", "Stockholm"): parallel(im, cam, C[n]["home"][0], a * .5, -140, 40, 1.8)
    a = win(t, M["slid"] - .4, M["us"] + .2, .2, .4)
    for n in ("Rome", "Madrid", "Paris", "London", "Edinburgh", "Stockholm"):
        la, lo, _ = C[n]["home"]; x, y, v = cam.project(la, lo + s)
        if v: dot(im, x, y, 7, GOLD, a); sd = "r" if TAG[n][0] == "r" else "l"; text(im, (x + (16 if sd == "l" else -16), y - 6), n, 34, GOLD, a * ez(t, GO + .7, GO + 1.4), sd, sh=1.)
    if 0 <= hit < 1.3:
        q = ez(hit, 0, 1.2); r = 60 + 560 * hit ** .6; Y, X = np.mgrid[:H, :W].astype(f); cx, cy2, _ = cam.project(50, 7); im += (np.exp(-((np.hypot(X - cx, (Y - cy2) / .92) - r) / (30 + 60 * hit)) ** 2) * 80 * (1 - q))[..., None] * A(1, .80, .56)
    lands(im, cam, "Madrid", s, "Illinois", win(t, M["us"] + .1, M["us_end"] + .35)); lands(im, cam, "Barcelona", s, "Ohio", win(t, T_BAR - .1, M["us_end"] + .35), "l", 40)
    lands(im, cam, "Paris", s, "Ontario", win(t, M["paris"] + .1, M["london"] + .2)); lands(im, cam, "London", s, "Ontario", win(t, M["london"] + .1, M["edinburgh"] + .3)); lands(im, cam, "Edinburgh", s, "near Hudson Bay", win(t, M["edinburgh"] + .3, M["edinburgh_end"] + .45), "l")
    card(im, "Paris", C["Paris"]["lands"][2], win(t, T_10 - .6, M["london"] + .1), ez(t, T_10 - .15, T_10 + .1) * win(t, 0, M["london"] + .1)); card(im, "London", C["London"]["lands"][2], win(t, T_15 - .7, M["edinburgh"] + .1), ez(t, T_15 - .15, T_15 + .1) * win(t, 0, M["edinburgh"] + .1)); card(im, "Edinburgh", C["Edinburgh"]["lands"][2], win(t, T_20 - .7, M["edinburgh_end"] + .5), ez(t, T_20 - .15, T_20 + .1) * win(t, 0, M["edinburgh_end"] + .5))
    # everybody's city
    a = win(t, M["edinburgh_end"] + .55, M["wind"] + .5, .4, .5); now = [n for n in ("Paris", "London", "Edinburgh") if t >= word(n.lower(), M["warm"]) - .1] if home and t < M["same"] else []
    for n in TAG: tag(im, cam, n, s, a, win(t, word(n.lower(), M["warm"]) - .1, M["same"], .25, .4) if n in ("Paris", "London", "Edinburgh") else 0.)
    q = win(t, M["edinburgh_end"] + .6, BACK + .3, .35, .4); title(im, (("Find your city.", GOLD),), q, y=290, size=124); text(im, (W / 2, 384), "December average, where it lands", 36, PAPER, q, sh=.9)
    ws = [(n, word(n.lower(), M["warm"])) for n in ("Paris", "London", "Edinburgh")]; es = [ws[1][1], ws[2][1], M["same"]]
    for (n, w0), e0, vw in zip(ws, es, ("five", "six", "five")): tv = word(vw, w0) - .45; a = win(t, w0 - .1, e0 - .02, .16, .14); card(im, n, C[n]["home"][2], a, a * ez(t, tv, tv + .2), before=C[n]["lands"][2])
    title(im, (("Same latitudes.", PAPER), ("Different winters.", GOLD)), win(t, M["same"], M["wind"] + .05, .25), y=290, size=112, step=112)
    a = win(t, M["wind"] - .1, M["send"] + .9, .6, .8)
    if a > .01: wind(im, cam, t, -44, 14, 39, 59, WARM, a * .85)
    title(im, (("Wind off a", PAPER), ("warm ocean.", WARM)), win(t, M["wind"], M["send"] - .05, .3), y=290, size=118, step=114)
    title(im, (("Send this to", PAPER), ("whoever's", PAPER), ("always cold.", GOLD)), win(t, M["send"] - .05, M["send_end"] + .4, .25), y=250, size=118, step=114)
    title(im, (("Nobody else", PAPER), ("gets your sky.", GOLD)), ez(t, M["nobody"] - .05, M["nobody"] + .3), y=270, size=118, step=114)
    return im
def cover():
    cam = G.Cam(47, -76, 1.22, 42, 1230, 0); im = G.earth(3., cam, -SL, 0, 0, outline=1.); x, y, _ = cam.project(C["Rome"]["home"][0], C["Rome"]["home"][1] - SL); dot(im, x, y, 13, GOLD, 1); text(im, (x + 32, y - 32), "Rome", 70, GOLD, 1, "l", sh=1.); x, y, _ = cam.project(*NY); dot(im, x, y, 13, COLD, 1); text(im, (x + 32, y + 40), "New York", 60, COLD, 1, "l", sh=1.); title(im, (("Rome is", PAPER), ("further north", GOLD), ("than New York.", PAPER)), 1, 290, 128, 122, 1.); brand(im); return np.clip(im, 0, 255).astype(np.uint8)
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
