"""film.py: "South America ends as far south as Edinburgh is north." The continent lifts off, turns over the equator like a page and lands on Europe.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); FA = json.load(open(f"{HERE}/data/facts.json")); P = FA["places"]; SL = FA["slide_deg_east"]
GOLD, PAPER, COLD, WARM = (255, 214, 140), (255, 250, 242), (176, 208, 255), (255, 178, 120); ICE = (14, 38, 84)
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
    n = [w for w in WORDS if w[0] >= b - .01]; return next((i + 1 for i, w in enumerate(n) if re.search(r"[.?!,]$", w[2])), 9)
def phrases():
    o, cur = [], []
    for a, b, w in WORDS:
        cur.append((a, b, w))
        if re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") or len(cur) >= 4 and w.lower() not in ("as", "a", "the", "from", "an", "in", "of", "to") and left(b) >= (2 if len(" ".join(x[2] for x in cur)) > 24 else 3) and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(0, M["hook_end"] + .2), (word("not", M["expect"]) - .1, M["expect_end"] + .1), (M["send"] - .1, M["send_end"] + .3), (M["nobody"] - .1, 99)]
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
# ---------- the continent that flips
@lru_cache(None)
def outline():
    a = G.data()["uk_line"].astype(float); b = np.flatnonzero(np.isnan(a[:, 0])); return [p[~np.isnan(p[:, 0])] for p in np.split(a, b) if len(p) > 4]
def projv(cam, la, lo, up):
    a, b = np.radians(la), np.radians(lo); p = np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], 1) * (1 + up)[:, None]; q = p - cam.c; z = q @ cam.F; r2 = (p * p).sum(1); d = -q; d /= np.linalg.norm(d, axis=1)[:, None]; b0 = (p * d).sum(1); s = b0 * b0 - r2 + 1; hid = (b0 < 0) & (s > 0) if up.max() > 1e-6 else ((cam.c - p) * p).sum(1) < .015
    return W / 2 + cam.f * (q @ cam.R) / z, cam.cy - cam.f * (q @ cam.U) / z, ~hid
def turn(la, th): return la * math.cos(th), np.abs(np.radians(la)) * math.sin(th) * .42      # a page turning about the equator
def continent(im, cam, th, s, a=1., fill=.16):
    """Australia's glowing outline, th from 0 (at home) to pi (flipped), s degrees east."""
    if a <= .01: return
    lay, msk = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8); shd = np.zeros((H // 2, W // 2), np.uint8); lift = math.sin(th)
    for p in outline():
        la, up = turn(p[:, 0], th); x, y, v = projv(cam, la, p[:, 1] + s, up); ok = np.abs(x) + np.abs(y) < 9000; v &= ok; k = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
        if v.sum() < 3: continue
        cv2.fillPoly(msk, [k[v]], 255, cv2.LINE_AA, 4); e = np.flatnonzero(~(v[:-1] & v[1:])); st = 0
        for j in list(e) + [len(v) - 1]:
            if j > st: cv2.polylines(lay, [k[st:j + 1]], False, 255, 3, cv2.LINE_AA, 4)
            st = j + 1
        if lift > .02:
            x, y, v = projv(cam, la, p[:, 1] + s, np.zeros(len(la))); q = np.round(np.stack([x, y], 1)[v] * 8).astype(np.int32)
            if len(q) > 3: cv2.fillPoly(shd, [q], 255, cv2.LINE_AA, 4)
    if lift > .02: im *= 1 - cv2.resize(cv2.GaussianBlur(shd, (0, 0), 4 + 9 * lift), (W, H)).astype(f)[..., None] / 255 * .42 * min(1, lift * 3) * a
    l = lay.astype(f) / 255; m = msk.astype(f)[..., None] / 255; g = cv2.GaussianBlur(l, (0, 0), 10); d = cv2.GaussianBlur(l, (0, 0), 5)
    im *= 1 - np.clip(d * 1.0, 0, .5)[..., None] * a; im *= 1 - m * fill * .5 * a; im += (m * A(255, 190, 100) * fill * (1 + .6 * lift) + g[..., None] * A(255, 168, 78) * 1.25) * a; k = l[..., None] * a; im *= 1 - k; im += k * A(255, 234, 184)
# ---------- moves
FLIP = word("flipped") - .12; OVER = word("equator") + .45; GO, LAND = word("across") - .1, word("every") - .15; T_28, T_20 = word("twenty-eight"), word("twenty.", M["summer"]); CUT = M["south"] - .22; BACK = M["send"] - .22; END = M["nobody"] + .3
def glide(t, a, b): x = min(max((t - a) / (b - a), 0), 1); return x * x * (3 - 2 * x) * .6 + ez(x) * .4
def theta(t): return math.pi * glide(t, FLIP, OVER)
def shift(t): return SL * glide(t, GO, LAND)
CAM = [(0, 0, 84.5, 2.10, 1120, 0), (M["hook_end"], 0, 86, 2.0, 1120, 0), (OVER, 6, 100, 1.86, 1130, 0), (LAND, 27, 20, 1.24, 1130, 0), (M["flip_end"] - .2, 27.4, 18, 1.18, 1130, 0), (M["perth"] + .8, 32.3, -4.0, .56, 1130, 8), (M["perth_end"], 32.4, -4.0, .55, 1130, 8), (M["alice"] + .8, 24.6, 12.6, .60, 1130, 8), (M["alice_end"], 24.8, 12.8, .59, 1130, 8), (M["brisbane"] + .8, 28, 31.4, .46, 1130, 8), (M["brisbane_end"], 28.2, 31.4, .45, 1130, 8), (M["hobart"] + .9, 43, 24.6, .46, 1130, 8), (M["hobart_end"], 43.1, 24.6, .45, 1130, 8), (M["melb"] + .8, 38, 23.7, .36, 1130, 8), (M["melb_end"] + .1, 38, 23.7, .35, 1130, 8),
       (M["expect"] + .9, 27, 17, 1.16, 1060, 0), (M["expect_end"], 27.5, 17, 1.12, 1060, 0), (M["summer"] + 1.3, 38, 23.7, .40, 1150, 8), (M["summer_end"] + .1, 38, 23.7, .37, 1150, 8), (M["sea"] + 1.1, 38.0, 19, .62, 1130, 8), (CUT + .3, 38.0, 18, .59, 1130, 8)]
CAMS = [(CUT - .1, -46, 141, .98, 1090, 0), (BACK + .3, -47, 143, .88, 1090, 0)]; CAMB = [(BACK - .1, 30, 17, 1.22, 1130, 0), (END + .3, 31, 17.5, 1.12, 1130, 0)]
def hold(keys, t):
    for a, b in zip(keys, keys[1:]):
        if t < b[0]: k = max(0, ez(t, a[0], b[0]) * .82 + (t - a[0]) / (b[0] - a[0]) * .18); return tuple(p + (q - p) * k for p, q in zip(a[1:], b[1:]))
    return keys[-1][1:]
def title(im, L, a, y=300, size=118, step=114, sh=.9):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=sh)
def at(n): la, lo = P[n]["at"]; return -la, lo + SL
def here(im, cam, n, a, side="l", col=PAPER, size=34, dx=18, dy=0):
    x, y, v = cam.project(*P[n]["at"] if n in P else REAL[n])
    if v and a > .01: dot(im, x, y, 6, col, a); text(im, (x + (dx if side == "l" else -dx), y + dy), n, size, col, a * .95, side, sh=1.)
REAL = {"Marrakesh": (31.63, -7.99), "Casablanca": (33.57, -7.59), "Algiers": (36.75, 3.06), "Tripoli": (32.89, 13.19), "Cairo": (30.04, 31.24), "Luxor": (25.69, 32.64), "Sofia": (42.70, 23.32), "Istanbul": (41.01, 28.98), "Bucharest": (44.43, 26.10), "Thessaloniki": (40.64, 22.94), "Rome": (41.9, 12.5), "London": (51.507, -.128), "Madrid": (40.42, -3.70), "Paris": (48.857, 2.352)}
def lands(im, cam, n, where, a, side="l", dy=0):
    if a <= .01: return
    x, y, v = cam.project(*at(n)); Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - 34) / 3.2) ** 2) * 150 * a)[..., None].astype(f) * A(1, .86, .56); dot(im, x, y, 10, GOLD, a); sg = 1 if side == "l" else -1; text(im, (x + sg * 52, y + dy - 24), n, 56, GOLD, a, side, sh=1.); text(im, (x + sg * 52, y + dy + 30), where, 38, PAPER, a, side, sh=1.)
def parallel(im, cam, la, a, a0=-150, a1=60, w=2.2, c=(244, 190, 112)):
    if a > .01: strokes(im, [(q, [.95] * len(q), w, c) for q in seg(cam, la, a0, a1, 260)], 5, a)
def halves(im, cam, a, t):
    """The two latitudes, and how far each is from the equator."""
    parallel(im, cam, 0, a * .85, 5, 175, 1.8, (196, 204, 255)); parallel(im, cam, 37.98, a, 5, 175, 2.6); parallel(im, cam, -37.81, a, 5, 175, 2.6)
    for s, n in ((1, "38\u00b0 north"), (-1, "38\u00b0 south")):
        q = [cam.project(s * v, 80)[:2] for v in np.linspace(2, 36.2, 40)]; strokes(im, [(q, [.9] * 40, 3, PAPER)], 3, a * .8); x, y = q[-1]; strokes(im, [([(x - 14, y + 16 * s), (x, y), (x + 14, y + 16 * s)], [1, 1], 3.5, PAPER)], 2, a); x, y, _ = cam.project(s * (9 if s > 0 else 20), 80); text(im, (x + 22, y), n, 44, PAPER, a, "l", sh=1.)
TAG = {"Perth": ("r", 0), "Darwin": ("r", 0), "Cairns": ("l", 0), "Alice Springs": ("r", 0), "Brisbane": ("l", 0), "Sydney": ("l", 4), "Melbourne": ("r", 14), "Hobart": ("l", 0), "Adelaide": ("r", 4)}
def card(im, y, n, sub, v, a, b, col):
    text(im, (150, y), n, 74, PAPER, a, "l", face="Gloock-Regular", sh=1.); text(im, (152, y + 62), sub, 34, PAPER, a, "l", sh=1.); text(im, (W - 150, y + 20), f"{round(v)}\u00b0C", 128, col, b, "r", sh=1.)
SUN_N, SUN_S = G.SUN, np.array([-.55, .45, -.60])
def globe(t, keys, th, s, a=1.): cam = G.Cam(*(lambda k: (k[0], k[1], k[2], 42, k[3], k[4]))(hold(keys, t))); im = G.earth(t, cam); return cam, im, lambda: continent(im, cam, th, s, a)
HOOK = (("Melbourne is as", PAPER), ("far south as", PAPER), ("Athens is north.", GOLD))
def north(t):
    th, s = theta(t), shift(t); fade = 1 - .6 * ez(t, M["sea"], M["sea"] + 1); cam, im, draw = globe(t, CAM, th, s, fade); a = 1 - ez(t, M["flip"] + .1, M["flip"] + .7); halves(im, cam, a, t); parallel(im, cam, 0, win(t, M["flip"] + .1, LAND, .5, .6) * .85, -20, 175, 2.2, (196, 204, 255)); draw()
    q = 1 - ez(t, M["flip"] + .1, M["flip"] + .6)
    for n, sd, c, dy in (("Athens", "l", COLD, -36), ("Melbourne", "r", GOLD, 38)): x, y, v = cam.project(*P[n]["at"]); dot(im, x, y, 11, c, q); text(im, (x + (-6 if sd == "l" else 6), y + dy), n, 52, c, q, sd, sh=1.)
    title(im, HOOK, 1 - ez(t, M["hook_end"] + .05, M["hook_end"] + .4), y=246, size=112, step=112)
    title(im, (("Flip it over", PAPER), ("the equator.", GOLD)), win(t, FLIP, M["flip_end"] + .1, .3, .35), y=270, size=118)
    if LAND <= t < LAND + 1.2:
        g = t - LAND; r = 60 + 520 * g ** .6; Y, X = np.mgrid[:H, :W].astype(f); cx, cy, _ = cam.project(26, 13); im += (np.exp(-((np.hypot(X - cx, (Y - cy) / .92) - r) / (30 + 60 * g)) ** 2) * 80 * (1 - ez(g, 0, 1.15)))[..., None] * A(1, .80, .56)
    e = lambda n, sd, a, dy=0: here(im, cam, n, a, sd, COLD, 34, dy=dy)
    a = win(t, M["perth"] + .2, M["perth_end"] + .45); e("Marrakesh", "r", a, 22); e("Algiers", "l", a); lands(im, cam, "Perth", "Morocco", a)
    a = win(t, M["alice"] + .2, M["alice_end"] + .45); e("Tripoli", "l", a); lands(im, cam, "Alice Springs", "the Sahara", a, "l")
    a = win(t, M["brisbane"] + .2, M["brisbane_end"] + .45); e("Cairo", "r", a); e("Luxor", "l", a); lands(im, cam, "Brisbane", "Egypt", a, "r")
    a = win(t, M["hobart"] + .3, M["hobart_end"] + .45); e("Sofia", "r", a, -16); e("Istanbul", "l", a); e("Bucharest", "l", a, -10); lands(im, cam, "Hobart", "Bulgaria", a, "l")
    a = win(t, M["melb"] + .2, M["melb_end"] + .5); lands(im, cam, "Melbourne", "beside Athens", a, "r", 10); e("Athens", "l", a, -26); e("Thessaloniki", "l", a)
    a = win(t, M["expect"] + .45, M["summer"] + .35, .4, .4)
    for n, (sd, dy) in TAG.items():
        x, y, v = cam.project(*at(n))
        if v and a > .01: dot(im, x, y, 7, GOLD, a); text(im, (x + (18 if sd == "l" else -18), y + dy), n, 38, GOLD, a, sd, sh=1.)
    for n, sd, dy in (("London", "l", 0), ("Rome", "r", 0), ("Athens", "l", -16)): e(n, sd, a * .95, dy)
    q = word("not", M["expect"]) - .1; k = win(t, M["expect"], M["summer"], .3); text(im, (W / 2, 290), "Same summer?", 112, PAPER, k, face="Gloock-Regular", sh=.9); text(im, (W / 2, 402), "Not even close.", 112, GOLD, k * ez(t, q, q + .25), face="Gloock-Regular", sh=.9)
    a = win(t, M["summer"] + .1, M["sea"] + .05, .3); w = win(t, word("melbourne", M["summer"]) - .15, M["sea"] + .05, .2); card(im, 270, "Athens", "July average", P["Athens"]["summer"], a, a * ez(t, T_28 - .1, T_28 + .15), WARM); card(im, 452, "Melbourne", "January average", P["Melbourne"]["summer"], w, w * ez(t, T_20 - .1, T_20 + .15), COLD)
    b = win(t, M["summer"] + .8, M["sea"] + .2); here(im, cam, "Athens", b, "l", WARM, 46, 24, -28); x, y, _ = cam.project(*at("Melbourne")); dot(im, x, y, 8, COLD, w); text(im, (x - 24, y + 30), "Melbourne, flipped", 40, COLD, w, "r", sh=1.)
    a = win(t, M["sea"] - .1, 99, .5)
    if a > .01: here(im, cam, "Athens", a, "l", PAPER, 44, 22, -20); a *= 1 - ez(t, CUT - .2, CUT + .02); title(im, (("A warm sea,", WARM), ("ringed by land", PAPER)), a, y=280); text(im, (W / 2, 484), "Sea in midsummer: 24\u00b0C", 42, PAPER, a, sh=1.)
    return im
def south(t):
    G.SUN = SUN_S; cam, im, draw = globe(t, CAMS, 0., 0., .55); G.SUN = SUN_N; draw(); L = []
    for g in gusts():                                         # cool wind curving up from the south-west
        u = (g[1] + t * .34 * (.7 + .6 * g[2])) % 1; pts, al = [], []
        for q in np.linspace(max(0, u - .16), u, 14): x, y, v = cam.project(-62 + 24 * q + 6 * (g[0] - .5), 98 + 50 * g[0] + 26 * q, .006); pts.append((x, y)); al.append((q - u + .16) / .16 * math.sin(math.pi * u) ** .6 * v * .8 * (.5 + .5 * g[2]))
        L.append((pts, al, 1.8 + 1.2 * g[4], COLD))
    strokes(im, L, 4, .95); here(im, cam, "Melbourne", 1., "l", GOLD, 50, 24, -30); x, y, _ = cam.project(-68.5, 138); q = ez(t, word("antarctica") - .3, word("antarctica") + .1); text(im, (x, min(y, 1330)), "Antarctica", 64, PAPER, q, sh=.9); a = ez(t, CUT + .22, CUT + .5) * (1 - ez(t, BACK - .2, BACK + .02)); title(im, (("Wind off a", PAPER), ("cold ocean", COLD)), a, y=280); text(im, (W / 2, 484), "Next stop south: Antarctica", 42, PAPER, a, sh=1.); return im
def last(t):
    cam, im, draw = globe(t, CAMB, math.pi, SL, .95); draw(); a = 1 - ez(t, M["send_end"] + .1, M["send_end"] + .45); a *= ez(t, BACK + .2, BACK + .46); title(im, (("Send this to", PAPER), ("someone in", PAPER), ("Melbourne.", GOLD)), a, y=250, size=112, step=112); here(im, cam, "Athens", a, "l", PAPER, 40, 20, -22); x, y, _ = cam.project(*at("Melbourne")); dot(im, x, y, 9, GOLD, a); text(im, (x - 22, y + 20), "Melbourne", 40, GOLD, a, "r", sh=1.); return im
def scene(t):
    for c, p, q in ((CUT, north, south), (BACK, south, last)):
        if c - .02 <= t < c + .36: k = ez(t, c, c + .34); return p(t) * (1 - k) + q(t) * k
    return north(t) if t < CUT else south(t) if t < BACK else last(t)
def cover():
    cam = G.Cam(0, 84.5, 2.2, 42, 1122, 0); im = G.earth(3., cam); halves(im, cam, 1, 0); continent(im, cam, 0, 0)
    for n, sd, c, dy in (("Athens", "l", COLD, -38), ("Melbourne", "r", GOLD, 42)): x, y, _ = cam.project(*P[n]["at"]); dot(im, x, y, 12, c, 1); text(im, (x + (-10 if sd == "l" else 10), y + dy), n, 58, c, 1, sd, sh=1.)
    title(im, HOOK, 1, 330, 122, 114, 1.); text(im, (850, 1600), "warmsector.com", 31, PAPER, .92, sh=.7); return np.clip(im, 0, 255).astype(np.uint8)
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
