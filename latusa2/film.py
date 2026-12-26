"""film.py: "Chicago is level with Rome." America slides over Rome, then the real cold of January 1985: down the open plains to Chicago, and round the Alps to Rome.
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
PH = phrases(); QUIET = [(0, M["hook_end"] + .2), (word("right", M["slid"]) - .1, M["ask_end"] + .1), (M["nine"] - .1, 99)]
def caption(im, t, y=1470):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06 and not any(q0 <= a < q1 for q0, q1 in QUIET):
            k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, int(min(54, 54 * 880 / font("Inter-Bold", 54).getlength(s))), PAPER, k, sh=1.)
def brand(im, a=.92): text(im, (W / 2, 1562), "warmsector.com", 31, PAPER, a, sh=.7)
# ---------- the real air, January 1985 (ERA5)
@lru_cache(None)
def era():
    from scipy.ndimage import uniform_filter1d
    z = np.load(f"{HERE}/data/era5.npz"); return [uniform_filter1d(z[k].astype(f), 9, axis=0, mode="nearest") if k == "t" else uniform_filter1d(z[k].astype(f), 3, axis=0, mode="nearest") for k in "tuv"]
def at_day(i, day):
    """Field i (0 temperature, a day's running mean; 1, 2 wind) at a day of January 1985."""
    a = era()[i]; k = min(max((day - 5) * 8, 0), len(a) - 1.001); n = int(k); return a[n] * (1 - k + n) + a[n + 1] * (k - n)
def sample(g, la, lo): return cv2.remap(g, ((lo + 150) * 2).astype(f)[None], ((82 - la) * 2).astype(f)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
def streams(im, cam, t, box, a, n=420, life=1.5, col=(214, 236, 255), rate=.95, seed=4):
    """The wind of those days: each streak is carried by the real wind, and shows only in air below freezing."""
    if a <= .01: return
    r = np.random.default_rng(seed); ph = r.random(n); X = r.random((n, 9, 2)); u = t / life + ph + 1; g = (u.astype(int)) % 9; age = (u % 1) * life; la = box[2] + (box[3] - box[2]) * X[np.arange(n), g, 0]; lo = box[0] + (box[1] - box[0]) * X[np.arange(n), g, 1]; dt = .05; K = int(life / dt); d = day(t); U, V, T = at_day(1, d), at_day(2, d), at_day(0, d); P_ = [(la, lo)]
    for _ in range(K): du, dv = sample(U, la, lo), sample(V, la, lo); la = la + dv * .72 * rate * dt; lo = lo + du * .72 * rate * dt / np.cos(np.radians(np.clip(la, -80, 80))); P_.append((la, lo))
    Y, Xo = np.array([p[0] for p in P_]), np.array([p[1] for p in P_]); tm = sample(T, Y[K // 2], Xo[K // 2]); cold = np.clip((1. - tm) / 5, 0, 1); L = []
    for i in range(n):
        if cold[i] < .05: continue
        e = age[i] / dt; q = np.linspace(max(0, e - 9), e, 9); p = [cam.project(float(np.interp(v, range(K + 1), Y[:, i])), float(np.interp(v, range(K + 1), Xo[:, i])), .004) for v in q]; w = math.sin(math.pi * u[i] % math.pi) ** .7 * cold[i] * a; L.append(([z[:2] for z in p], [w * (j / 8) * z[2] for j, z in enumerate(p)], 2.2 + 1.3 * ph[i], col))
    strokes(im, L, 4, .9)
# ---------- the continent that flips
@lru_cache(None)
def outline():
    a = G.data()["uk_line"].astype(float); b = np.flatnonzero(np.isnan(a[:, 0])); return [p[~np.isnan(p[:, 0])] for p in np.split(a, b) if len(p) > 4]
def projv(cam, la, lo, up):
    a, b = np.radians(la), np.radians(lo); p = np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], 1) * (1 + up)[:, None]; q = p - cam.c; z = q @ cam.F; r2 = (p * p).sum(1); d = -q; d /= np.linalg.norm(d, axis=1)[:, None]; b0 = (p * d).sum(1); s = b0 * b0 - r2 + 1; hid = (b0 < 0) & (s > 0) if up.max() > 1e-6 else ((cam.c - p) * p).sum(1) < .015
    return W / 2 + cam.f * (q @ cam.R) / z, cam.cy - cam.f * (q @ cam.U) / z, ~hid
def turn(la, th): return la * math.cos(th), np.abs(np.radians(la)) * math.sin(th) * .42      # a page turning about the equator
def continent(im, cam, th, s, a=1., fill=.16):
    """America's glowing outline, th from 0 (at home) to pi (flipped), s degrees east."""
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
GO, LAND = word("slide") - .1, word("right", M["slid"]) - .15; BACK = M["ask"] + .1; HOME = M["ask_end"] + .35; END = M["nobody"] + .3; DIS = M["guard"] - .4     # DIS: Chicago dissolves to Rome
P1, P1E = word("wakes") - .1, M["rome"] - .25; P2, P2E = M["snow"] - .2, M["nine"] - .3; T_C, T_R, T_S = word("minus"), word("ten", M["rome"]), word("minus", M["snow"])
def glide(t, a, b): x = min(max((t - a) / (b - a), 0), 1); return x * x * (3 - 2 * x) * .6 + ez(x) * .4
def shift(t): return SL * glide(t, GO, LAND) * (1 - glide(t, BACK, HOME))
RUN = (word("when", M["open"]) - 1.9, M["open_end"] + .15); RN2 = (M["round"] + .1, M["round_end"] + .3)
def day(t):
    """The day of January 1985 on the map."""
    if t < M["open"]: return 20.5
    if t < DIS: return 15.5 + 5. * min(max((t - M["open"] - .3) / (RUN[1] - M["open"] - .3), 0), 1)
    return 5.5 + 5.7 * min(max((t - RN2[0]) / (RN2[1] - RN2[0]), 0), 1)
def airy(t):
    """How strongly the air is drawn."""
    a = ez(t, BACK + .5, HOME + .5) * (t < DIS); return a + ez(t, M["guard"] + .35, M["guard"] + 1.1) * (1 - ez(t, P2 + .3, P2 + .4))
CAM = [(0, 44, -38, 1.86, 1150, 0), (M["hook_end"], 44, -38, 1.76, 1150, 0), (GO + .2, 37, -46, 1.6, 1130, 0), (LAND, 40, 8, .95, 1130, 4), (M["slid_end"] + .1, 41.4, 11, .74, 1130, 8), (HOME, 46, -82, 1.10, 1130, 2), (P1 + .3, 45.5, -84, .92, 1130, 2), (P1 + .4, 44, -40, 1.74, 1210, 0), (M["rome_end"] + .1, 43, -34, 1.62, 1210, 0), (M["open"] + 1.2, 55, -96, 1.10, 1130, 0), (DIS - .001, 50, -93, .84, 1130, 2), (DIS, 45., 11., .72, 1130, 6), (M["guard_end"], 44.6, 10., .57, 1130, 6), (P2 + .3, 44.2, 9.6, .50, 1130, 6), (P2 + .4, 44, -38, 1.90, 1200, 0), (END + .3, 44, -38, 1.80, 1200, 0)]
def hold(keys, t):
    for a, b in zip(keys, keys[1:]):
        if t < b[0]: k = max(0, ez(t, a[0], b[0]) * .82 + (t - a[0]) / (b[0] - a[0]) * .18); return tuple(p + (q - p) * k for p, q in zip(a[1:], b[1:]))
    return keys[-1][1:]
def title(im, L, a, y=300, size=118, step=114, sh=.9):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=sh)
def here(im, cam, n, a, side="l", col=PAPER, size=34, dx=18, dy=0):
    x, y, v = cam.project(*P[n]["at"])
    if v and a > .01: dot(im, x, y, 9, col, a); text(im, (x + (dx if side == "l" else -dx), y + dy), n, size, col, a * .95, side, sh=1.)
def parallel(im, cam, la, a, a0=-150, a1=60, w=2.2, c=(244, 190, 112)):
    if a > .01: strokes(im, [(q, [.95] * len(q), w, c) for q in seg(cam, la, a0, a1, 260)], 5, a)
def pair(im, cam, a, size=60):
    """Chicago and Rome on their shared line."""
    parallel(im, cam, 41.89, a, -87.6, 12.5, 3.2)
    for n, sd, c, dx in (("Chicago", "l", COLD, -30), ("Rome", "r", GOLD, 30)): x, y, _ = cam.project(*P[n]["at"]); dot(im, x, y, 12, c, a); text(im, (x + dx, y - 52), n, size, c, a, sd, sh=1.)
def deg(v): return f"{round(v)}\u00b0C".replace("-", "\u2212")
def degf(v): return f"{round(v * 1.8 + 32)}\u00b0F".replace("-", "\u2212")
def card(im, y, n, sub, v, a, b, col):
    text(im, (90, y), n, 70, PAPER, a, "l", face="Gloock-Regular", sh=1.); text(im, (92, y + 58), sub, 34, PAPER, a, "l", sh=1.); text(im, (W - 268, y + 10), deg(v), 96, col, b, "r", sh=1.); text(im, (W - 80, y + 16), degf(v), 60, col, b, "r", sh=1.)
def date(im, t, a, y=250): text(im, (W / 2, y), f"{int(day(t))} January 1985", 60, PAPER, a, sh=1.)
def globe(t, s, a): cam = G.Cam(*(lambda k: (k[0], k[1], k[2], 42, k[3], k[4]))(hold(CAM, t))); w = airy(t); im = G.earth(t, cam, air=(at_day(0, day(t)), w) if w > .01 else None); a > .01 and continent(im, cam, 0., s, a); return cam, im
HOOK = (("Chicago", GOLD), ("is level", PAPER), ("with Rome.", PAPER))
def heat(im, cam, t, la, lo, r, a):
    Y, X = np.mgrid[:H, :W].astype(f); x, y, _ = cam.project(la, lo); im += np.exp(-((X - x) / r) ** 2 - ((Y - y) / r) ** 2)[..., None] * A(255, 150, 84) * a * (.24 + .06 * math.sin(t * 3))
ROUTE = [(50.0, 17.6), (48.3, 17.2), (46.6, 16.6), (45.2, 15.3), (43.7, 13.7), (42.7, 12.9), (42.05, 12.55)]
def route(im, cam, t, q):
    """The way the air reached Rome, 6 to 8 January 1985: its path back from the city through the real 10 m winds, smoothed."""
    from scipy.interpolate import PchipInterpolator
    u = np.linspace(0, 1, len(ROUTE)); c = [PchipInterpolator(u, [p[k] for p in ROUTE]) for k in (0, 1)]; k = glide(t, word("month", M["round"]) + .35, M["round_end"] - .15)
    if k < .01: return
    P_ = [cam.project(float(c[0](v)), float(c[1](v)), .004)[:2] for v in np.linspace(0, k, 60)]; m = np.zeros((H, W), np.uint8); cv2.polylines(m, [np.round(np.array(P_) * 16).astype(np.int32)], False, 255, 30, cv2.LINE_AA, 4); im *= 1 - cv2.GaussianBlur(m, (0, 0), 16).astype(f)[..., None] / 255 * .75 * q; strokes(im, [(P_, [(.35 + .65 * i / 59) * q for i in range(60)], 15, (232, 244, 255))], 12, 1.); (x0, y0), (x, y) = P_[-6], P_[-1]; d = math.atan2(y - y0, x - x0); strokes(im, [([(x + 50 * math.cos(d + s), y + 50 * math.sin(d + s)), (x, y)], [q], 14, (240, 248, 255)) for s in (2.5, -2.5)], 8, 1.)
def world(t):
    s = shift(t); fade = ez(t, GO - .1, GO + .3) * (1 - .55 * ez(t, HOME, HOME + .6)) * (1 - ez(t, P1, P1 + .3)); cam, im = globe(t, s, fade); a = airy(t)
    # the hook, the slide
    pair(im, cam, 1 - ez(t, GO - .1, GO + .4)); parallel(im, cam, 41.89, win(t, GO - .2, HOME, .4, .5) * .8, -95, 45)
    title(im, HOOK, 1 - ez(t, M["hook_end"] + .1, M["hook_end"] + .4), y=246, size=122, step=126); title(im, (("Slide America", GOLD), ("across the Atlantic.", PAPER)), win(t, GO, LAND + .05, .3, .25), y=280, size=106, step=108); title(im, (("Right on top.", GOLD),), win(t, LAND + .05, BACK + .1, .25, .25), y=320, size=126)
    if GO < t < HOME + .3:
        x, y, v = cam.project(P["Chicago"]["at"][0], P["Chicago"]["at"][1] + s); q = win(t, GO, HOME + .3, .3, .2); r = ez(t, LAND - .1, LAND + .3) * (1 - ez(t, BACK, BACK + .4)); dot(im, x, y, 11, GOLD, q); text(im, (x - 28, y - 26), "Chicago", 50, GOLD, q, "r", sh=1.); here(im, cam, "Rome", r, "l", PAPER, 50, 30, 26)
        if LAND <= t < LAND + 1.2: g = t - LAND; Y, X = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(X - x, Y - y) - 40 - 420 * g ** .6) / (24 + 50 * g)) ** 2) * 80 * (1 - ez(g, 0, 1.15)))[..., None] * A(1, .80, .56)
    title(im, (("So why does", PAPER), ("Chicago freeze?", GOLD)), win(t, M["ask"], M["chi"] - .02, .25, .25), y=280, size=118)
    # the day
    q = win(t, M["chi"], P1 + .3, .25); title(im, (("20 January", PAPER), ("1985", PAPER)), q, y=280, size=122); here(im, cam, "Chicago", q, "l", GOLD, 58, 28, 0)
    q = win(t, P1E, M["rome_end"] + .35, .3, .3); pair(im, cam, q, 54); card(im, 270, "Chicago", "20 January 1985", P["Chicago"]["low"], q, q, COLD); b = q * ez(t, M["rome"] - .05, M["rome"] + .2); card(im, 440, "Rome", "the same day", P["Rome"]["same"], b, q * ez(t, T_R - .1, T_R + .12), WARM)
    # nothing in its way
    q = win(t, M["open"], 1e9, .4, .3) * (t < DIS)
    if q > .01: streams(im, cam, t, (-135, -72, 38, 74), ez(t, M["open"] + .3, M["open"] + .9) , 520); date(im, t, q, 236); z = word("when", M["open"]) - .1; title(im, (("Open plains", PAPER),), q * (1 - ez(t, z - .15, z + .05)), y=350, size=116); title(im, (("No wall.", GOLD),), q * ez(t, z, z + .25), y=350, size=124); here(im, cam, "Chicago", q, "l", GOLD, 56, 28, 0); z = word("arctic") - .3; x, y, v = cam.project(66, -100); text(im, (x, max(y, 520)), "Arctic", 60, PAPER, win(t, z, z + 1.8, .3, .4) * v, sh=1.)
    # the wall, and the way round
    q = win(t, M["guard"] + .1, P2 + .4, .5, .1)
    if q > .01:
        z, e = word("alps") - .25, M["round"] - .05; c = 1 - ez(t, e, e + .3); heat(im, cam, t, 40, 11.2, 330, q * (1 - .8 * ez(t, RN2[0], RN2[1]))); k = ez(t, z, z + .3) * q; ridge = [cam.project(la, lo)[:2] for la, lo in ((43.9, 7.2), (44.8, 6.8), (45.7, 6.9), (46.1, 8.2), (46.6, 9.8), (47.0, 11.5), (47.0, 13.2))]; strokes(im, [(ridge, [.9] * 7, 6, (255, 226, 170))], 9, k * (.9 - .3 * (1 - c)))
        streams(im, cam, t, (-12, 34, 40, 58), ez(t, M["guard"] + .8, M["guard"] + 1.4), 460, seed=9); x, y, _ = cam.project(47.9, 10.4); text(im, (x, y), "The Alps", 58, PAPER, k, sh=1.); here(im, cam, "Rome", q, "r", GOLD, 56, 28, 14); title(im, (("A warm sea,", WARM), ("and a wall.", PAPER)), q * c, y=280); date(im, t, q * (1 - c), 236); title(im, (("Round the end", PAPER), ("of the Alps", GOLD)), q * (1 - c), y=334, size=100, step=98); route(im, cam, t, q)
    # nine days
    q = ez(t, P2E + .05, P2E + .35); pair(im, cam, q, 54); title(im, (("Nine days apart.", GOLD),), q, y=250, size=122); b = q * ez(t, M["nine"] - .1, M["nine"] + .15); card(im, 400, "Rome", "11 January 1985", P["Rome"]["low"], b, b, COLD); b = q * ez(t, word("chicago", M["nine"]) - .15, word("chicago", M["nine"]) + .1); card(im, 560, "Chicago", "20 January 1985", P["Chicago"]["low"], b, b, COLD); return im
# ---------- photographs
@lru_cache(None)
def photo(n): return cv2.imread(f"{HERE}/data/{n}.jpg")[..., ::-1].astype(f)
def pic(n, cx, cy, w):
    """A window w source pixels wide around (cx, cy)."""
    p = photo(n); k = w / W; b = max(1, k); X = np.float32([[k, 0, cx - k * (W - 1) / 2], [0, k, cy - k * (H - 1) / 2]]); im = cv2.warpAffine(cv2.GaussianBlur(p, (0, 0), .42 * b) if b > 1.15 else p, X, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT); g = im.mean(-1, keepdims=True); im = (g * .25 + im * .75 - 24) * A(1.16, 1.12, 1.24) + A(8, 5, 18); Y = np.linspace(0, 1, H, dtype=f)[:, None, None]; return im * (1 - .55 * np.clip((.40 - Y) / .40, 0, 1) - .45 * np.clip((Y - .68) / .32, 0, 1))
@lru_cache(None)
def flakes(): return np.random.default_rng(12).random((260, 5))
def snowfall(im, t, a):
    lay = np.zeros((H, W), np.uint8)
    for x, y, z, p, q in flakes(): v = .10 + .16 * z; yy = (y + t * v) % 1.08 * H - 40; xx = x * W + 26 * math.sin(t * (.6 + p) + q * 7); cv2.circle(lay, (int(xx * 16), int(yy * 16)), int((1.6 + 3.6 * z * z) * 16), int(110 + 120 * p), -1, cv2.LINE_AA, 4)
    k = cv2.GaussianBlur(lay, (0, 0), 1.3).astype(f)[..., None] / 255 * a * .8; im *= 1 - k; im += k * A(238, 240, 252)
def still(t, n, a, T, name, day_, v, sub, note, box):
    u = (t - a) / 6; im = pic(n, box[0] + box[3] * u, box[1] + box[4] * u, box[2] * (1 - .06 * u)); k = ez(t, a + .1, a + .4); z = ez(t, T - .1, T + .15); text(im, (W / 2, 250), name, 124, PAPER, k, face="Gloock-Regular", sh=1.); text(im, (W / 2, 346), day_, 48, PAPER, k, sh=1.); wa, wb = font("Inter-Bold", 150).getlength(deg(v)), font("Inter-Bold", 100).getlength(degf(v)); x = W / 2 - (wa + 54 + wb) / 2; text(im, (x, 478), deg(v), 150, COLD, z, "l", sh=1.); text(im, (x + wa + 54, 490), degf(v), 100, COLD, z, "l", sh=1.); text(im, (W / 2, 596), sub, 38, PAPER, ez(t, T + .5, T + .8), sh=1.); text(im, (W / 2, 1625), note, 28, PAPER, k * .85, sh=.9); return im
def chicago(t): return still(t, "chi", P1, T_C, "Chicago", "20 January 1985", P["Chicago"]["low"], "The coldest on record there", "Photo: another Arctic spell, January 2014", (683, 1080, 1150, 30, -20))
def rome(t): im = still(t, "roma", P2, T_S, "Rome", "11 January 1985", P["Rome"]["low"], "Ciampino airport, records since 1951", "Photo: a later snow, February 2012", (840, 1080, 1210, 60, 0)); snowfall(im, t, .9); return im
@lru_cache(1)
def last(): return world(DIS - .01)
def scene(t):
    if DIS <= t < DIS + .55: k = ez(t, DIS, DIS + .55); return last() * (1 - k) + world(t) * k
    for a, b, q in ((P1, P1E, chicago), (P2, P2E, rome)):
        if a <= t < b + .35:
            k = ez(t, a, a + .35) * (1 - ez(t, b, b + .35)); return q(t) if k > .995 else world(t) * (1 - k) + q(t) * k
    return world(t)
def cover():
    cam = G.Cam(44, -38, 1.98, 42, 1150, 0); im = G.earth(3., cam, air=(at_day(0, 20.5), 1.)); pair(im, cam, 1, 66); title(im, HOOK, 1, 316, 126, 128, 1.); text(im, (850, 1640), "warmsector.com", 31, PAPER, .92, sh=.7); return np.clip(im, 0, 255).astype(np.uint8)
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
