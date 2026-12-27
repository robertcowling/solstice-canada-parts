"""film.py: "Flip Australia over the equator, and Melbourne lands right on Athens." Built from the California/Chile film.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); SL = -121.23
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
        if re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") and w != "those," or len(cur) >= 4 and w.lower() not in ("as", "a", "the", "from", "an", "in", "of", "to", "and", "half", "behind", "than", "three", "one", "those,") and left(b) >= (2 if len(" ".join(x[2] for x in cur)) > 24 else 3) and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(M["nobody"] - .1, 999)]
def caption(im, t, y=1470):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06 and not any(q0 <= a < q1 for q0, q1 in QUIET):
            k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, int(min(54, 54 * 880 / font("Inter-Bold", 54).getlength(s))), PAPER, k, sh=1.)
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
    """South America's glowing outline, th from 0 (at home) to pi (flipped), s degrees east."""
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
# ---------- moves, photographs, pins (from the California film)
def glide(t, a, b): x = min(max((t - a) / (b - a), 0), 1); return x * x * (3 - 2 * x) * .6 + ez(x) * .4
def hold(keys, t):
    for a, b in zip(keys, keys[1:]):
        if t < b[0]: k = max(0, ez(t, a[0], b[0]) * .82 + (t - a[0]) / (b[0] - a[0]) * .18); return tuple(p + (q - p) * k for p, q in zip(a[1:], b[1:]))
    return keys[-1][1:]
def title(im, L, a, y=300, size=118, step=114, sh=.9):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=sh)
def parallel(im, cam, la, a, a0=-150, a1=60, w=2.2, c=(244, 190, 112)):
    if a > .01: strokes(im, [(q, [.95] * len(q), w, c) for q in seg(cam, la, a0, a1, 260)], 5, a)
@lru_cache(None)
def photo(n): return cv2.imread(f"{HERE}/data/{n}.jpg")[..., ::-1].astype(f)
def pic(n, cx, cy, w, ow=W, oh=H):
    """A window w source pixels wide around (cx, cy), at ow x oh, sampled finely enough not to shimmer."""
    p = photo(n); k = w / ow; b = max(1, k); X = np.float32([[k, 0, cx - k * (ow - 1) / 2], [0, k, cy - k * (oh - 1) / 2]]); return cv2.warpAffine(cv2.GaussianBlur(p, (0, 0), .42 * b) if b > 1.15 else p, X, (ow, oh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
def scrim(im, y, s, k): im *= 1 - (np.exp(-((np.arange(H, dtype=f) - y) / s) ** 2) * k)[:, None, None]
@lru_cache(None)
def round_mask(w, h, r=26): m = Image.new("L", (w * 4, h * 4), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), r * 4, fill=255); return np.asarray(m.resize((w, h), Image.LANCZOS)).astype(f) / 255
def card(im, src, cx, cy, w, h, col, tag, a, xy, live=0.):
    """A photograph held above the map by a fine line to its own dot."""
    if a <= .01: return
    cy = cy + 22 * (1 - a); top = int(round(cy - h / 2)); lft = int(round(cx - w / 2)); x, y = xy
    strokes(im, [([(cx, top + h), (cx, top + h + 26), (x, y - 16)], [a, a], 3, col)], 4, .9)
    m = round_mask(w, h); sh = np.zeros((H, W), f); sh[top:top + h, lft:lft + w] = m; sh = cv2.GaussianBlur(sh, (0, 0), 20); im *= 1 - sh[..., None] * .55 * a
    e = round_mask(w + 8, h + 8, 30)[..., None] * a; r = im[top - 4:top + h + 4, lft - 4:lft + w + 4]; r *= 1 - e; r += e * A(*col)
    p = pic(src[0], src[1], src[2], src[3] * (1 - .035 * live), w, h); g = np.linspace(0, 1, h, dtype=f)[:, None, None]; p = np.clip(p * (1 - .55 * np.clip((g - .74) / .26, 0, 1)), 0, 255); k = m[..., None] * a; r = im[top:top + h, lft:lft + w]; r *= 1 - k; r += k * p
    text(im, (cx, top + h - 40), tag, 38, col, a, sh=1.)
def pin(im, xy, name, side, col, a, dy=0):
    if a <= .01: return
    x, y = xy; dot(im, x, y, 11, col, a); text(im, (x + (28 if side == "l" else -28), y + dy), name, 46, col, a, side, sh=1.)
def ring(im, x, y, t, q, r=32):
    Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - r - 8 * math.sin(t * 6)) / 3.6) ** 2) * 150 * q)[..., None].astype(f) * A(1, .86, .56)
def flow(cam, t, pts, spread, n, speed, col, i0=0, w=2.4, cross=1.):
    from scipy.interpolate import PchipInterpolator
    C = [PchipInterpolator(np.linspace(0, 1, len(pts)), [p[k] for p in pts]) for k in (0, 1)]; L = []
    for g in gusts()[i0:i0 + n]:
        u = (g[1] + t * speed * (.7 + .6 * g[2])) % 1; o = (g[0] - .5) * 2 * spread; q = np.linspace(max(0, u - .2), u, 16); P_ = [cam.project(float(C[0](v)) + o * (1 - cross), float(C[1](v)) + o * cross, .004) for v in q]; L.append(([p[:2] for p in P_], [(v - u + .2) / .2 * math.sin(math.pi * u) ** .5 * p[2] * (.55 + .45 * g[2]) for v, p in zip(q, P_)], w + 1.4 * g[4], col))
    return L
# ---------- places
AU = {"Melbourne": (-37.81, 144.96), "St Kilda Pier": (-37.865, 144.965), "Mount Buller": (-37.15, 146.44), "Coober Pedy": (-29.01, 134.75)}
REAL = {"Athens": (37.98, 23.73), "Santorini": (36.40, 25.43), "Gharyan": (32.17, 13.02)}
def at(n): la, lo = AU[n]; return -la, lo + SL
FLIP, OVER, GO, LAND = -.55, word("equator") + .15, word("equator") - .15, word("right") + .05
def theta(t): return math.pi * glide(t, FLIP, OVER)
def shift(t): return SL * glide(t, GO, LAND)
CUTS = [M["same"] - .2, M["change"] - .2]; END = M["nobody"] + .3
SUN_N, SUN_S = G.SUN, np.array([-.55, .45, -.60])
CAM = [(-.4, -17, 124, 1.50, 1140, 0), (OVER, 8, 92, 1.72, 1130, 0), (LAND, 33, 24.5, .62, 1150, 4), (M["hook_end"] + .1, 35.5, 23.9, .46, 1190, 5), (M["roots"] + .7, 37.9, 23.72, .27, 1215, 6), (M["roots_end"], 38.0, 23.72, .255, 1215, 6), (M["look_end"], 35.6, 22.0, .56, 1215, 6), (M["peng"] + .8, 37.9, 23.72, .20, 1215, 6), (M["cats_end"], 38.0, 23.72, .185, 1215, 6), (M["ski"] + 1.0, 36.8, 25.3, .24, 1215, 6), (M["aeg_end"], 36.9, 25.3, .23, 1215, 6), (M["coober"] + 1.3, 30.9, 13.3, .36, 1215, 6), (M["trick_end"] + .4, 31.0, 13.3, .34, 1215, 6)]
CX, CY, CW, CHH = (285, 795), 720, 490, 470
STOPS = [  # Australia: from, place, photo, tag / the other side: from, place, photo, tag / until, side of each name, heading, line under it, when the line comes
    (M["roots"] + .5, "Melbourne", ("fest", 640, 420, 700), "Greek Melbourne", word("greek") - .2, "Athens", ("acropolis", 640, 430, 820), "Athens", M["look"] + .1, "One big Greek city.", "171,480 people with Greek roots (2021 census)", word("greek") + .3),
    (M["peng"] - .1, "St Kilda Pier", ("peng", 660, 520, 900), "Melbourne", M["cats"] - .15, "Athens", ("cat", 470, 428, 880), "Athens", M["ski"] - .06, "1,400 penguins.", "St Kilda Pier, 6 km from the city centre", M["peng"] + 1.7),
    (M["ski"] + .15, "Mount Buller", ("buller", 760, 520, 800), "Australia", word("aegean") - .2, "Santorini", ("santorini", 700, 470, 800), "Greece", M["coober"] - .06, "Skiing, by Santorini.", "Mount Buller, 1,805 m", M["aeg"] + .1),
    (M["coober"] + .35, "Coober Pedy", ("coober", 640, 500, 900), "Australia", M["homes"] - .1, "Gharyan", ("gharyan", 700, 520, 1000), "Libya", M["same"] + .1, "Homes underground.", "Dug into the rock, out of the heat", M["trick"] - .1)]
def world(t):
    """One unbroken shot: Australia turns over, lands on Greece, and every pair is pinned to the map."""
    th, s = theta(t), shift(t); k = hold(CAM, t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); G.SUN = SUN_N; im = G.earth(t, cam); parallel(im, cam, 0, (1 - ez(t, LAND - .8, LAND)) * .85, -20, 179, 2.2, (196, 204, 255)); continent(im, cam, th, s)
    on = max(win(t, a - .1, u, .3, .24) for a, *_, u, _, _, _ in STOPS); scrim(im, 300, 270, .30 + .34 * on)
    a = 1 - ez(t, M["hook_end"] + .25, M["hook_end"] + .6); title(im, (("Flip Australia over.", PAPER), ("Melbourne lands", PAPER), ("on Athens.", GOLD)), a, y=262, size=112, step=114)
    q = 1 - ez(t, M["roots"] + .4, M["roots"] + .7); la, up = -37.81 * math.cos(th), .42 * math.radians(37.81) * math.sin(th); x, y, v = cam.project(la, 144.96 + s, up); X, Y, V = cam.project(*REAL["Athens"]); z = ez(t, LAND - .3, LAND + .1)
    dot(im, X, Y, 10, COLD, q * V); text(im, (X + 26, Y - 26), "Athens", 46, COLD, q * V, "l", sh=1.); dot(im, x, y, 11, GOLD, q * v); text(im, (x - 28, y + 24 * z), "Melbourne", 50, GOLD, q * v, "r", sh=1.)
    if LAND <= t < LAND + 1.2: g = t - LAND; r = 40 + 420 * g ** .6; Yg, Xg = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(Xg - X, (Yg - Y) / .92) - r) / (24 + 50 * g)) ** 2) * 80 * (1 - ez(g, 0, 1.15)))[..., None] * A(1, .80, .56)
    for a0, au, pa, ta, b0, ot, pb, tb, e, h1, h2, th2 in STOPS:
        a = win(t, a0, e, .3, .24); b = win(t, b0, e, .3, .24)
        if a <= .01 and b <= .01: continue
        (x0, y0, _), (x1, y1, _) = cam.project(*at(au)), cam.project(*REAL[ot]); u = (t - a0) / (e - a0)
        if math.hypot(x0 - x1, y0 - y1) < 60: x0, x1 = min(x0, 520) - 14, max(x1, 520) + 26
        card(im, pa, CX[0], CY, CW, CHH, GOLD, ta, a, (x0, y0), u); card(im, pb, CX[1], CY, CW, CHH, COLD, tb, b, (x1, y1), u); lo = y1 > y0 + 8
        pin(im, (x0, y0), au, "r", GOLD, a, 0 if abs(y0 - y1) > 50 else 0); pin(im, (x1, y1), ot, "l", COLD, b)
        if ot == "Athens" and pb[0] == "cat":
            c = ez(t, M["cats"] - .1, M["cats"] + .15); title(im, ((h1, PAPER),), a * (1 - c), 290, 112); title(im, (("And the cats.", COLD),), b * c, 290, 112); text(im, (W / 2, 392), h2, 38, GOLD, ez(t, th2, th2 + .3) * a * (1 - c), sh=1.)
        else: title(im, ((h1, PAPER),), a * ez(t, (b0 if au in ("Mount Buller", "Coober Pedy") else a0) - (0 if au != "Coober Pedy" else 3.2), (b0 if au in ("Mount Buller", "Coober Pedy") else a0) + (.3 if au != "Coober Pedy" else -2.9)), 290, 94); text(im, (W / 2, 392), h2, 38, GOLD, ez(t, th2, th2 + .3) * a, sh=1.)
    return im
# ---------- why: both summers at once, in real ERA5 temperatures. Melbourne's half is turned over, so the equator is at the foot of both
@lru_cache(None)
def era(): z = np.load(f"{HERE}/data/era5.npz"); return {k: z[k].astype(f) for k in z.files}
def heat(c, day=0):
    """2 m temperature to colour: deep blue, pale blue, cream, orange, dark red."""
    x = [-30, 4, 13, 19, 25, 30, 35, 39, 46] if day else [-30, -5, 5, 12, 18, 23, 28, 34, 44]; p = [(26, 22, 84), (34, 58, 146), (52, 112, 190), (112, 166, 208), (214, 190, 172), (240, 160, 96), (232, 104, 62), (196, 52, 48), (120, 18, 44)]; return np.stack([np.interp(c, x, [q[i] for q in p]) for i in range(3)], -1).astype(f)
def grid(c): X, Y = np.meshgrid((np.arange(W, dtype=f) + .5 - W / 2) / c.f, (c.cy - np.arange(H, dtype=f) - .5) / c.f); _, p, h, _, _, _ = G.sphere(c, X, Y, 1.); la, lo = G.ll(p); return la.astype(f), lo.astype(f), h
def lay(im, c, z, west, north, a, g=None, day=0):
    """A temperature field laid on the globe; the ground's own light and dark still show through."""
    la, lo, h = g or grid(c); v = cv2.remap(z, ((lo - west) * 4).astype(f), ((north - la) * 4).astype(f), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); e = (h * G.S(lo, west + .5, west + 6) * (1 - G.S(lo, west + (z.shape[1] - 1) / 4 - 6, west + (z.shape[1] - 1) / 4 - .5)) * (1 - G.S(la, north - 5, north - .3)) * G.S(la, north - (z.shape[0] - 1) / 4 + .3, north - (z.shape[0] - 1) / 4 + 5)).astype(f)[..., None]
    lum = im.mean(-1, keepdims=True); k = a * .80 * e; return im * (1 - k) + heat(v, day) * (.62 + .55 * np.clip(lum / 120, 0, 1.2)) * k
@lru_cache(None)
def shore():
    """Real coastlines, as points."""
    d = np.load(f"{HERE}/data/shore.npz")["line"].astype(float); return [p[~np.isnan(p[:, 0])] for p in np.split(d, np.flatnonzero(np.isnan(d[:, 0]))) if len(p) > 4]
def coast(im, c, box, w=2, a=.9):
    l = np.zeros((H, W), np.uint8)
    for p in shore():
        if p[:, 0].max() < box[0] or p[:, 0].min() > box[1] or p[:, 1].max() < box[2] or p[:, 1].min() > box[3]: continue
        x, y, v = projv(c, p[:, 0], p[:, 1], np.zeros(len(p))); v &= np.abs(x) + np.abs(y) < 9000; k = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
        for i in np.flatnonzero(v[:-1] & v[1:]): cv2.line(l, tuple(map(int, k[i])), tuple(map(int, k[i + 1])), 255, w, cv2.LINE_AA, 4)
    l = l.astype(f)[..., None] / 255 * a; im *= 1 - cv2.GaussianBlur(l, (0, 0), 4)[..., None] * .5; return im * (1 - l) + l * A(255, 240, 214)
WLA, WZ = 49.5, 1.02
def half(t, south):
    c = G.Cam(-WLA if south else WLA, (144.96 if south else 23.73), WZ - .03 * ez(t, CUTS[0], CUTS[1]), 42, H - 880 if south else 880, 0); G.SUN = SUN_S if south else SUN_N; im = G.earth(t, c); G.SUN = SUN_N; e = era(); a = ez(t, word("not", M["same"]) - .1, M["nums"] + .3)
    im = lay(im, c, e["jan" if south else "jul"], *((95, -15) if south else (-20, 78)), a); im = coast(im, c, (-80, -5, 90, 180) if south else (5, 80, -30, 85)); return c, im[::-1].copy() if south else im
def why(t):
    c, a = half(t, 0); _, b = half(t, 1); n, d, y, o = M["nums"], M["desert"], M["beyond"], M["ocean"]; ov = np.zeros((H, W, 3), f); ow = np.zeros((H, W, 3), f); lo = 23.73
    k = win(t, d - .1, o - .1, .5, .6)
    if k > .01: strokes(ov, flow(c, t, [(20, lo - 5), (27, lo - 3), (33, lo - 1), (39.5, lo)], 7, 110, .34, (255, 214, 150), 0, 3.0, 0.), 6, k)
    k = ez(t, o + .2, o + 1.2)
    if k > .01: strokes(ow, flow(c, t, [(66, lo + 13), (57, lo + 9), (48, lo + 4), (39, lo)], 9, 150, .34, (190, 226, 255), 0, 3.0, 0.), 6, k)
    ow += ov; im = np.empty_like(a); im[:, :W // 2] = a[:, 270:810] + ov[:, 270:810] * (1 - a[:, 270:810] / 330).clip(.2, 1); im[:, W // 2:] = b[:, 270:810] + ow[:, 270:810] * (1 - b[:, 270:810] / 330).clip(.2, 1)
    im *= 1 - np.exp(-((np.arange(W, dtype=f) - W / 2) / 5) ** 2)[None, :, None] * .9; scrim(im, 300, 270, .66); scrim(im, 1400, 150, .5)
    X, Y, _ = c.project(37.9, lo)
    for dx, nme, mth, v, col, tv in ((-270, "Athens", "July average", "28\u00b0C", WARM, word("twenty-eight") - .1), (270, "Melbourne", "January average", "20\u00b0C", COLD, word("twenty.", n) - .1)):
        cx = 270 if dx < 0 else 810; dot(im, X + dx, Y, 10, PAPER, 1); text(im, (X + dx, Y + 46), nme, 42, PAPER, 1, sh=1.); q = ez(t, tv, tv + .2); text(im, (cx, 1330), v, 112, col, q, sh=1.); text(im, (cx, 1404), mth, 34, PAPER, q, sh=1.)
    q = win(t, y + .5, CUTS[1] + .1, .4); text(im, (270, 640), "Europe", 64, PAPER, q, face="Gloock-Regular", sh=1.); r = win(t, word("cold", o) - .1, CUTS[1] + .1, .4); text(im, (810, 720), "Southern Ocean", 46, PAPER, r, face="Gloock-Regular", sh=1.); r = win(t, word("antarctica") - .2, CUTS[1] + .1, .3); text(im, (810, 505), "Antarctica", 58, PAPER, r, face="Gloock-Regular", sh=1.)
    g = word("not", M["same"]) - .08; z = win(t, M["same"] + .1, n - .02, .25, .2); text(im, (W / 2, 280), "Same summer?", 116, PAPER, z, face="Gloock-Regular", sh=1.); text(im, (W / 2, 396), "Not even close.", 104, GOLD, z * ez(t, g, g + .22), face="Gloock-Regular", sh=1.)
    title(im, (("Eight degrees", PAPER), ("apart.", GOLD)), win(t, word("twenty.", n) - .1, d + .05, .25, .2), 280, 108, 112); title(im, (("Both get", PAPER), ("desert heat.", WARM)), win(t, d + .1, y + .1, .25, .2), 270, 108, 112); title(im, (("But look", PAPER), ("what's beyond.", GOLD)), win(t, y + .15, o + .1, .25, .2), 270, 108, 112); title(im, (("Nothing but", PAPER), ("cold ocean.", COLD)), win(t, o + .15, CUTS[1] + .1, .25, .2), 270, 108, 112)
    return im
# ---------- the cool change: 25 January 2019, real ERA5 hour by hour
HIT = word("forty-two") + .55; NINE = M["nine_end"]
def hour(t):
    """Hours into the ERA5 day. The model's front reaches the city as the thermometer starts to fall."""
    return float(np.interp(t, [CUTS[1], HIT, NINE, END + .5], [6.5, 10.1, 13.0, 15.0]))
def field(h, k): z = era()[k]; i = min(max(int(h), 0), len(z) - 2); w = h - i; return z[i] * (1 - w) + z[i + 1] * w
def change(t):
    k = hold([(CUTS[1] - .1, -40.2, 144.4, .46, 1060, 0), (HIT, -38.9, 144.7, .27, 1090, 0), (END + .4, -38.6, 144.8, .23, 1090, 0)], t); c = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); G.SUN = SUN_S; im = G.earth(t, c); G.SUN = SUN_N; h = hour(t); im = lay(im, c, field(h, "day"), 95, -15, 1., day=1); im = coast(im, c, (-60, -20, 120, 165), 3); im = streaks(im, c, t, h); scrim(im, 340, 330, .62)
    x, y, _ = c.project(*AU["Melbourne"]); dot(im, x, y, 12, PAPER, 1); ring(im, x, y, t, 1.); text(im, (x + 34, y - 40), "Melbourne", 52, PAPER, 1, "l", sh=1.)
    a = ez(t, M["jan"] - .05, M["jan"] + .25); q = 1 - a; title(im, (("Then the wind", PAPER), ("turns.", COLD)), win(t, CUTS[1] + .1, M["jan"] + .02, .25, .2), 290, 120, 122)
    v = 42.3 - 11.5 * ez(t, HIT, NINE - .1); m = 9 * ez(t, HIT, NINE - .1); s = ez((42.3 - v) / 11.5); col = tuple(p * (1 - s) + r * s for p, r in zip(WARM, COLD)); text(im, (W / 2, 330), f"{v:.1f}\u00b0C", 190, col, a, sh=1.); text(im, (W / 2, 470), f"2.{int(round(m)):02d}pm", 74, PAPER, a, sh=1.); text(im, (W / 2, 540), "Melbourne city, 25 January 2019", 38, PAPER, a, sh=1.); return im
def streaks(im, c, t, h):
    """The model's own wind: short trails of air that move the way it blew."""
    r = np.random.default_rng(12); n = 520; la0, lo0, ph, sp = -53 + 24 * r.random(n), 130 + 30 * r.random(n), r.random(n), .5 + .5 * r.random(n); u, v = field(h, "u"), field(h, "v"); S = lambda z, la, lo: cv2.remap(z, ((lo - 95) * 4).astype(f).reshape(-1, 1), ((-15 - la) * 4).astype(f).reshape(-1, 1), cv2.INTER_LINEAR)[:, 0]
    age = (ph + t * .42) % 1; cyc = np.floor(ph + t * .42); la, lo = la0 + 3 * np.sin(cyc * 7.1 + lo0), lo0 + 3 * np.cos(cyc * 5.3 + la0); P_ = []
    for _ in range(26): P_.append((la.copy(), lo.copy())); a, b = S(u, la, lo), S(v, la, lo); la += b * .020; lo += a * .020 / np.cos(np.radians(la))
    L = []; e = 10 + age * 15; T = S(field(h, "day"), la0, lo0)
    for i in range(n):
        j = int(e[i]); q = [c.project(P_[k][0][i], P_[k][1][i], .003)[:2] for k in range(max(0, j - 10), j + 1)]; al = [(k + 1) / 11 * math.sin(math.pi * age[i]) * .8 * sp[i] for k in range(len(q))]; w = min(max((T[i] - 20) / 14, 0), 1); L.append((q, al, 2.4, tuple(p * w + z * (1 - w) for p, z in zip((255, 226, 180), (206, 232, 255)))))
    strokes(im, L, 4, .9); return im
SCENES = [world, why, change]
def scene(t):
    i = sum(t >= c for c in CUTS); b = .3
    if i and t < CUTS[i - 1] + b: k = ez(t, CUTS[i - 1], CUTS[i - 1] + b); return SCENES[i - 1](t) * (1 - k) + SCENES[i](t) * k
    return SCENES[i](t)
def frame(t):
    im = scene(t); caption(im, t); brand(im); g = np.random.default_rng(int(t * FPS)).normal(0, 1.5, (H // 2, W // 2, 1)).astype(f); im += cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]; return np.clip(im, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    cv2.setNumThreads(3)
    if sys.argv[1] == "--stills":
        o = [cv2.resize(frame(float(t)), (432, 768), interpolation=cv2.INTER_AREA) for t in sys.argv[3:]]; k = 7; o += [o[0] * 0] * (-len(o) % k if len(o) > k else 0); Image.fromarray(np.vstack([np.hstack(o[i:i + k]) for i in range(0, len(o), k)])).save(sys.argv[2], quality=92)
    if sys.argv[1] == "--one": Image.fromarray(frame(float(sys.argv[3]))).save(sys.argv[2], quality=94)
    if sys.argv[1] == "--part":
        import imageio_ffmpeg
        i, n = int(sys.argv[2]), int(sys.argv[3]); N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k / FPS).tobytes())
        p.stdin.close(); assert p.wait() == 0
    if sys.argv[1] == "--cover": im = world(M["hook_end"] + .02); brand(im); Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(sys.argv[2], quality=95)
