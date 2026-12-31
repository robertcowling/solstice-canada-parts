"""film.py: Atlanta just got a beach. Australia turns over and Sydney lands on Atlanta, Oz on Kansas, the Gold Coast on Sydney, Florida.
Built by build.sh from src/. py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); SL = 124.4
GOLD, PAPER, COLD, WARM, REEF = (255, 214, 140), (255, 250, 242), (176, 208, 255), (255, 178, 120), (110, 240, 226); ICE, OZ = (14, 38, 84), (70, 235, 150)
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
        if re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") or len(cur) >= 4 and w.lower() not in ("as", "a", "the", "from", "an", "in", "of", "to", "and", "on", "that", "by", "two", "its", "it's", "this", "us", "air") and left(b) >= (2 if len(" ".join(x[2] for x in cur)) > 24 else 3) and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(M["nobody"] - .1, 999)]
def caption(im, t, y=1470):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06 and not any(q0 <= a < q1 for q0, q1 in QUIET):
            k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, int(min(54, 54 * 880 / font("Inter-Bold", 54).getlength(s))), PAPER, k, sh=1.)
def brand(im, a=.92): text(im, (W / 2, 1562), "warmsector.com", 31, PAPER, a, sh=.7)
# ---------- the continent that flips
@lru_cache(None)
def lines(n): d = np.load(f"{HERE}/data/lines.npz")[n].astype(float); return [p[~np.isnan(p[:, 0])] for p in np.split(d, np.flatnonzero(np.isnan(d[:, 0]))) if len(p) > 4]
def outline(): return lines("aus")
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
    strokes(im, [([(cx, top + h), (cx, top + h + 26), (x, y - 16)], [a * ez(y, 1050, 1110)] * 2, 3, col)], 4, .9)
    m = round_mask(w, h); sh = np.zeros((H, W), f); sh[top:top + h, lft:lft + w] = m; sh = cv2.GaussianBlur(sh, (0, 0), 20); im *= 1 - sh[..., None] * .55 * a
    e = round_mask(w + 8, h + 8, 30)[..., None] * a; r = im[top - 4:top + h + 4, lft - 4:lft + w + 4]; r *= 1 - e; r += e * A(*col)
    p = pic(src[0], src[1], src[2], src[3] * (1 - .035 * live), w, h)
    if len(src) > 4 and src[4]:      # turned about its middle, always filling the frame
        q = math.radians(src[4]); z = abs(math.cos(q)) + max(w / h, h / w) * abs(math.sin(q)); p = cv2.warpAffine(p, cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), src[4], z), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    g = np.linspace(0, 1, h, dtype=f)[:, None, None]; p = np.clip(p * (1 - .55 * np.clip((g - .74) / .26, 0, 1)), 0, 255); k = m[..., None] * a; r = im[top:top + h, lft:lft + w]; r *= 1 - k; r += k * p
    text(im, (cx, top + h - 40), tag, 38, col, a, sh=1.)
def pin(im, xy, name, side, col, a, dy=0):
    if a <= .01: return
    x, y = xy; dot(im, x, y, 11, col, a); text(im, (x + (28 if side == "l" else -28), y + dy), name, 46, col, a, side, sh=1.)
def ring(im, x, y, t, q, r=32):
    Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - r - 8 * math.sin(t * 6)) / 3.6) ** 2) * 150 * q)[..., None].astype(f) * A(1, .86, .56)
def grid(c): X, Y = np.meshgrid((np.arange(W, dtype=f) + .5 - W / 2) / c.f, (c.cy - np.arange(H, dtype=f) - .5) / c.f); _, p, h, _, _, _ = G.sphere(c, X, Y, 1.); la, lo = G.ll(p); return la.astype(f), lo.astype(f), h
# ---------- places: one wide map throughout, and every match leaves its pin lit
AU = {"Sydney": (-33.868, 151.209), "Gold Coast": (-27.968, 153.409), "Bathurst": (-33.447, 149.558), "Marree": (-29.533, 137.466), "Hobart": (-42.807, 147.258), "Tasmania": (-42.1, 146.5)}
REAL = {"Atlanta": (33.749, -84.388), "Oz": (37.5, -94.95), "Sydney FL": (27.963, -82.207), "Talladega": (33.567, -86.066), "Randolph": (29.530, -98.279), "Burlington": (42.678, -88.276), "Chicago": (41.88, -87.68)}
def at(n): la, lo = AU[n]; return -la, lo + SL - 360
QUIET += [(-1., M["flip"] - .1), (M["coin"] - .1, 999)]             # the big titles already say it
CHOC = (240, 178, 122); CUT = M["flip"] - .14                 # from the beach to Australia at home
FLIP, OVER, GO, LAND = CUT - .1, M["slide"] - .05, M["slide"] + .02, word("lands.", M["lands"]) + .12
def theta(t): return math.pi * glide(t, FLIP, OVER)
def shift(t): return SL * glide(t, GO, LAND)
def follow(t):
    """The camera keeps the continent in the middle while the Earth goes by beneath it."""
    th, s = theta(t), shift(t); u, v = (min(max((t - a) / (b - a), 0), 1) for a, b in ((FLIP, OVER), (GO, LAND))); b = .45 * math.sin(math.pi * u) ** 2 + .8 * math.sin(math.pi * v) ** 2
    return (-25.5 * math.cos(th), 133.4 + s, 1.02 + .40 * b, 1085 + 10 * b)
X0 = LAND + .1; B = M["where"]
# when, latitude, longitude, distance, screen centre. Never closer than several states across, and never a dash.
CAM = [(X0, 25.5, 257.8, 1.02, 1085), (M["oz"] - .1, 33.6, 265.6, .66, 1110), (M["oz"] + 1.5, 35.4, 265.4, .42, 1130), (M["gold"] - .1, 35.4, 265.6, .405, 1130), (M["gold"] + 1.6, 29.9, 272.6, .41, 1120), (M["looking"], 29.9, 272.8, .395, 1120), (M["bath"] + 1.1, 33.7, 272.0, .41, 1235), (M["choc"] - .1, 33.8, 272.0, .39, 1235), (M["choc"] + 1.6, 41.5, 270.0, .425, 1235), (M["canb"] + .2, 41.5, 270.1, .405, 1235), (M["chi"] + .2, 41.5, 270.1, .40, 1235), (M["aus"] + .1, 41.0, 270.9, .375, 1150), (M["him"] + .9, 40.6, 270.9, .37, 1150), (B - .4, 31.0, 264.6, .50, 1150), (M["coin"] - .5, 31.2, 264.8, .47, 1150), (M["coin"] + 1.7, 34.4, 270.2, .66, 1120), (M["nobody"] + .4, 34.4, 270.2, .64, 1120)]
def camkeys(t):
    if t < X0: return follow(t)
    for a, b in zip(CAM, CAM[1:]):
        if t < b[0]: u = (t - a[0]) / (b[0] - a[0]); e = ez(u) * .55 + u * u * (3 - 2 * u) * .45; return tuple(p + (q - p) * e for p, q in zip(a[1:3], b[1:3])) + (math.exp(math.log(a[3]) + (math.log(b[3]) - math.log(a[3])) * e), a[4] + (b[4] - a[4]) * e)
    return CAM[-1][1:]
CX, CY, CW, CHH = (285, 795), 720, 490, 470
def boom(im, x, y, e, a=1., r=150):
    for d in (0, .28): (ring(im, x, y, 0, a * 1.3 * (1 - ez(e - d, 0, 1.1)), 24 + r * (e - d) ** .6) if 0 < e - d < 1.1 else None)
def poly(im, cam, n, col, fill, a, w=4, glow=9, live=None):
    if a <= .01: return
    for p in lines(n):
        x, y, v = projv(cam, p[:, 0], p[:, 1], np.zeros(len(p)))
        if v.sum() < 4 or np.abs(x[v]).max() > 30000: continue
        if fill > 0:
            m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.stack([x, y], 1) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); m = m.astype(f)[..., None] / 255; k = m * fill * a
            if live is not None: Y, X = np.mgrid[:H, :W].astype(f); k = k * (.82 + .30 * np.exp(-((((X + Y * .5) / 420 - live * .9) % 2.4 - 1.2) / .22) ** 2))[..., None]
            im[:] = im * (1 - k) + A(*col) * k + cv2.GaussianBlur(m, (0, 0), 38)[..., None] * A(*col) * .30 * a * fill
        strokes(im, [(list(zip(x, y)), [a] * len(x), w, col)], glow, 1.)
def states(im, cam, a):
    if a <= .01: return
    l = np.zeros((H, W), np.uint8)
    for p in lines("states"):
        x, y, v = projv(cam, p[:, 0], p[:, 1], np.zeros(len(p))); ok = v & (np.abs(x) < 9000) & (np.abs(y) < 9000)
        if ok.any() and x[ok].max() > 0 and x[ok].min() < W and y[ok].max() > 0 and y[ok].min() < H:
            k = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
            for i in np.flatnonzero(ok[:-1] & ok[1:]): cv2.line(l, tuple(map(int, k[i])), tuple(map(int, k[i + 1])), 255, 2, cv2.LINE_AA, 4)
    im += l.astype(f)[..., None] / 255 * A(150, 160, 215) * .55 * a
# ---------- real satellite ground, dimmed to the film's dusk
GR = [("g_kan", -97.4, 40.8, 420), ("g_south", -88.4, 37.8, 420), ("g_atl", -86.0, 35.2, 600), ("g_fla", -84.6, 30.8, 420), ("g_tal", -86.85, 34.8, 1200), ("g_san", -98.95, 30.8, 1200), ("g_bur", -89.4, 44.1, 1200)]
def dusk(g, sea, far):
    lum = g.mean(-1, keepdims=True); g = lum + (g - lum) * .75; water = np.clip((g[..., 2:] - g[..., :1] - 16) / 14, 0, 1) * np.clip((60 - lum) / 30, 0, 1); water = np.maximum(water, far); land = (np.clip(g, 0, 255) / 255) ** .92 * 215 * A(.90, .86, 1.04) + A(15, 13, 26); return land * (1 - water) + (sea + (lum - 25) * A(.04, .06, .09) * (1 - far)) * water
def ground(im, cam, d):
    a = 1 - ez(d, .075, .16)
    if a <= .01: return im
    la, lo, h = grid(cam); w0 = (G.mix("land", la[::16, ::16], lo[::16, ::16]) < 6) & h[::16, ::16]; sea = np.clip(np.median(im[::16, ::16][w0], 0), 0, 120).astype(f) if w0.sum() > 250 else A(22, 38, 92); q0 = d * .768 / W * 57.3; any_ = np.zeros((H, W, 1), f); far = 1 - np.clip(cv2.GaussianBlur(cv2.resize(G.mix("land", la[::4, ::4], lo[::4, ::4]), (W, H)), (0, 0), 22) / 14, 0, 1)[..., None]
    for n, w, top, q in GR:
        p = photo(n); X, Y = (lo - w) * q, (top - la) * q; hh, ww = p.shape[:2]; e = .45 * q; m = np.clip(np.minimum(np.minimum(X, ww - X), np.minimum(Y, hh - Y)) / e, 0, 1); m = (m * m * (3 - 2 * m) * h * a)[..., None]
        if m.max() < .01: continue
        r = q0 * q; p = blurred(n, round(min(r * .45, 6), 1)) if r > 1.3 else p; g = dusk(np.clip(cv2.remap(p, X.astype(f), Y.astype(f), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 255), sea, far); im = im * (1 - m) + g * m; any_ = np.maximum(any_, m)
    if any_.max() > .01: l = cv2.GaussianBlur(G.mix("lit", la, lo) / 255, (0, 0), 3); tx = (.35 + .85 * np.clip(im.mean(-1) / 120, 0, 1.3))[..., None]; im = im + (l[..., None] * tx * A(255, 190, 106) * .34 + cv2.GaussianBlur(l, (0, 0), 14)[..., None] * A(200, 116, 50) * .26) * any_
    return im
@lru_cache(8)
def blurred(n, s): return cv2.GaussianBlur(photo(n), (0, 0), s)
# ---------- the first two seconds: the sea arrives at Atlanta
@lru_cache(None)
def surf(): return np.pad(np.load(f"{HERE}/data/surf.npz")["d"].astype(f), ((0, 0), (0, 900)), mode="constant", constant_values=1000)
HIT = .95
def beach(t):
    d = .0265 + .0045 * (t + .1) / 3; k = max(t - HIT, 0); cam = G.Cam(33.70, -84.32, d, 42, 1090 + 9 * math.exp(-k * 7) * math.sin(k * 40) * (t > HIT), 0); G.SUN = SUN_N; im = ground(G.earth(t, cam), cam, d); la, lo, h = grid(cam)
    off = .85 * (1 - min(max((t + .32) / (HIT + .32), 0), 1)) ** 2.4; X, Y = (lo - (SL - 360) - off - 149.6) * 600, (-32.6 + la) * 600; s = cv2.remap(cv2.GaussianBlur(surf(), (0, 0), .8), X.astype(f), Y.astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    n1, n2, n3 = G.noises(); T = lambda n, k, u, v: cv2.remap(n, np.mod(X * k + u, 1023).astype(f), np.mod(Y * k + v, 1023).astype(f), cv2.INTER_LINEAR); sea = np.clip(s / 1.6 + .5, 0, 1); z = np.clip(s, 0, None); r = T(n2, 1.5, -t * 26, t * 9) * .5 + T(n3, 1.9, -t * 34, -t * 12) * .35
    c = (A(66, 190, 196) * np.exp(-z / 9)[..., None] + A(20, 92, 150) * (np.exp(-z / 48) - np.exp(-z / 9))[..., None] + A(14, 40, 96) * (1 - np.exp(-z / 48))[..., None]) * (1 + r * .10)[..., None]
    w = z + T(n1, .5, 0, 0) * 3; b = np.clip(np.sin(w / 2.9 + t * 3.4) - .55, 0, 1) / .45 * np.exp(-z / 11) * np.clip(z / 1.2, 0, 1); b = np.maximum(b * (.65 + .35 * np.clip(T(n3, 2.4, 0, 0) + .4, 0, 1)), np.exp(-((z - 1.2 - .8 * math.sin(t * 2.4)) / 1.1) ** 2) * .9); c = c * (1 - b[..., None] * .85) + A(250, 252, 255) * b[..., None] * .85
    sand = np.exp(-((s + 3.2) / 2.6) ** 2) * (1 - sea); im = im * (1 - sand[..., None] * .95) + A(255, 220, 150) * sand[..., None] * .95; glow = np.exp(-(np.minimum(s, 0) / 13) ** 2) * (1 - sea); im += glow[..., None] * A(255, 168, 78) * .32; im = im * (1 - sea[..., None]) + c * sea[..., None]
    X_, Y_, _ = cam.project(*REAL["Atlanta"]); boom(im, X_ + 70, Y_, t - HIT, .8, 330); scrim(im, 320, 300, .5); pin(im, (X_, Y_), "Atlanta", "r", COLD, 1., 0); q = win(t, M["its"] + .05, 9, .2, .2); text(im, (X_ + 352, Y_ + 214), "Sydney\u2019s coast", 52, GOLD, q, sh=1.)
    a = 1 - ez(t, M["its"] - .14, M["its"] + .02); title(im, (("Atlanta just got", PAPER), ("a beach.", GOLD)), a, 290, 124, 128); title(im, (("It\u2019s Sydney\u2019s.", GOLD),), ez(t, M["its"] - .04, M["its"] + .12), 340, 140); return im
# ---------- the pins: each lands with a ring, then stays lit while the map fills up
PINS = [("Sydney", LAND, REAL["Atlanta"]), ("Oz", word("kansas.", M["oz"]), REAL["Oz"]), ("Sydney", M["sydfl"], REAL["Sydney FL"]), ("Racetracks", word("talladega.", M["tala"]), REAL["Talladega"]), ("Chocolate", M["city"], REAL["Burlington"]), ("Chicago", M["aus"], REAL["Chicago"]), ("The giant", word("us", M["base"]), REAL["Randolph"])]
def pins(im, cam, t):
    last = M["coin"]
    for i, (n, w, xy) in enumerate(PINS):
        if t < w - .05: continue
        x, y, v = cam.project(*xy); k = ez(t, w - .05, w + .12) * v; beat = max((math.exp(-max(t - q, 0) * 3) * (t > q) for q in [last + .25 + .2 * i, M["doesnt"] + .02]), default=0); dot(im, x, y, 13 + 6 * beat, GOLD, k)
        if t - w < 1.3: boom(im, x, y, t - w, 1., 190)
        if t > last: boom(im, x, y, t - (last + .25 + .2 * i), .7, 110); boom(im, x, y, t - M["doesnt"], .8, 170)
        ring(im, x, y, t, .55 * ez(t, w + .8, w + 1.4) * k, 25)
def label(im, cam, xy, a, s, col, k, dy=0, size=54, s2=None, c2=None):
    """A name beside its pin; a second line beneath it for the place it meets."""
    if k <= .01: return
    x, y, _ = cam.project(*xy); j = 1 if a == "l" else -1; text(im, (x + 34 * j, y + dy - (31 if s2 else 0)), s, size, col, k, a, sh=1.)
    if s2: text(im, (x + 34 * j, y + dy + 31), s2, size, c2, k, a, sh=1.)
ST = {"Florida": (29.0, -81.7), "Georgia": (32.6, -83.3), "Alabama": (32.0, -87.0), "Tennessee": (35.85, -87.3), "Texas": (31.9, -99.6), "Kansas": (38.6, -98.4), "Wisconsin": (44.8, -90.0), "Illinois": (39.6, -89.2), "Louisiana": (31.9, -92.5), "Missouri": (38.3, -92.6)}
def state(im, cam, n, k):
    x, y, v = cam.project(*ST[n]); text(im, (x, y), n, 46, (210, 216, 248), .95 * k * v, sh=1.) if v else None
# ---------- the matches
def oz(im, cam, t):
    a = win(t, M["oz"] + .5, M["gold"] + .5, .4, .4); q = word("kansas.", M["oz"]); k = ez(t, q - .15, q + .25)
    if a > .01: poly(im, cam, "kansas", (225, 232, 255), 0, a * .9, 4, 6); poly(im, cam, "corner", OZ, .75, a * k, 5, 16, t); state(im, cam, "Kansas", a); label(im, cam, REAL["Oz"], "l", "Oz", OZ, a * k, 0, 92)
    title(im, (("Oz is", OZ), ("in Kansas.", PAPER)), win(t, word("oz", M["oz"]) - .06, M["course"] - .06, .16, .14), 285, 132, 132); title(im, (("Of course it is.", PAPER),), win(t, M["course"] - .03, M["corner"] - .06, .12, .12), 330, 122); title(im, (("Just the corner.", OZ),), win(t, M["corner"] - .02, M["gold"] - .04, .12, .14), 330, 122)
def coast_gold(im, cam, t):
    e = M["hang"] - .04; w = M["sydfl"]; g = word("gold", M["gold"]); x, y, _ = cam.project(*REAL["Sydney FL"]); a = win(t, g - .15, w - .02, .3, .16); card(im, ("gc2", 640, 290, 900), W / 2, CY, 960, CHH, GOLD, "Gold Coast, Australia", a, (x, y), (t - M["gold"]) / 4)
    dot(im, x, y, 13, GOLD, a); label(im, cam, REAL["Sydney FL"], "r", "Gold Coast", GOLD, win(t, g, M["hang"] - .02, .3, .2), -34 * ez(t, w, w + .15)); label(im, cam, REAL["Sydney FL"], "r", "Sydney, Florida", COLD, win(t, w - .02, M["bath"] - .1, .1, .3), 34)
    title(im, (("Under the", PAPER), ("Gold Coast...", GOLD)), win(t, M["gold"] + .02, word("little") - .12, .16, .14), 262, 108, 116); title(im, (("...a little place", PAPER), ("in Florida.", PAPER)), win(t, word("little") - .1, word("called") - .05, .14, .14), 262, 108, 116); title(im, (("Called...", PAPER),), win(t, word("called") - .02, w - .05, .14, .1), 330, 122)
    q = win(t, w - .02, e, .08, .14); s = 1 + .10 * math.exp(-max(t - w, 0) * 7); text(im, (W / 2, 470), "Sydney.", int(230 * s), COLD, q, face="Gloock-Regular", sh=1.); text(im, (W / 2, 650), "Florida", 84, PAPER, q * ez(t, w + .3, w + .55), face="Gloock-Regular", sh=1.)
    title(im, (("Hang on.", PAPER),), win(t, M["hang"] - .02, M["what"] - .03, .08, .06), 330, 150); s = 1 + .12 * math.exp(-max(t - M["what"], 0) * 8); text(im, (W / 2, 400), "What?", int(250 * s), GOLD, win(t, M["what"] - .02, M["looking"] - .05, .06, .14), face="Gloock-Regular", sh=1.); title(im, (("So we kept", PAPER), ("looking.", GOLD)), win(t, M["looking"] - .02, M["bath"] - .08, .14, .14), 285, 124, 130)
@lru_cache(None)
def cutout(n, w): a = cv2.imread(f"{HERE}/data/{n}_cut.png", -1).astype(f); k = w / a.shape[1]; a = cv2.resize(cv2.GaussianBlur(a, (0, 0), .4 / k) if k < .7 else a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); return np.pad(a, ((70, 70), (70, 70), (0, 0)))
def car(im, n, cx, cy, w, a):
    """A real car, lifted off its photograph, with a soft shadow under it."""
    if a <= .01: return
    p = cutout(n, w); h, k = p.shape[:2]; x, y = cx - k / 2, cy - h / 2; m = np.float32([[1, 0, x], [0, 1, y]]); al = cv2.warpAffine(p[..., 3], m, (W, H)) / 255 * a; sh = cv2.GaussianBlur(np.roll(al, 20, 0), (0, 0), 20); im *= 1 - sh[..., None] * .75; c = cv2.warpAffine(p[..., 2::-1], m, (W, H)); im *= 1 - al[..., None]; im += np.clip(c * 1.12 + 6, 0, 255) * al[..., None]
def slam(t, t0, d=.7): u = min(max((t - t0) / d, 0), 1); return 1 - (1 - u) ** 3.2           # fast in, settling
def tracks(im, cam, t):
    e = M["choc"] - .02; tl = word("talladega.", M["tala"])
    if t < M["bath"] - .2 or t > e + .3: return
    o = 1 - ez(t, e - .22, e + .08); u, v = slam(t, M["bath"] + .35, .8), slam(t, tl - .35, .8); car(im, "oz", 345 - 900 * (1 - u) + 5 * (t - M["bath"]), 610, 610, o * (u > 0)); car(im, "nas", 715 + 900 * (1 - v) - 5 * (t - tl), 870, 650, o * (v > 0))
    text(im, (842, 610), "Bathurst", 54, GOLD, o * ez(t, M["bath"] + .9, M["bath"] + 1.2), sh=1.); text(im, (212, 880), "Talladega", 54, COLD, o * ez(t, tl + .1, tl + .4), sh=1.)
    label(im, cam, REAL["Talladega"], "r", "Bathurst", GOLD, o * ez(t, tl, tl + .25), 0, 50, "Talladega", COLD); state(im, cam, "Louisiana", win(t, M["bath"] + .6, e, .4, .3))
    title(im, (("Australia\u2019s most", PAPER), ("famous racetrack?", GOLD)), win(t, word("most", M["bath"]) - .15, M["tala"] - .05, .16, .14), 262, 98, 106); title(im, (("It lands by", PAPER), ("Talladega.", COLD)), win(t, M["tala"] - .02, M["nas"] - .05, .12, .12), 262, 104, 112); title(im, (("NASCAR\u2019s biggest.", PAPER),), win(t, M["nas"] - .02, M["ttw"] - .05, .12, .12), 320, 112); title(im, (("Racetrack", GOLD), ("twins.", COLD)), win(t, M["ttw"] - .02, e, .08, .14), 255, 128, 122)
def chocolate(im, cam, t):
    e = M["canb"] - .04; c = M["city"]; h = M["chips"]
    if t < M["choc"] - .1 or t > e + .3: return
    f1 = word("chocolate", M["choc"]); a, b, b0 = win(t, f1 - .1, e, .3, .24), win(t, word("chips", h) - .3, e, .3, .24), win(t, word("town", M["town"]) - .1, word("chips", h) + .05, .3, .3); x, y, _ = cam.project(*REAL["Burlington"]); card(im, ("cad21", 300, 185, 370), CX[0] + 0, CY, CW, CHH, GOLD, "Hobart, Tasmania", a, (x, y), (t - f1) / 9); card(im, ("bur2", 800, 560, 760), CX[1], CY, CW, CHH, COLD, "Burlington, Wisconsin", b0, (x, y), (t - M["town"]) / 5); card(im, ("chip19", 510, 400, 600), CX[1], CY, CW, CHH, COLD, "Burlington, Wisconsin", b, (x, y), (t - h) / 4)
    dot(im, x, y, 13, GOLD, a); label(im, cam, REAL["Burlington"], "r", "Hobart", GOLD, win(t, f1 + .3, e, .25, .24), 0, 54); label(im, cam, REAL["Burlington"], "l", "Burlington", COLD, win(t, word("town", M["town"]) + .1, e, .25, .24), 0, 54)
    n = word("nine", M["town"]); title(im, (("The southern hemisphere\u2019s", PAPER), ("biggest chocolate factory?", CHOC)), win(t, M["choc"] + .05, n - .06, .16, .14), 285, 76, 92); title(im, (("Nine miles from a town", PAPER), ("nicknamed...", PAPER)), win(t, n - .02, c - .05, .14, .1), 285, 88, 104); title(im, (("Chocolate City.", CHOC),), win(t, c - .04, h - .05, .08, .12), 330, 136); title(im, (("They make the chips", PAPER), ("for the cookies.", CHOC)), win(t, h - .02, M["ctw"] - .05, .14, .12), 270, 98, 108); title(im, (("Chocolate", CHOC), ("twins.", CHOC)), win(t, word("chocolate", M["ctw"]) - .08, e, .08, .14), 255, 128, 122)
@lru_cache(None)
def island(): return max((p for p in outline() if p[:, 0].mean() < -40.6), key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
def chicago(im, cam, t):
    c = M["chi"]; k = M["aus"]; e = M["him"] - .02
    if t < M["canb"] - .1 or t > e + .6: return
    o = word("couple", M["canb"]); a, b = win(t, M["canb"] + .02, c + .35, .25, .3), win(t, o - .1, c + .35, .25, .3); card(im, ("canb", 640, 420, 900), CX[0], CY, CW, CHH, GOLD, "Canberra", a, (CX[0], 1000), (t - M["canb"]) / 4); card(im, ("coup", 545, 505, 1010), CX[1], CY, CW, CHH, COLD, "Walter & Marion Griffin", b, (CX[1], 1000), (t - o) / 4)
    title(im, (("Canberra,", GOLD), ("the capital", PAPER)), win(t, M["canb"] + .02, word("designed", M["canb"]) - .2, .16, .12), 262, 112, 116); title(im, (("designed by a couple", PAPER), ("from Chicago.", COLD)), win(t, word("designed", M["canb"]) - .12, c - .05, .14, .14), 270, 96, 110); title(im, (("So where does", PAPER), ("Chicago end up?", COLD)), win(t, c - .02, k - .05, .14, .12), 270, 108, 116); s = 1 + .08 * math.exp(-max(t - k, 0) * 7); title(im, (("In Australia.", GOLD),), win(t, k - .02, e, .08, .16), 335, int(146 * s))
    g = win(t, k - .1, e + .5, .25, .5)
    if g > .01:
        p = island(); x, y, v = projv(cam, -p[:, 0], p[:, 1] + SL, np.zeros(len(p))); m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.stack([x, y], 1) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); m = (m.astype(f) / 255 * .42 * g)[..., None]; im[:] = im * (1 - m) + A(236, 176, 92) * m; strokes(im, [(list(zip(x, y)), [g] * len(x), 5, GOLD)], 12, 1.); xt, yt, _ = cam.project(*at("Tasmania")); label(im, cam, REAL["Chicago"], "l", "Chicago", COLD, g, 0, 60); text(im, (xt - 130, yt - 70), "Tasmania", 60, GOLD, g, "r", face="Gloock-Regular", sh=1.)
# ---------- the giant in the desert
MAN = [[(433, 292), (423, 306), (413, 318), (409, 331), (410, 349), (405, 361), (390, 368), (379, 371), (377, 380), (378, 396), (383, 408), (394, 422), (401, 434), (408, 449), (421, 464), (428, 477), (434, 485), (442, 488), (449, 490), (443, 493), (434, 490), (428, 483), (413, 465), (399, 451), (386, 437), (377, 431)], [(377, 431), (376, 440), (374, 455), (374, 467), (381, 477), (385, 494), (391, 511), (382, 512), (371, 519)], [(385, 509), (381, 500), (373, 485), (366, 470), (362, 455), (359, 436), (358, 422), (352, 404), (347, 390), (342, 388), (333, 390), (312, 402)], [(317, 387), (330, 381), (340, 377), (342, 372), (339, 366), (338, 357), (341, 347), (350, 343), (358, 345), (363, 348), (358, 355), (357, 364), (363, 367), (378, 363), (390, 358), (398, 356), (402, 345), (406, 330), (412, 319), (433, 292)]]
@lru_cache(None)
def man():
    o = []
    for p in MAN:
        p = np.array(p, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], int(s[-1] / 1.5)); o.append(np.stack([np.interp(q, s, p[:, k]) for k in (0, 1)], 1))
    return o
def giant(im, cam, t):
    """The real picture from space, full frame, and the figure lighting up; then he turns over and comes down in Texas."""
    s_, e = M["saw"], M["coin"] - .02
    if t < M["him"] - .3 or t > END + 1: return im
    h0 = M["yr"] - .1; a = ez(t, h0 - .25, h0 + .35) * (1 - ez(t, B - .05, B + .5)); u = (t - h0) / (B - h0); wd = 455 - 105 * (.75 * ez(min(u, 1.1) / 1.05) + .25 * min(u, 1.1)); cx, cy = 385, 410 - 4 * u; s0 = W / wd
    if a > .01: p = pic("marree2", cx, cy, wd); lum = p.mean(-1, keepdims=True); p = (lum + (p - lum) * 1.1) * A(.93, .84, .80) * .86; im = im * (1 - a) + p * a
    g = (t - s_ + .1) / 1.7; q0 = win(t, s_ - .1, 999, .1, .3); X, Y, _ = cam.project(*REAL["Randolph"]); m = ez(t, B, B + 1.5); s1 = .92; s = math.exp(math.log(s0) + (math.log(s1) - math.log(s0)) * m); fy = math.cos(math.pi * m); x0, y0 = W / 2 + (X - W / 2) * m, H / 2 + (Y - 150 - H / 2) * m - 60 * math.sin(math.pi * m); L = []; n0 = sum(map(len, man())); i0 = 0
    for p in man(): j = np.arange(len(p)) + i0; i0 += len(p); al = np.clip((g * n0 - j) / 10, 0, 1); L.append(([(x0 + (x - 385) * s, y0 + (y - 406) * s * fy) for x, y in p], [float(v) * q0 for v in al], 8 - 3.6 * m, GOLD))
    if m > .3:                      # a soft shade behind him, so he stands clear of the city lights
        YY, XX = np.ogrid[:H, :W]; im *= 1 - (np.exp(-((XX - x0) / 118) ** 2 - ((YY - y0) / 135) ** 2) * .74 * ez(m, .3, 1.))[..., None].astype(f)
    if q0 > .01: strokes(im, L, 13 - 5 * m, 1.)
    if a > .01: scrim(im, 330, 260, .55 * a)
    title(im, (("And then,", PAPER), ("there\u2019s him.", GOLD)), win(t, M["him"] - .02, M["yr"] - .06, .16, .14), 285, 122, 126); title(im, (("In 1998, a pilot", PAPER), ("looked down...", PAPER)), win(t, M["yr"] + .1, s_ - .05, .2, .14), 285, 112, 122); title(im, (("...and saw", PAPER), ("a man.", GOLD)), win(t, s_ - .02, M["tall"] - .05, .14, .12), 285, 128, 130); title(im, (("Nearly two miles", GOLD), ("tall.", GOLD)), win(t, M["tall"] - .02, M["owned"] - .06, .12, .14), 285, 116, 122); title(im, (("Nobody\u2019s ever", PAPER), ("owned up.", GOLD)), win(t, M["owned"] - .02, M["blame"] + .05, .14, .12), 285, 118, 122); title(im, (("Plenty blamed", PAPER), ("the Americans.", COLD)), win(t, M["blame"] + .07, B - .06, .12, .14), 285, 118, 122)
    text(im, (W / 2, 1360), "Marree Man, South Australia", 40, PAPER, win(t, M["tall"], B - .05, .3, .2), sh=1.)
    w = word("us", M["base"]); title(im, (("So where does", PAPER), ("he land?", GOLD)), win(t, B + .06, M["base"] - .06, .16, .12), 285, 118, 124); title(im, (("Right beside...", PAPER),), win(t, M["base"] - .02, w - .06, .12, .08), 330, 128); title(im, (("...a US", COLD), ("Air Force base.", COLD)), win(t, w - .04, e, .08, .16), 285, 122, 126); label(im, cam, REAL["Randolph"], "l", "Air Force base", COLD, win(t, w - .02, e + .1, .15, .25), 14, 54, "Texas", PAPER); return im
def all_of_them(im, cam, t):
    """It has to be a coincidence: every pin at once."""
    c = M["coin"]; k = win(t, c + .5, 999, .5, .1)
    for i, (n, w, xy) in enumerate(PINS): label(im, cam, xy, "r" if n in ("Racetracks", "Oz", "Chocolate") or xy == REAL["Sydney FL"] else "l", n, GOLD if n != "Oz" else OZ, ez(t, c + .25 + .2 * i, c + .5 + .2 * i), {"Racetracks": 20, "Chocolate": -22, "Chicago": 18}.get(n, 0) + (-14 if xy == REAL["Atlanta"] else 0), 46)
    title(im, (("It\u2019s a", PAPER), ("coincidence.", GOLD)), win(t, c - .02, M["hasto"] - .05, .14, .12), 285, 124, 130); title(im, (("It has to be.", PAPER),), win(t, M["hasto"] - .02, M["doesnt"] - .06, .12, .12), 330, 134); s = 1 + .08 * math.exp(-max(t - M["doesnt"], 0) * 7); title(im, (("Doesn\u2019t it?", GOLD),), win(t, M["doesnt"] - .02, 999, .08, .1), 335, int(154 * s))
def world(t):
    """One long shot: Australia turns over, crosses the Pacific, and every match is pinned to the map."""
    k = camkeys(t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], 0); G.SUN = SUN_N; d = k[2]; th, s = theta(t), shift(t); hid = M["yr"] + .3 < t < B - .1
    if hid: im = np.zeros((H, W, 3), f)
    else:
        im = G.earth(t, cam); im = im * (1 - .16 * ez(t, X0, X0 + 1)); states(im, cam, ez(t, X0, X0 + .9) * .9); parallel(im, cam, 0, win(t, CUT, LAND + .2, .3, .5), 100, 300, 2.6, (196, 204, 255))
        q = win(t, GO - .2, LAND + .5, .4, .4); parallel(im, cam, 33.87, q * .9, 140, 285, 2.6, GOLD) if q > .01 else None; u = M["under"]; peek = win(t, u, M["oz"] + .2, .7, .6); continent(im, cam, th, s, 1., .30 + .08 * ez(t, X0, X0 + .8) - .27 * peek); scrim(im, 300, 270, .55)
    if t < M["oz"] + 1:
        la, up = -33.868 * math.cos(th), .42 * math.radians(33.868) * math.sin(th); x, y, v = cam.project(la, 151.209 + s, up); X, Y, V = cam.project(*REAL["Atlanta"]); n = 1 - ez(t, M["oz"] + .1, M["oz"] + .5); dot(im, x, y, 13, GOLD, n * v); land = ez(t, LAND - .15, LAND + .1); text(im, (x - 34, y - 32 * land), "Sydney", 54, GOLD, n * v, "r", sh=1.); text(im, (X - 34, Y + 32), "Atlanta", 54, COLD, n * V * land, "r", sh=1.)
        q = win(t, CUT + .3, LAND, .3, .3); x, y, v = cam.project(0, k[1] - 17); text(im, (x, y - 26), "Equator", 38, (206, 214, 255), q * v, sh=1.)
        title(im, (("Flip Australia over", GOLD), ("the equator...", PAPER)), win(t, M["flip"] - .04, M["slide"] - .02, .12, .14), 285, 104, 120); title(im, (("...slide it across", PAPER), ("to America...", COLD)), win(t, M["slide"] + .02, M["lands"] - .02, .16, .16), 285, 112, 120); title(im, (("...and this is where", PAPER), ("it lands.", GOLD)), win(t, M["lands"] + .02, M["under"] - .06, .16, .16), 285, 104, 120); title(im, (("What\u2019s", PAPER), ("underneath?", GOLD)), win(t, word("what", M["under"]) - .08, M["oz"] + .5, .12, .16), 285, 138, 140)
    if not hid: pins(im, cam, t)
    if t < M["gold"] + .6: oz(im, cam, t)
    if M["gold"] - .1 < t < M["bath"] + .2: coast_gold(im, cam, t)
    tracks(im, cam, t); chocolate(im, cam, t); chicago(im, cam, t); im = giant(im, cam, t)
    if t > M["coin"] - .1: all_of_them(im, cam, t)
    return im
SUN_N = G.SUN; END = M["nobody"] + .1
def scene(t):
    k = ez(t, CUT - .12, CUT + .12)
    if k <= 0: return beach(t)
    return world(t) if k >= 1 else beach(t) * (1 - k) + world(t) * k
def cover():
    return beach(HIT - .02)
def frame(t):
    im = scene(t); caption(im, t); brand(im); g = np.random.default_rng(int(t * FPS)).normal(0, 1.5, (H // 2, W // 2, 1)).astype(f); im = im + cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]; return np.clip(im, 0, 255).astype(np.uint8)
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
    if sys.argv[1] == "--cover": Image.fromarray(np.clip(cover(), 0, 255).astype(np.uint8)).save(sys.argv[2], quality=95)
