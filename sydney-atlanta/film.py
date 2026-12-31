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
# ---------- places
AU = {"Sydney": (-33.868, 151.209), "Gold Coast": (-27.968, 153.409), "Canberra": (-35.281, 149.128), "Bathurst": (-33.447, 149.558), "Marree": (-29.533, 137.466), "Hobart": (-42.807, 147.258), "Tasmania": (-42.1, 146.5)}
REAL = {"Atlanta": (33.749, -84.388), "Sydney FL": (27.963, -82.207), "Jack": (35.285, -86.368), "Talladega": (33.567, -86.066), "Randolph": (29.530, -98.279), "Burlington": (42.678, -88.276), "Chicago": (41.88, -87.68), "Cross": (35.97, -89.71)}
def at(n): la, lo = AU[n]; return -la, lo + SL - 360
QUIET += [(-1., M["arch"] - .1), (M["no"] - .1, 999)]             # the big titles already say it
CUT = M["turn"] - .14                                        # from the beach to Australia at home
FLIP, OVER, GO, LAND = CUT - .7, M["keep"] - .05, M["keep"] + .02, word("atlanta.", M["down"]) + .12
def theta(t): return math.pi * glide(t, FLIP, OVER)
def shift(t): return SL * glide(t, GO, LAND)
def follow(t):
    """The camera keeps the continent in the middle while the Earth goes by beneath it."""
    th, s = theta(t), shift(t); u, v = (min(max((t - a) / (b - a), 0), 1) for a, b in ((FLIP, OVER), (GO, LAND))); b = .45 * math.sin(math.pi * u) ** 2 + .8 * math.sin(math.pi * v) ** 2
    return (-25.5 * math.cos(th), 133.4 + s, 1.12 + .40 * b, 1085 + 10 * b)
X0 = LAND + .35
CAM = [(X0, 25.5, 257.8, 1.12, 1085), (M["oz"] + 1.25, 38.3, 261.9, .205, 1130), (M["corner"] - .45, 38.3, 262.0, .19, 1130), (M["corner"] + .7, 37.72, 264.75, .058, 1120), (M["gold"] - .1, 37.72, 264.78, .054, 1120)]
# After Kansas each place is its own shot: a soft dissolve, then one gentle push in. No dashing across the map.
SHOTS = [CAM, [(M["gold"] - .3, 27.72, 277.70, .150, 1235), (M["fla"] + .4, 27.72, 277.70, .056, 1235), (M["canb"] + .3, 27.76, 277.72, .046, 1235)], [(M["canb"] - .3, 35.29, 273.60, .100, 1235), (M["canb"] + 1.5, 35.29, 273.60, .045, 1235), (M["bath"] + .3, 35.29, 273.60, .037, 1235)],
         [(M["bath"] - .3, 33.50, 273.95, .042, 1235), (M["bath"] + 1.4, 33.50, 273.95, .0222, 1235), (M["river"] + .3, 33.50, 273.95, .0195, 1235)], [(M["river"] - .3, 36.3, 269.9, .200, 1120), (M["man"] + .3, 36.3, 269.9, .160, 1120)], [(M["man"] - .3, 29.52, 261.79, .024, 1200), (M["choc"] + .3, 29.52, 261.79, .019, 1200)],
         [(M["choc"] - .3, 42.74, 271.69, .060, 1235), (M["choc"] + 1.6, 42.74, 271.69, .0245, 1235), (M["next"] - .5, 42.74, 271.69, .0215, 1235), (M["next"] + 1.3, 42.15, 271.0, .150, 1215), (M["wx"] - .3, 42.15, 271.0, .138, 1215), (M["wx"] + 2.4, 33.9, 275.6, .22, 1100), (M["nobody"], 33.9, 275.6, .17, 1100)]]
SWAP = [M[k] for k in ("gold", "canb", "bath", "river", "man", "choc")]
def camkeys(t, n=0):
    """Between two close views the camera rises, crosses while it is high, and comes down again, so the ground never rushes by."""
    if n == 0 and t < X0: return follow(t)
    CAM = SHOTS[n]
    if t <= CAM[0][0]: return CAM[0][1:]
    for a, b in zip(CAM, CAM[1:]):
        if t < b[0]:
            u = (t - a[0]) / (b[0] - a[0]); g = math.radians(math.hypot(b[1] - a[1], (b[2] - a[2]) * .8)); la, lb = math.log(a[3]), math.log(b[3])
            if g < .012: e = ez(u) * .4 + u * .6; return tuple(p + (q - p) * e for p, q in zip(a[1:3], b[1:3])) + (math.exp(la + (lb - la) * e), a[4] + (b[4] - a[4]) * e)
            e = ez(u); d = math.exp(la + (lb - la) * e); top = max(0, .95 * g - max(a[3], b[3]) * .8); d += top * math.sin(math.pi * u) ** 2; w = ez(u, .10, .90) if top > 0 else (min(1, (a[3] - d) / (a[3] - b[3])) if a[3] > b[3] * 1.6 else e); return (a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w, d, a[4] + (b[4] - a[4]) * e)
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
# ---------- pieces of the map
def oz(im, cam, t):
    a = win(t, M["oz"] + .3, M["fla"] - .35, .4, .4); k = ez(t, word("kansas.", M["oz"]) - .15, word("kansas.", M["oz"]) + .25)
    if a <= .01: return
    poly(im, cam, "kansas", (225, 232, 255), 0, a * .9, 4, 6); poly(im, cam, "corner", OZ, .62, a * k, 5, 14, t); x, y, v = cam.project(38.55, -98.4); text(im, (x, y), "Kansas", 78, PAPER, a * v * (1 - ez(t, M["corner"] - .5, M["corner"] - .1)), face="Gloock-Regular", sh=1.)
    x, y, v = cam.project(37.62, -94.93); q = a * ez(t, M["corner"] - .02, M["corner"] + .3); text(im, (x, y), "Oz", 150, PAPER, q, face="Gloock-Regular", sh=.8)
    title(im, (("Oz lands", OZ), ("in Kansas.", PAPER)), win(t, M["oz"] - .02, M["course"] - .06, .16, .14), 285, 132, 132); title(im, (("Of course it does.", PAPER),), win(t, M["course"] - .03, M["corner"] - .05, .12, .12), 330, 116); title(im, (("Just the corner.", OZ),), win(t, M["corner"] - .02, M["gold"] - .04, .12, .14), 330, 122)
def coast_gold(im, cam, t):
    """The Gold Coast, wide; then the name of the place it lands on, last."""
    a = win(t, M["gold"] + .05, M["sydfl"] - .02, .25, .14); x, y, _ = cam.project(*at("Gold Coast")); X, Y, _ = cam.project(*REAL["Sydney FL"]); card(im, ("gc2", 640, 290, 900), W / 2, CY, 960, CHH, GOLD, "Gold Coast, Australia", a, (x, y), (t - M["gold"]) / 4)
    b = win(t, M["fla"] - .1, M["canb"] - .02, .3, .25); q = win(t, M["sydfl"] - .02, M["canb"] - .02, .1, .25); pin(im, (x, y), "Gold Coast", "l", GOLD, b, 30 * ez(t, M["sydfl"], M["sydfl"] + .2)); poly(im, cam, "florida", GOLD, 0, 0)
    title(im, (("And the", PAPER), ("Gold Coast?", GOLD)), win(t, M["gold"] - .02, M["fla"] - .05, .14, .12), 262, 104, 112); title(im, (("In Florida.", PAPER),), win(t, M["fla"] - .02, M["sydfl"] - .05, .14, .12), 330, 116); boom(im, X, Y, t - M["sydfl"], q, 300)
    dot(im, X, Y, 14, COLD, q); s = 1 + .10 * math.exp(-max(t - M["sydfl"], 0) * 7); text(im, (W / 2, 470), "Sydney.", int(230 * s), COLD, q, face="Gloock-Regular", sh=1.); text(im, (W / 2, 650), "Florida", 84, PAPER, q * ez(t, M["sydfl"] + .3, M["sydfl"] + .55), face="Gloock-Regular", sh=1.); text(im, (x - 30, y - 34), "Sydney, Florida", 50, COLD, q, "r", sh=1.)
def pair(im, cam, t, a0, b0, e, pa, ta, xa, pb, tb, xb, na=None, nb=None, da=0, db=0):
    a, b = win(t, a0, e, .3, .24), win(t, b0, e, .3, .24); u = (t - a0) / (e - a0); (x0, y0, _), (x1, y1, _) = cam.project(*xa), cam.project(*xb); card(im, pa, CX[0], CY, CW, CHH, GOLD, ta, a, (x0, y0), u); card(im, pb, CX[1], CY, CW, CHH, COLD, tb, b, (x1, y1), u); a, b = a * ez(y0, 1010, 1060) * ez(-y0, -1500, -1430), b * ez(y1, 1010, 1060)
    if na: pin(im, (x0, y0), na, "r", GOLD, a, da)
    if nb: pin(im, (x1, y1), nb, "l", COLD, b, db); boom(im, x1, y1, t - b0 - .1, b, 130)
def capital(im, cam, t):
    j = word("jack", M["canb"]); d = M["dry"]; e = M["bath"] - .04; poly(im, cam, "moore", WARM, .20, win(t, d + .1, e, .3, .3), 4, 9)
    pair(im, cam, t, M["canb"] + .1, j - .25, e, ("canb", 640, 420, 900), "Canberra, Australia", at("Canberra"), ("jd3", 1130, 420, 700), "Tennessee", REAL["Jack"], "Canberra", "Jack Daniel\u2019s", 0, 0)
    title(im, (("Australia\u2019s capital", PAPER),), win(t, M["canb"] + .05, j - .15, .2, .12), 330, 108); title(im, (("lands by", PAPER), ("Jack Daniel\u2019s.", COLD)), win(t, j - .12, d - .05, .12, .14), 262, 104, 112); o = word("officially", d); title(im, (("In a county that\u2019s", PAPER),), win(t, d - .02, e, .14, .16), 262, 88); title(im, (("officially dry.", WARM),), win(t, o - .05, e, .12, .16), 374, 122)
    x, y, _ = cam.project(35.13, -86.36); text(im, (x, y + 24), "Moore County", 40, WARM, win(t, d + .3, e, .3, .3), sh=1.)
def tracks(im, cam, t):
    e = M["river"] - .04; tl = word("talladega", M["tala"]); pair(im, cam, t, M["bath"] + .02, M["tala"] - .05, e, ("bat1", 640, 640, 1060), "Bathurst, Australia", at("Bathurst"), ("tal", 692, 562, 1165), "Talladega, Alabama", REAL["Talladega"], "Bathurst", "Talladega", 26, -8)
    title(im, (("Australia\u2019s most", PAPER), ("famous racetrack?", GOLD)), win(t, word("most", M["bath"]) - .15, M["tala"] - .05, .16, .14), 262, 98, 106); title(im, (("Right by Talladega.", COLD),), win(t, M["tala"] - .02, M["nas"] - .05, .12, .12), 330, 106); title(im, (("NASCAR\u2019s biggest.", PAPER),), win(t, M["nas"] - .02, e, .12, .16), 330, 112)
def river(im, cam, t):
    e = M["man"] + .05; a = win(t, M["river"] - .2, e + .3, .3, .3)
    if a <= .01: return
    fr = 272.8 - 9.6 * glide(t, M["river"] + .55, word("across", M["river"]) + .75); X, Y, _ = cam.project(*REAL["Cross"])
    for n, col, w in (("mississippi", (70, 150, 255), 9), ("murray", GOLD, 9)):
        L = []; P_ = []
        for p in lines(n):
            lo = p[:, 1] + (SL if n == "murray" else 360); la = -p[:, 0] if n == "murray" else p[:, 0]; x, y, v = projv(cam, la, lo, np.zeros(len(p))); on = np.clip((lo - fr) / .3, 0, 1) if n == "murray" else np.ones(len(p)); on = on * v * np.clip((y - 480) / 120, 0, 1); pl = (((lo * 1.6 + t * 2.6) if n == "murray" else (la * 1.6 + t * 2.4)) % 1.4 / 1.4) ** 5; L.append((list(zip(x, y)), list(on * .92), w, col)); P_.append((list(zip(x, y)), list(on * pl), w + 2, (255, 255, 255)))
        strokes(im, L, 12, a); strokes(im, P_, 10, a * .8)
    c = word("mississippi", M["river"]); boom(im, X, Y, t - c + .1, a, 240); q = a * ez(t, M["river"] + .9, M["river"] + 1.3); x, y, _ = cam.project(37.05, -87.7); text(im, (x - 10, y - 58), "The Murray", 58, GOLD, q, "m", "Gloock-Regular", 1.); x, y, _ = cam.project(34.9, -90.3); text(im, (x + 70, y), "The Mississippi", 58, (150, 200, 255), q, "l", "Gloock-Regular", 1.)
    title(im, (("Australia\u2019s", PAPER), ("longest river", GOLD)), win(t, M["river"] - .02, word("straight", M["river"]) - .07, .14, .12), 275, 116, 120); title(im, (("straight across", PAPER), ("the Mississippi.", COLD)), win(t, word("straight", M["river"]) - .06, M["man"] - .06, .14, .16), 275, 112, 118)
# ---------- the giant in the desert
MAN = [[(433, 292), (423, 306), (413, 318), (409, 331), (410, 349), (405, 361), (390, 368), (379, 371), (377, 380), (378, 396), (383, 408), (394, 422), (401, 434), (408, 449), (421, 464), (428, 477), (434, 485), (442, 488), (449, 490), (443, 493), (434, 490), (428, 483), (413, 465), (399, 451), (386, 437), (377, 431)], [(377, 431), (376, 440), (374, 455), (374, 467), (381, 477), (385, 494), (391, 511), (382, 512), (371, 519)], [(385, 509), (381, 500), (373, 485), (366, 470), (362, 455), (359, 436), (358, 422), (352, 404), (347, 390), (342, 388), (333, 390), (312, 402)], [(317, 387), (330, 381), (340, 377), (342, 372), (339, 366), (338, 357), (341, 347), (350, 343), (358, 345), (363, 348), (358, 355), (357, 364), (363, 367), (378, 363), (390, 358), (398, 356), (402, 345), (406, 330), (412, 319), (433, 292)]]
@lru_cache(None)
def man():
    o = []
    for p in MAN:
        p = np.array(p, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], int(s[-1] / 1.5)); o.append(np.stack([np.interp(q, s, p[:, k]) for k in (0, 1)], 1))
    return o
def giant(im, cam, t):
    """The real picture from space, full frame, and the figure lighting up; then the figure turns over and comes down in Texas."""
    b = M["base"]; a = (t < M["base"] + 1) * (1 - ez(t, b - .10, b + .45)); e = M["choc"] - .02
    if t < M["man"] - .5 or t > M["choc"] + .3: return im
    u = (t - M["man"]) / (b - M["man"]); wd = 455 - 105 * (.7 * ez(min(u, 1.1) / 1.1) + .3 * min(u, 1.1)); cx, cy = 385, 410 - 4 * u; s0 = W / wd
    if a > .01: p = pic("marree2", cx, cy, wd); lum = p.mean(-1, keepdims=True); p = (lum + (p - lum) * 1.1) * A(.93, .84, .80) * .86; im = im * (1 - a) + p * a
    g = (t - M["man"] - .35) / 2.0; X, Y, _ = cam.project(*at("Marree")); m = ez(t, b - .05, b + .85); q = win(t, M["man"] + .3, e, .1, .25); s1 = 1.05; s = math.exp(math.log(s0) + (math.log(s1) - math.log(s0)) * m); fy = math.cos(math.pi * m); x0, y0 = W / 2 + (X - W / 2) * m, H / 2 + (Y - H / 2) * m - 60 * math.sin(math.pi * m); L = []; n0 = sum(map(len, man())); i0 = 0
    for p in man(): j = np.arange(len(p)) + i0; i0 += len(p); al = np.clip((g * n0 - j) / 10, 0, 1); L.append(([(x0 + (x - 385) * s, y0 + (y - 406) * s * fy) for x, y in p], [float(v) * q for v in al], 8 - 3.5 * m, GOLD))
    strokes(im, L, 13 - 5 * m, 1.); scrim(im, 330, 260, .55 * a) if a > .01 else None
    title(im, (("A giant man", GOLD), ("in the desert.", PAPER)), win(t, M["man"] + .35, M["owned"] - .06, .2, .14), 285, 122, 124); title(im, (("Nobody\u2019s ever", PAPER), ("owned up.", GOLD)), win(t, M["owned"] - .02, M["blame"] + .12, .14, .12), 285, 118, 122); title(im, (("Plenty blamed", PAPER), ("the Americans.", COLD)), win(t, M["blame"] + .14, b - .06, .12, .14), 285, 118, 122); text(im, (W / 2, 1360), "Marree Man, South Australia. About 3 km (2 miles) tall", 36, PAPER, win(t, M["man"] + 1.2, b - .05, .3, .2), sh=1.)
    k = win(t, b + .45, e, .25, .25); x, y, _ = cam.project(*REAL["Randolph"]); w = word("us", b); pin(im, (x, y), "Air Force base", "r", COLD, win(t, w - .1, e, .2, .25), 0); boom(im, x, y, t - w, k, 200); text(im, (X, Y + 170), "The giant", 46, GOLD, k, sh=1.); title(im, (("He lands beside", PAPER), ("a US Air Force base.", COLD)), win(t, b + .02, e, .14, .16), 285, 98, 110); text(im, (W / 2, 560), "Randolph, Texas. 14 km (9 miles) away", 42, PAPER, win(t, w + .3, e, .2, .2), sh=1.); return im
# ---------- Tasmania: chocolate, and Chicago
def chocolate(im, cam, t):
    e = M["next"] - .04; tw = M["town"]; c = word("chocolate", tw); pair(im, cam, t, M["choc"] + .08, tw - .02, e, ("cad", 790, 420, 900), "Hobart, Tasmania", at("Hobart"), ("bur2", 960, 480, 940), "Burlington, Wisconsin", REAL["Burlington"], "Hobart", "Burlington", 0, 20)
    title(im, (("The southern hemisphere\u2019s", PAPER), ("biggest chocolate factory", GOLD)), win(t, word("biggest", M["choc"]) - .1, tw - .05, .16, .14), 285, 78, 92); title(im, (("Nine miles from...", PAPER),), win(t, tw - .02, c - .06, .14, .1), 330, 108); title(im, (("Chocolate City.", (232, 168, 112)),), win(t, c - .04, e, .1, .16), 330, 136)
@lru_cache(None)
def island(): return max((p for p in outline() if p[:, 0].mean() < -40.6), key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
def tasmania(im, cam, t):
    e = M["wx"] - .02; a = win(t, M["next"] + .15, M["wx"] + .4, .4, .4); c = M["chi"]
    if a <= .01: return
    p = island(); x, y, v = projv(cam, -p[:, 0], p[:, 1] + SL, np.zeros(len(p))); m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.stack([x, y], 1) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); m = (m.astype(f) / 255 * .30 * a)[..., None]; im[:] = im * (1 - m) + A(236, 176, 92) * m; strokes(im, [(list(zip(x, y)), [a] * len(x), 5, GOLD)], 12, 1.)
    X, Y, _ = cam.project(*REAL["Chicago"]); xt, yt, _ = cam.project(*at("Tasmania")); q = win(t, c - .02, e, .14, .25); dot(im, X, Y, 14, COLD, q); boom(im, X, Y, t - c, a, 260); text(im, (X - 30, Y + 6), "Chicago", 60, COLD, q, "r", sh=1.); text(im, (xt - 20, yt - 70), "Tasmania", 72, PAPER, a * (1 - ez(t, e, e + .2)), face="Gloock-Regular", sh=1.)
    title(im, (("Chicago\u2019s", COLD), ("in Tasmania.", GOLD)), win(t, c - .02, M["fair"] - .05, .12, .12), 285, 130, 132); title(im, (("Only fair.", PAPER),), win(t, M["fair"] - .02, M["arch"] - .04, .12, .12), 330, 140); r = M["arch"]; title(im, (("Walter and Marion Griffin,", PAPER), ("of Chicago", COLD)), win(t, word("two", r) - .12, e, .16, .16), 270, 78, 98)
    k, j = win(t, r + .02, e, .25, .24), win(t, word("two", r) - .2, e, .25, .24); card(im, ("canb", 640, 420, 900), CX[0], CY, CW, CHH, GOLD, "Canberra", k, (CX[0], 1000), (t - r) / 4); card(im, ("grif", 560, 560, 1000), CX[1], CY, CW, CHH, COLD, "Walter Burley Griffin", j, (X, Y), (t - r) / 4)
# ---------- snow
@lru_cache(None)
def flakes(): r = np.random.default_rng(6); return r.random((520, 6))
def snow(im, t, a):
    if a <= .01: return
    for lo, hi, bl in ((1.2, 2.6, .6), (2.6, 4.6, 1.2), (6, 11, 3.6)):
        l = np.zeros((H, W), np.uint8)
        for g in flakes()[int(lo * 47) % 200: int(lo * 47) % 200 + (300 if lo < 2 else 190 if lo < 5 else 34)]: r = lo + (hi - lo) * g[2]; y = (g[1] + t * (.05 + .035 * r / 4) * (.8 + .5 * g[3])) % 1.06 * H - 40; x = (g[0] * 1.1 * W + 34 * math.sin(t * (1 + g[4]) + g[5] * 6) - t * 26 * r / 4) % (W + 60) - 30; cv2.circle(l, (int(x * 16), int(y * 16)), int(r * 16), int(150 + 105 * g[3]), -1, cv2.LINE_AA, 4)
        m = cv2.GaussianBlur(l, (0, 0), bl).astype(f)[..., None] / 255 * a * (.95 if lo < 5 else .6); im *= 1 - m; im += m * A(248, 250, 255)
def weather(im, cam, t):
    w, n, s, o, y, p = (M[k] for k in ("wx", "no", "snow", "once", "yr", "prob"))
    if t < w - .1: return im
    X, Y, _ = cam.project(*REAL["Atlanta"]); q = win(t, w + 1.75, s + .3, .3, .3); dot(im, X, Y, 14, COLD, q); text(im, (X - 30, Y), "Atlanta", 56, COLD, q, "r", sh=1.); text(im, (X + 30, Y), "Sydney", 56, GOLD, q, "l", sh=1.)
    a = ez(t, s - .16, s + .12)
    if a > .01: u = (t - s) / (END - s); ph = pic("atl", 1010, 640 - 14 * u, 805 - 60 * u); lum = ph.mean(-1, keepdims=True); ph = (lum + (ph - lum) * .8) * A(.66, .72, .90) + A(6, 8, 18); im = im * (1 - a) + ph * a
    snow(im, t, ez(t, n + .25, s + .2)); scrim(im, 330, 300, .42 * a) if a > .01 else None
    title(im, (("Sydney\u2019s weather?", GOLD),), win(t, w + .05, n - .05, .2, .12), 330, 116); title(im, (("No.", PAPER),), win(t, n - .03, s - .05, .08, .1), 370, 220); title(im, (("Atlanta gets", PAPER), ("snow.", COLD)), win(t, s - .02, o - .05, .12, .12), 290, 134, 136); title(im, (("Sydney\u2019s had it", PAPER), ("once.", GOLD)), win(t, o - .02, y - .05, .12, .12), 290, 124, 132); title(im, (("In 1836.", GOLD),), win(t, y - .02, END, .1, .3), 340, 170); title(im, (("Probably.", PAPER),), win(t, p - .02, END, .08, .3), 500, 130)
    text(im, (W / 2, 1500), "Atlanta, January 2008", 34, PAPER, win(t, s + .5, END - .1, .3, .3), sh=1.); return im
def world(t, n=0):
    """One long shot after the cut: Australia turns over, crosses the Pacific, and every place is pinned to the map."""
    k = camkeys(t, n); cam = G.Cam(k[0], k[1], k[2], 42, k[3], 0); G.SUN = SUN_N; d = k[2]; th, s = theta(t), shift(t); hid = n == 5 and t < M["base"] - .15 or t > M["snow"] + .2
    if hid: im = np.zeros((H, W, 3), f)
    else:
        im = ground(G.earth(t, cam), cam, d); states(im, cam, (1 - ez(d, .5, 1.0)) * ez(t, X0, X0 + .8) * .8); parallel(im, cam, 0, win(t, CUT, LAND + .2, .3, .5), 100, 300, 2.6, (196, 204, 255))
        q = win(t, GO - .2, LAND + .5, .4, .4); parallel(im, cam, 33.87, q * .9, 140, 285, 2.6, GOLD) if q > .01 else None; continent(im, cam, th, s, .97 if d > .1 else .75, (.12 + .18 * (1 - ez(t, X0, X0 + .7))) * ez(d, .08, .2))
    tight = max(win(t, M["gold"], M["river"], .3, .3), win(t, M["choc"], M["wx"], .3, .3)); scrim(im, 300, 270, .40 + .26 * tight) if not hid else None
    if n == 0 and t < M["oz"] + 1:
        la, up = -33.868 * math.cos(th), .42 * math.radians(33.868) * math.sin(th); x, y, v = cam.project(la, 151.209 + s, up); X, Y, V = cam.project(*REAL["Atlanta"]); n = 1 - ez(t, M["oz"] + .1, M["oz"] + .5); dot(im, x, y, 13, GOLD, n * v); land = ez(t, LAND - .15, LAND + .1); text(im, (x - 30, y - 34 * land), "Sydney", 56, GOLD, n * v, "r", sh=1.); dot(im, X, Y, 11, COLD, n * V * land); text(im, (X - 30, Y + 34), "Atlanta", 56, COLD, n * V * land, "r", sh=1.); boom(im, X, Y, t - LAND, 1., 340)
        q = win(t, CUT + .3, LAND, .3, .3); x, y, v = cam.project(0, k[1] - 17); text(im, (x, y - 26), "Equator", 38, (206, 214, 255), q * v, sh=1.)
        title(im, (("Turn Australia", GOLD), ("upside down...", PAPER)), win(t, M["turn"] - .04, M["keep"] - .02, .12, .14), 285, 122, 124); title(im, (("...just as far from", PAPER), ("the equator...", (206, 214, 255))), win(t, M["keep"] + .02, M["down"] - .02, .16, .16), 285, 108, 118); title(im, (("...and Sydney lands", GOLD), ("on Atlanta.", COLD)), win(t, M["down"] + .02, M["oz"] - .06, .16, .16), 285, 104, 120)
    if hid: return weather(im, cam, t) if t > M["wx"] else giant(im, cam, t)
    if n < 5: (oz, coast_gold, capital, tracks, river)[n](im, cam, t); return im
    if n == 5: return giant(im, cam, t)
    if t < M["next"] + .3: chocolate(im, cam, t)
    if M["next"] - .1 < t < M["wx"] + .5: tasmania(im, cam, t)
    return weather(im, cam, t)
def shots(t):
    n = sum(t > m - .05 for m in SWAP)
    for i, m in enumerate(SWAP):
        if m - .27 < t < m + .17: k = ez(t, m - .27, m + .17); return world(t, i) * (1 - k) + world(t, i + 1) * k
    return world(t, n)
SUN_N = G.SUN; END = M["nobody"] + .1
def scene(t):
    k = ez(t, CUT - .12, CUT + .12)
    if k <= 0: return beach(t)
    return shots(t) if k >= 1 else beach(t) * (1 - k) + world(t) * k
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
