"""film.py: "California has a twin. And it's upside down." South America turns over the equator and lands on the west coast of the USA.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); FA = json.load(open(f"{HERE}/data/facts.json", encoding="utf-8")); P = FA["places"]; SL = FA["slide_deg_east"]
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
        if re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") or len(cur) >= 4 and w.lower() not in ("as", "a", "the", "from", "an", "in", "of", "to", "and", "half", "behind", "than", "three") and left(b) >= (2 if len(" ".join(x[2] for x in cur)) > 24 else 3) and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(0, M["hook_end"] + .2), (M["la"] - .05, M["la_end"] + .1), (M["close"] - .1, 99)]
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
# ---------- moves
C1 = M["flip"] - .16; FLIP = word("flip") - .1; OVER = word("equator") + .42; GO, LAND = word("slide") - .12, word("lands", M["flip"]) - .05
CUTS = [M["flip"] - .2, M["same"] - .2, M["surf"] - .22, M["why"] - .2, M["close"] - .24]; UPS, UPE = word("upside") - .15, M["hook_end"] - .02; END = M["nobody"] + .3
def glide(t, a, b): x = min(max((t - a) / (b - a), 0), 1); return x * x * (3 - 2 * x) * .6 + ez(x) * .4
def theta(t): return math.pi * glide(t, FLIP, OVER)
def shift(t): return SL * glide(t, GO, LAND)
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
REAL = {"the redwoods": (41.21, -124.0), "Los Angeles": (34.05, -118.24), "San Francisco": (37.77, -122.42), "Seattle": (47.61, -122.33), "Portland": (45.52, -122.68), "Denver": (39.74, -104.99), "Mount Rainier": (46.85, -121.76), "San Diego": (32.72, -117.16), "Santa Barbara": (34.42, -119.70), "Albuquerque": (35.08, -106.65), "Phoenix": (33.45, -112.07), "Vancouver": (49.28, -123.12)}
def lands(im, cam, n, where, a, side="l", dy=0):
    if a <= .01: return
    x, y, v = cam.project(*at(n)); Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - 34) / 3.2) ** 2) * 150 * a)[..., None].astype(f) * A(1, .86, .56); dot(im, x, y, 10, GOLD, a); sg = 1 if side == "l" else -1; text(im, (x + sg * 52, y + dy - 24), n, 56, GOLD, a, side, sh=1.); text(im, (x + sg * 52, y + dy + 30), where, 38, PAPER, a, side, sh=1.)
def parallel(im, cam, la, a, a0=-150, a1=60, w=2.2, c=(244, 190, 112)):
    if a > .01: strokes(im, [(q, [.95] * len(q), w, c) for q in seg(cam, la, a0, a1, 260)], 5, a)
@lru_cache(None)
def drops(): return np.random.default_rng(21).random((520, 4))
def rainfall(im, t, a):
    """Monsoon rain in front of the camera: fine, quick, slanted."""
    if a <= .01: return
    im *= 1 - .26 * a; lay = np.zeros((H, W), np.uint8)
    for x, y, z, p in drops(): v = 1.1 + 1.3 * z; yy = (y + t * v) % 1.12 * H - 60; xx = (x * W * 1.2 - yy * .12) ; n = 26 + 60 * z; cv2.line(lay, (int(xx * 16), int(yy * 16)), (int((xx - n * .12) * 16), int((yy + n) * 16)), int(90 + 165 * p), 1 + int(z > .35) + int(z > .8), cv2.LINE_AA, 4)
    im += cv2.GaussianBlur(lay, (0, 0), .8).astype(f)[..., None] / 255 * A(190, 210, 255) * a * .75
SUN_N, SUN_S = G.SUN, np.array([.45, -.40, -.45])
def globe(t, keys, th, s, a=1.): cam = G.Cam(*(lambda k: (k[0], k[1], k[2], 42, k[3], k[4]))(hold(keys, t))); im = G.earth(t, cam); return cam, im, lambda: continent(im, cam, th, s, a)
CAM = {"flip": [(C1, -4, -80, 2.0, 1130, 0), (OVER, 6, -84, 1.80, 1130, 0), (LAND, 24, -112, 1.28, 1130, 0), (M["flip_end"], 25, -113, 1.20, 1130, 0), (M["la"] + .75, 35.6, -117.6, .46, 1130, 6), (M["la_end"] + .5, 35.6, -117.6, .43, 1130, 6)]}
def view(t, k, th=0., s=0.):
    G.SUN = SUN_N; return globe(t, CAM[k], th, s)
# ---------- photographs
@lru_cache(None)
def photo(n): return cv2.imread(f"{HERE}/data/{n}.jpg")[..., ::-1].astype(f)
def pic(n, cx, cy, w, ow=W, oh=H):
    """A window w source pixels wide around (cx, cy), at ow x oh, sampled finely enough not to shimmer."""
    p = photo(n); k = w / ow; b = max(1, k); X = np.float32([[k, 0, cx - k * (ow - 1) / 2], [0, k, cy - k * (oh - 1) / 2]]); return cv2.warpAffine(cv2.GaussianBlur(p, (0, 0), .42 * b) if b > 1.15 else p, X, (ow, oh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
def scrim(im, y, s, k): im *= 1 - (np.exp(-((np.arange(H, dtype=f) - y) / s) ** 2) * k)[:, None, None]
# ---------- the twins, side by side
def pane(t, south, z, cy=1120):
    c = G.Cam(-35.35 if south else 35.35, -71.9 if south else -119.9, z, 42, cy, 0); G.SUN = SUN_S if south else SUN_N; im = G.earth(t, c); G.SUN = SUN_N; lay = np.zeros((H, W), np.uint8)
    for p in coast()[1 if south else 0]:
        x, y, v = projv(c, p[:, 0], p[:, 1], np.zeros(len(p))); v &= np.abs(x) + np.abs(y) < 9000; k = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
        for i in np.flatnonzero(v[:-1] & v[1:]): cv2.line(lay, tuple(map(int, k[i])), tuple(map(int, k[i + 1])), 255, 3, cv2.LINE_AA, 4)
    l = lay.astype(f) / 255; g = cv2.GaussianBlur(l, (0, 0), 10); im *= 1 - np.clip(cv2.GaussianBlur(l, (0, 0), 5), 0, .5)[..., None]; im += g[..., None] * A(255, 168, 78) * 1.25; im = im * (1 - l[..., None]) + l[..., None] * A(255, 234, 184); return c, im
@lru_cache(None)
def coast():
    """The two Pacific coastlines as points: (north, south)."""
    d = np.load(f"{HERE}/data/coast.npz"); o = []
    for k in ("north", "south"): a = d[k].astype(float); o.append([p[~np.isnan(p[:, 0])] for p in np.split(a, np.flatnonzero(np.isnan(a[:, 0]))) if len(p) > 4])
    return o
def twins(t, titles=1., ups=None, upe=None, z=None):
    ups, upe = (UPS, UPE) if ups is None else (ups, upe); z = z or .47 - .045 * ez(t, 0, C1 + .4) - .010 * math.sin(t); cn, a = pane(t, 0, z); th = math.pi * glide(t, ups, upe); s = -math.cos(th); s = s if abs(s) > .012 else .012; cs, b = pane(t, 1, z, H - 1120 if s < 0 else 1120)
    X = np.float32([[1, 0, 0], [0, s, cn.cy - cs.cy * s]]); b = cv2.warpAffine(b, X, (W, H), flags=cv2.INTER_LINEAR if abs(s) > .5 else cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 15, 36)); b *= 1 - .45 * math.sin(th) ** 2
    im = np.empty_like(a); im[:, :W // 2] = a[:, 270:810]; im[:, W // 2:] = b[:, 270:810]; im *= 1 - np.exp(-((np.arange(W, dtype=f) - W / 2) / 5) ** 2)[None, :, None] * .9; scrim(im, 330, 250, .55)
    v = 1 - ez(abs(math.sin(th)), .0, .35)
    for n, la, lo, sz in (("San Francisco", 37.77, -122.42, 38), ("Los Angeles", 34.05, -118.24, 38)): x, y, _ = cn.project(la, lo); x -= 270; dot(im, x, y, 9, COLD, 1); w = font("Inter-Bold", sz).getlength(n); text(im, (min(max(x, w / 2 + 24), W / 2 - w / 2 - 22), y + 46), n, sz, COLD, 1, sh=1.)
    for n, la, lo, sz in (("Concepci\u00f3n", -36.83, -73.05, 38), ("Santiago", -33.45, -70.65, 38)): x, y, _ = cs.project(la, lo); x += 270; y = cn.cy + (y - cs.cy) * s; w = font("Inter-Bold", sz).getlength(n); dot(im, x, y, 9, GOLD, v); text(im, (min(max(x, W / 2 + w / 2 + 22), W - w / 2 - 24), y + 46), n, sz, GOLD, v, sh=1.)
    for s_, x, c in (("California", 270, COLD), ("Chile", 810, GOLD)): text(im, (x, 1490), s_, 62, c, (ez(t, upe - .5, upe - .1) if titles else 1) if s_ == "Chile" else 1, face="Gloock-Regular", sh=1.)
    text(im, (810, 1490), "Its twin", 62, GOLD, (1 - ez(t, ups, ups + .3)) * (titles > 0), face="Gloock-Regular", sh=1.)
    if titles: title(im, (("California", COLD), ("has a twin.", PAPER)), 1, y=270, size=124, step=118); text(im, (W / 2, 506), "It's upside down.", 76, GOLD, 1, face="Gloock-Regular", sh=1.)
    return im
# ---------- scenes
CH = [(-18.4, -70.35), (-23.6, -70.5), (-30, -71.6), (-33.4, -71.7), (-37, -73.6), (-41.5, -73.9), (-46.7, -75.5), (-50, -75.4), (-53.5, -72.6)]
def run(im, cam, t0, t, a):
    """Light running along the flipped coast from Santiago to both ends."""
    from scipy.interpolate import PchipInterpolator
    u = np.linspace(0, 1, len(CH)); c = [PchipInterpolator(u, [p[k] for p in CH]) for k in (0, 1)]; L = []
    for e in (0., 1.):
        k = ez(t, t0, t0 + 1.9); q = np.linspace(3 / 8, 3 / 8 + (e - 3 / 8) * k, 50); P_ = [cam.project(-float(c[0](v)), float(c[1](v)) + SL) for v in q]; L.append(([p[:2] for p in P_], [(.35 + .65 * i / 49) * p[2] for i, p in enumerate(P_)], 7, (255, 226, 160)))
    strokes(im, L, 9, a)
def flip(t):
    s = shift(t); cam, im, draw = view(t, "flip", theta(t), s); parallel(im, cam, 0, win(t, C1 + .1, LAND, .5, .6) * .85, -160, 0, 2.2, (196, 204, 255)); draw(); q = ez(t, M["la"] + .2, M["la"] + .7)
    title(im, (("Flip South America", PAPER), ("over the equator.", GOLD)), win(t, C1 + .15, GO + .12, .3), y=280, size=104, step=108); title(im, (("Slide it across", PAPER), ("to the States.", COLD)), win(t, GO + .1, M["la"] + .1, .3), y=280, size=112, step=110)
    x, y, v = cam.project(-33.45 * math.cos(theta(t)), -70.65 + s, .42 * math.radians(33.45) * math.sin(theta(t))); k = win(t, C1 + .3, M["la"] + .2, .3); dot(im, x, y, 10, GOLD, k * v); text(im, (x - 24, y), "Santiago", 42, GOLD, k * v, "r", sh=1.)
    if LAND <= t < LAND + 1.2:
        g = t - LAND; r = 40 + 420 * g ** .6; Y, X = np.mgrid[:H, :W].astype(f); cx, cy, _ = cam.project(*at("Santiago")); im += (np.exp(-((np.hypot(X - cx, (Y - cy) / .92) - r) / (24 + 50 * g)) ** 2) * 80 * (1 - ez(g, 0, 1.15)))[..., None] * A(1, .80, .56)
    title(im, (("Santiago lands", GOLD), ("beside Los Angeles.", COLD)), win(t, M["la"] - .02, CUTS[1] + .1, .25), y=280, size=104, step=108); here(im, cam, "Los Angeles", q, "l", COLD, 50, 24, -34); here(im, cam, "San Diego", q, "l", PAPER, 34, 18, 8)
    x, y, v = cam.project(*at("Santiago")); Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - 30) / 3.2) ** 2) * 150 * q)[..., None].astype(f) * A(1, .86, .56); dot(im, x, y, 10, GOLD, q); text(im, (x - 44, y + 24), "Santiago", 50, GOLD, q, "r", sh=1.); return im
def same(t):
    a = CUTS[1]; w = ez(t, word("snowy") - .55, word("snowy") + .35); z = 2090 - 26 * (t - a); im = np.zeros((H, W, 3), f); h = H // 2
    for i, n in enumerate(("la", "scl")): p = pic(n + "_s", 1150, 1025, z, W, h); im[i * h:(i + 1) * h] = p * (1 - w) + pic(n + "_w", 1150, 1025, z, W, h) * w if w > 0 else p
    scrim(im, 960, 230, .80); scrim(im, 0, 150, .3); k = ez(t, a, a + .3); x = ez(t, word("snowy") - .3, word("snowy")); title(im, (("Same dry summers.", WARM),), k * (1 - x), y=960, size=104); title(im, (("Same snowy mountains.", COLD),), x, y=960, size=88)
    text(im, (W / 2, 846), "Los Angeles", 50, PAPER, k, sh=1.); text(im, (W / 2, 1074), "Santiago", 50, PAPER, k, sh=1.); text(im, (W / 2, 786), "July rain: 2 mm", 34, PAPER, k * (1 - x), sh=1.); text(im, (W / 2, 1130), "January rain: 3 mm", 34, PAPER, k * (1 - x), sh=1.); text(im, (W / 2, 786), "February", 34, PAPER, x, sh=1.); text(im, (W / 2, 1130), "July", 34, PAPER, x, sh=1.); return im
# ---------- up the coast: every comparison stays pinned to the map
P["Alerce"] = {"at": [-40.2, -73.5]}
STOPS = [  # mark, California's place, its photo, Chile's place, its photo, when Chile is named, heading, line under it
    ("surf", "Santa Barbara", ("surf_ca", 490, 480, 860), "Pichilemu", ("surf_cl", 640, 420, 760), word("pichilemu") - .3, "Same surf coast.", "Pichilemu is Chile's surf capital"),
    ("bay", "San Francisco", ("fog_sf", 800, 470, 860), "Concepcion", ("conc", 560, 560, 900), word("concep") - .3, "Same mild year.", "56.5\u00b0F and 56.7\u00b0F on average (13.6 and 13.7\u00b0C)"),
    ("lions", "San Francisco", ("sf", 960, 560, 1250), "Valdivia", ("vald", 1080, 720, 1200), word("valdivia") - .3, "Both have sea lions.", "San Francisco's pier, Valdivia's fish market"),
    ("redwood", "the redwoods", ("redwood", 985, 1500, 1150), "Alerce", ("alerce", 1030, 1500, 1150), word("chile", M["redwood"]) - .3, "Same family of giants.", "Redwood and alerce. One alerce had 3,622 rings.")]
SHOW = {"Concepcion": "Concepci\u00f3n", "Alerce": "Alerces", "the redwoods": "Redwoods"}
def spot(n): return at(n) if n in P else REAL[n]
def mid(s): a, b = spot(s[1]), spot(s[3]); return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
def walk_cam(t):
    k = []
    for s, z in zip(STOPS, (.25, .25, .27, .27)): a = M[s[0]]; m = mid(s); k += [(a + (.35 if s[0] != "surf" else -.5), m[0], m[1], z), (M[s[0] + "_end"] - .1, m[0] + .10, m[1], z - .012)]
    k += [(word("seattle") - .1, 46.95, -121.75, .27), (M["ice_end"] + .5, 46.85, -121.7, .235)]; la, lo, z = hold(k, t); return G.Cam(la, lo, z, 42, 1215, 6)
CX, CY, CW, CHH = (285, 795), 720, 490, 470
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
def walk(t):
    G.SUN = SUN_N; cam = walk_cam(t); im = G.earth(t, cam); continent(im, cam, math.pi, SL); scrim(im, 300, 270, .62)
    la = win(t, CUTS[2], M["bay"] - .1, .2, .4); x, y, _ = cam.project(*REAL["Los Angeles"]); dot(im, x, y, 7, PAPER, la); text(im, (x + 20, y + 36), "Los Angeles", 34, PAPER, la, "l", sh=1.)
    for i, (k, us, ps, cl, pc, tc, h1, h2) in enumerate(STOPS):
        a0 = M[k] - .12; b0 = (M[STOPS[i + 1][0]] if i < 3 else M["ice"]) - .06; a = win(t, a0, b0, .3, .24); b = win(t, tc, b0, .3, .24)
        if a <= .01: continue
        (x0, y0, _), (x1, y1, _) = cam.project(*spot(us)), cam.project(*spot(cl)); u = (t - a0) / (b0 - a0)
        card(im, ps, CX[0], CY, CW, CHH, COLD, "California", a, (x0, y0), u); card(im, pc, CX[1], CY, CW, CHH, GOLD, "Chile", b, (x1, y1), u)
        if abs(x0 - x1) + abs(y0 - y1) < 30: x0 -= 13; x1 += 13
        pin(im, (x0, y0), SHOW.get(us, us), "r", COLD, a); pin(im, (x1, y1), SHOW.get(cl, cl), "l", GOLD, b)
        title(im, ((h1, PAPER),), b, 290, 100); text(im, (W / 2, 392), h2, 38, GOLD, ez(t, tc + .45, tc + .75) * b, sh=1.)
    q = ez(t, M["ice"] + .5, M["ice"] + .9); x, y, _ = cam.project(*REAL["Seattle"]); pin(im, (x, y), "Seattle", "r", COLD, q); g = word("glacier") - .16; z = ez(t, g, g + .35); x, y, _ = cam.project(*at("San Rafael")); r = win(t, word("short") - .1, g + .1, .3, .2)
    if r > .01: ring(im, x, y, t, r)
    u = (t - g) / (M["why"] - g); card(im, ("ice", 1180 - 90 * u, 1900, 1500), W / 2, 740, 1000, 510, GOLD, "Seen from space", z, (x, y), u * 2); pin(im, (x, y), "San Rafael, Chile", "l", GOLD, z)
    title(im, (("Just short of Seattle...", PAPER),), win(t, M["ice"] + .1, g + .05, .3, .2), 290, 92); title(im, (("A glacier.", PAPER),), z, 280, 124); text(im, (W / 2, 392), "The closest to the equator that reaches the sea", 38, GOLD, ez(t, g + .5, g + .8), sh=1.); return im
def ring(im, x, y, t, q, r=32):
    Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - r - 8 * math.sin(t * 6)) / 3.6) ** 2) * 150 * q)[..., None].astype(f) * A(1, .86, .56)
# ---------- why: the same weather, drawn on both coasts at once. Chile is mirrored, so one drawing fits both halves exactly
WL, WO, WZ = 37.5, -125.0, .70
def half(t, south):
    c = G.Cam(-WL if south else WL, WO - SL if south else WO, WZ, 42, H - 1060 if south else 1060, 0); G.SUN = SUN_S if south else SUN_N; im = G.earth(t, c); G.SUN = SUN_N; lay = np.zeros((H, W), np.uint8)
    for p in coast()[1 if south else 0]:
        x, y, v = projv(c, p[:, 0], p[:, 1], np.zeros(len(p))); v &= np.abs(x) + np.abs(y) < 9000; k = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
        for i in np.flatnonzero(v[:-1] & v[1:]): cv2.line(lay, tuple(map(int, k[i])), tuple(map(int, k[i + 1])), 255, 3, cv2.LINE_AA, 4)
    l = lay.astype(f) / 255; g = cv2.GaussianBlur(l, (0, 0), 9); im += g[..., None] * A(255, 168, 78) * 1.1; im = im * (1 - l[..., None]) + l[..., None] * A(255, 234, 184); sn = ez(t, word("mountains", M["snow"]) - .1, word("snow", M["snow"]) + .3)
    if sn > 0: im = snow(im, c, south, sn)
    return c, im[::-1] if south else im
@lru_cache(None)
def height():
    z = np.load(f"{HERE}/data/high.npz"); return {k: z[k].astype(f) for k in z.files}
def snow(im, c, south, a):
    X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / c.f, (c.cy - np.arange(H) - .5) / c.f); _, p, _, _, _, _ = G.sphere(c, X, Y, 1.); la, lo = G.ll(p); k = "south" if south else "north"; x0, y1, q = height()[k + "_box"]; h = cv2.remap(height()[k], ((lo - x0) * q - .5).astype(f), ((y1 - la) * q - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    line = 3600 - 1900 * a + 320 * np.clip(33 - np.abs(la), 0, 20) - 40 * np.clip(np.abs(la) - 36, 0, 20); m = G.S(h, line, line + 700).astype(f)[..., None] * a; g = cv2.GaussianBlur(m, (0, 0), 9)[..., None]; return im * (1 - m * .9) + A(238, 244, 255) * m * .9 + g * A(120, 160, 255) * .30
def flow(cam, t, pts, spread, n, speed, col, i0=0, w=2.4, cross=1.):
    from scipy.interpolate import PchipInterpolator
    C = [PchipInterpolator(np.linspace(0, 1, len(pts)), [p[k] for p in pts]) for k in (0, 1)]; L = []
    for g in gusts()[i0:i0 + n]:
        u = (g[1] + t * speed * (.7 + .6 * g[2])) % 1; o = (g[0] - .5) * 2 * spread; q = np.linspace(max(0, u - .2), u, 16); P_ = [cam.project(float(C[0](v)) + o * (1 - cross), float(C[1](v)) + o * cross, .004) for v in q]; L.append(([p[:2] for p in P_], [(v - u + .2) / .2 * math.sin(math.pi * u) ** .5 * p[2] * (.55 + .45 * g[2]) for v, p in zip(q, P_)], w + 1.4 * g[4], col))
    return L
def why(t):
    c, a = half(t, 0); _, b = half(t, 1); ov = np.zeros((H, W, 3), f); s0, s1, n0, sn = M["cold"] - .1, M["summer"] - .1, M["winter"] - .1, M["snow"] - .1
    k = ez(t, s0, s0 + .6) * (1 - .55 * ez(t, s1, s1 + .6)) * (1 - ez(t, n0, n0 + .6)); track = [(47, -127.2), (42, -127), (37.5, -125.6), (33.5, -122.6), (29, -119), (24, -115.5)]
    if k > .01:
        cur = np.zeros((H, W), f)
        for la, lo in [(47 - 1.0 * i, np.interp(-(47 - 1.0 * i), [-47, -42, -37.5, -33.5, -29, -24], [-127.2, -127, -125.6, -122.6, -119, -115.5])) for i in range(24)]: x, y, _ = c.project(la, lo); cv2.circle(cur, (int(x), int(y)), 40, 1., -1, cv2.LINE_AA)
        ov += cv2.GaussianBlur(cur, (0, 0), 24)[..., None] * A(20, 90, 190) * .62 * k; strokes(ov, flow(c, t, track, 1.3, 90, .20, (150, 214, 255), 0, 3.0), 5, k)
    v = ez(t, n0 + .2, n0 + 1.9); k = ez(t, s1, s1 + .7) * (1 - .95 * v)
    if k > .01:
        la0, lo0 = 36 - 9 * v, -130.6; L = []; x, y, _ = c.project(la0, lo0); Y, X = np.mgrid[:H, :W].astype(f); ov += np.exp(-((X - x) / 170) ** 2 - ((Y - y) / 190) ** 2)[..., None] * A(255, 146, 66) * .55 * k
        for g in gusts()[:120]:
            r = 1.2 + 5.6 * g[0] ** .7; q = -(np.linspace(-.9, 0, 16) + g[1] * 2 * math.pi + t * (1.25 - .07 * r)); P_ = [c.project(la0 + r * math.sin(z), lo0 + r * math.cos(z) / math.cos(math.radians(la0)), .004) for z in q]; L.append(([p[:2] for p in P_], [e * p[2] * (.5 + .5 * g[2]) for e, p in zip(np.linspace(0, 1, 16), P_)], 2.8 + g[4], (255, 204, 140)))
        strokes(ov, L, 5, k)
    k = ez(t, n0 + .7, n0 + 1.6)
    if k > .01: strokes(ov, flow(c, t, [(43, -146), (45, -136), (42, -128), (37.5, -119)], 6, 160, .42, (190, 214, 255), 0, 3.0, 0.), 6, k * (1 - .45 * ez(t, sn + 1.2, sn + 2.2)))
    im = np.empty_like(a); im[:, :W // 2] = a[:, 270:810] + ov[:, 270:810] * (1 - a[:, 270:810] / 330).clip(.2, 1); im[:, W // 2:] = b[:, 270:810] + ov[:, 270:810] * (1 - b[:, 270:810] / 330).clip(.2, 1)
    im *= 1 - np.exp(-((np.arange(W, dtype=f) - W / 2) / 5) ** 2)[None, :, None] * .9; scrim(im, 310, 260, .66); scrim(im, 1330, 130, .45); a0 = CUTS[3]
    for n, la, lo, col, dx, m1, m2 in (("Los Angeles", 34.05, -118.24, COLD, -270, "July", "January"), ("Santiago", *at("Santiago"), GOLD, 270, "January", "July")):
        x, y, _ = c.project(la, lo); x += dx; dot(im, x, y, 9, col, 1); text(im, (x - 20, y + 40), n, 36, col, 1, "r", sh=1.); e = 270 if dx < 0 else 810; text(im, (e, 1290), "California" if dx < 0 else "Chile", 62, col, 1, face="Gloock-Regular", sh=1.); text(im, (e, 1364), m1, 42, PAPER, win(t, s1 + .2, n0 + .15, .3, .2), sh=1.); text(im, (e, 1364), m2, 42, PAPER, ez(t, n0 + .2, n0 + .5), sh=1.)
    title(im, (("So why?", PAPER),), win(t, a0 + .1, s0 + .1, .2, .2), 300, 140); title(im, (("The same", PAPER), ("cold current.", COLD)), win(t, s0 + .1, s1 + .1, .25, .2), 270, 108, 112); title(im, (("Summer:", WARM), ("rain blocked.", PAPER)), win(t, s1 + .1, n0 + .1, .25, .2), 270, 108, 112); text(im, (W / 2, 488), "High pressure parks offshore", 40, PAPER, win(t, word("high", s1) - .1, n0 + .1, .3, .2), sh=1.)
    title(im, (("Winter:", COLD), ("storms roll in.", PAPER)), win(t, n0 + .1, sn + .1, .25, .2), 270, 108, 112); title(im, (("And snow", PAPER), ("on the mountains.", COLD)), ez(t, sn + .1, sn + .35), 270, 104, 112); return im
def close(t):
    """Back to the two coasts of the opening, matched. On the last words Chile turns the right way up again."""
    a = CUTS[4]; g = word("just", M["close"]) - .12; im = twins(t, 0., g, M["close_end"] + .05, .436 - .012 * ez(t, a, END)); L = (("ocean", "Same ocean.", COLD), ("mountains", "Same mountains.", GOLD), ("weather", "Same weather.", PAPER)); o = 1 - ez(t, g - .05, g + .15)
    for i, (w, s_, c) in enumerate(L): q = word(w, M["close"]) - .38; text(im, (W / 2, 262 + 112 * i), s_, 100, c, ez(t, q, q + .25) * o, face="Gloock-Regular", sh=1.)
    title(im, (("Just", PAPER), ("upside down.", GOLD)), ez(t, g + .05, g + .3), 286, 128, 126); return im
SCENES = [twins, flip, same, walk, why, close]
def scene(t):
    i = sum(t >= c for c in CUTS); b = .16
    if i and t < CUTS[i - 1] + b: k = ez(t, CUTS[i - 1], CUTS[i - 1] + b); return SCENES[i - 1](t) * (1 - k) + SCENES[i](t) * k
    return SCENES[i](t)
def cover(): im = twins(0.); text(im, (850, 1640), "warmsector.com", 31, PAPER, .92, sh=.7); return np.clip(im, 0, 255).astype(np.uint8)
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
