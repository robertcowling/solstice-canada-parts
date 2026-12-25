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
        if re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") or len(cur) >= 4 and w.lower() not in ("as", "a", "the", "from", "an", "in", "of", "to") and left(b) >= (2 if len(" ".join(x[2] for x in cur)) > 24 else 3) and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(0, M["hook_end"] + .2), (M["la"] - .05, M["la_end"] + .1), (M["nobody"] - .1, 99)]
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
CUTS = [M[k] - .2 for k in ("flip", "same", "lions", "turn", "arica", "rain", "ice")] + [word("glacier") - .14, M["why"] - .2, M["storm"] - .2]; UPS, UPE = word("upside") - .15, M["hook_end"] - .02; END = M["nobody"] + .3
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
REAL = {"Los Angeles": (34.05, -118.24), "San Francisco": (37.77, -122.42), "Seattle": (47.61, -122.33), "Portland": (45.52, -122.68), "Denver": (39.74, -104.99), "Mount Rainier": (46.85, -121.76), "San Diego": (32.72, -117.16), "Vancouver": (49.28, -123.12)}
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
CAM = {"flip": [(C1, -4, -80, 2.0, 1130, 0), (OVER, 6, -84, 1.80, 1130, 0), (LAND, 24, -112, 1.28, 1130, 0), (M["flip_end"], 25, -113, 1.20, 1130, 0), (M["la"] + .75, 35.6, -117.6, .46, 1130, 6), (M["la_end"] + .5, 35.6, -117.6, .43, 1130, 6)],
       "turn": [(M["turn"] - .3, 32, -110, 1.02, 1060, 0), (M["turn_end"] + .5, 32, -110, 1.12, 1060, 0)],
       "arica": [(M["arica"] - .3, -21, -72, .62, 1130, 16), (word("fourteen"), -19.4, -70.4, .26, 1150, 34), (M["arica_end"] + .5, -19.3, -70.2, .235, 1150, 36)],
       "rain": [(M["rain"] - .3, -39.4, -72.6, .34, 1160, 10), (M["rain_end"] + .5, -39.6, -72.8, .29, 1160, 10)],
       "ice": [(M["ice"] - .3, 43, -120, .60, 1130, 4), (word("glacier") + .3, 46.9, -121.6, .20, 1130, 10)],
       "why": [(M["why"] - .3, 1, -111, 2.16, 985, 0), (word("arica", M["why"]) + .5, 1, -98, 2.02, 985, 0), (M["why_end"] + .3, 1, -96, 1.98, 985, 0)],
       "storm": [(M["storm"] - .3, -40, -84, 1.05, 1130, 0), (word("andes") + .2, -46.5, -77, .56, 1150, 14), (END + .4, -47.5, -75.5, .46, 1150, 20)]}
SOUTH = {"arica", "rain", "why", "storm"}
def view(t, k, th=0., s=0.):
    G.SUN = SUN_S if k in SOUTH and k != "why" else np.array([.25, -.25, .02]) if k == "why" else SUN_N; o = globe(t, CAM[k], th, s); G.SUN = SUN_N; return o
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
def twins(t, titles=1.):
    z = .47 - .045 * ez(t, 0, C1 + .4) - .010 * math.sin(t); cn, a = pane(t, 0, z); th = math.pi * glide(t, UPS, UPE); s = -math.cos(th); s = s if abs(s) > .012 else .012; cs, b = pane(t, 1, z, H - 1120 if s < 0 else 1120)
    X = np.float32([[1, 0, 0], [0, s, cn.cy - cs.cy * s]]); b = cv2.warpAffine(b, X, (W, H), flags=cv2.INTER_LINEAR if abs(s) > .5 else cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 15, 36)); b *= 1 - .45 * math.sin(th) ** 2
    im = np.empty_like(a); im[:, :W // 2] = a[:, 270:810]; im[:, W // 2:] = b[:, 270:810]; im *= 1 - np.exp(-((np.arange(W, dtype=f) - W / 2) / 5) ** 2)[None, :, None] * .9; scrim(im, 330, 250, .55)
    v = 1 - ez(abs(math.sin(th)), .0, .35)
    for n, la, lo, sz in (("San Francisco", 37.77, -122.42, 38), ("Los Angeles", 34.05, -118.24, 38)): x, y, _ = cn.project(la, lo); x -= 270; dot(im, x, y, 9, COLD, 1); w = font("Inter-Bold", sz).getlength(n); text(im, (min(max(x, w / 2 + 24), W / 2 - w / 2 - 22), y + 46), n, sz, COLD, 1, sh=1.)
    for n, la, lo, sz in (("Concepci\u00f3n", -36.83, -73.05, 38), ("Santiago", -33.45, -70.65, 38)): x, y, _ = cs.project(la, lo); x += 270; y = cn.cy + (y - cs.cy) * s; w = font("Inter-Bold", sz).getlength(n); dot(im, x, y, 9, GOLD, v); text(im, (min(max(x, W / 2 + w / 2 + 22), W - w / 2 - 24), y + 46), n, sz, GOLD, v, sh=1.)
    for s_, x, c in (("California", 270, COLD), ("Chile", 810, GOLD)): text(im, (x, 1490), s_, 62, c, ez(t, UPE - .5, UPE - .1) if s_ == "Chile" else 1, face="Gloock-Regular", sh=1.)
    text(im, (810, 1490), "Its twin", 62, GOLD, 1 - ez(t, UPS, UPS + .3), face="Gloock-Regular", sh=1.)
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
def lions(t):
    a = CUTS[2]; h = H // 2; im = np.zeros((H, W, 3), f); z = 1 - .012 * (t - a); w = ez(t, word("valdivia") - .35, word("valdivia") + .3)
    for i, n in enumerate(("sf", "vald")): p = photo(n); H0, W0 = p.shape[:2]; k = min(W0, H0 * W / h) * .98; im[i * h:(i + 1) * h] = pic(n, W0 / 2, H0 / 2, k * z, W, h) * (1 if i == 0 else .10 + .90 * w)
    scrim(im, 960, 150, .72); k = ez(t, a, a + .3); text(im, (W / 2, 906), "San Francisco", 60, COLD, k, face="Gloock-Regular", sh=1.); text(im, (W / 2, 1016), "Valdivia, Chile", 60, GOLD, k * w, face="Gloock-Regular", sh=1.); return im
def onward(t):
    cam, im, draw = view(t, "turn", math.pi, SL); draw(); t0 = word("further") - .5; run(im, cam, t0, t, 1.); k = ez(t, CUTS[3], CUTS[3] + .3); title(im, (("Follow the twin", PAPER), ("further.", GOLD)), k * (1 - ez(t, word("gets") - .15, word("gets") + .1)), y=280, size=112, step=110); title(im, (("It gets", PAPER), ("strange.", GOLD)), ez(t, word("gets") - .05, word("gets") + .2), y=280, size=112, step=110)
    for n, s, sub, d in (("Santiago", "r", None, 0), ("Buenos Aires", "l", "in New Mexico", .5), ("Arica", "r", None, 1.5), ("San Rafael", "r", "near Seattle", 1.5)):
        q = ez(t, t0 + d, t0 + d + .3); x, y, v = cam.project(*at(n)); g = 1 if s == "l" else -1
        if v: dot(im, x, y, 9, GOLD, q); text(im, (x + 22 * g, y - (14 if sub else 0)), {"San Rafael": "A surprise"}.get(n, n), 42, GOLD, q, s, sh=1.); sub and text(im, (x + 22 * g, y + 28), sub, 32, PAPER, q, s, sh=1.)
    return im
def arica(t):
    cam, im, draw = view(t, "arica"); a = CUTS[4]; T = word("fourteen"); n = ez(t, T - .55, T + .6); here(im, cam, "Arica", ez(t, a + .1, a + .4), "l", GOLD, 60, 30, 0); k = ez(t, word("once") - .25, word("once")); title(im, ((f"{round(14 * n)} years", WARM), ("without rain", PAPER)), k, 290, 132, 124); title(im, (("Arica, Chile", GOLD),), win(t, a + .1, word("once") - .1), 300, 116); text(im, (W / 2, 512), "October 1903 to January 1918", 38, PAPER, ez(t, T + .3, T + .7), sh=1.); return im
def rain(t):
    cam, im, draw = view(t, "rain"); a = CUTS[5]; v = word("valdivia", M["rain"]); rainfall(im, t, ez(t, v - .5, v + .1)); here(im, cam, "Valdivia", ez(t, v - .2, v + .1), "l", GOLD, 58, 30, 0); s = word("seattle", M["rain"]); text(im, (W / 2, 250), "Rain in a year", 70, PAPER, ez(t, a + .1, a + .4), face="Gloock-Regular", sh=1.)
    for y, n, m, c, q in ((372, "Valdivia", "1.9 m", COLD, word("far", M["rain"]) - .1), (482, "Seattle", "1.3 m", WARM, s - .15)): k = ez(t, q, q + .25); text(im, (130, y), n, 62, PAPER, k, "l", face="Gloock-Regular", sh=1.); text(im, (770, y), m, 92, c, k, "r", sh=1.); text(im, (950, y + 8), {"1.9 m": "76 in", "1.3 m": "52 in"}[m], 50, c, k, "r", sh=1.)
    return im
def ice(t):
    cam, im, draw = view(t, "ice", math.pi, SL); draw(); a = ez(t, CUTS[6] + .1, CUTS[6] + .5); here(im, cam, "Seattle", a, "r", COLD, 54, 26, 0); here(im, cam, "Portland", a, "r", COLD, 44, 22, 0); here(im, cam, "Mount Rainier", ez(t, word("short") - .1, word("short") + .3), "l", PAPER, 38, 22, -26); x, y, v = cam.project(*at("San Rafael")); q = ez(t, word("short") - .2, word("short") + .2); p = .5 + .5 * math.sin(t * 7); Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - 34 - 16 * p) / 4) ** 2) * 150 * q)[..., None].astype(f) * A(1, .86, .56); dot(im, x, y, 11, GOLD, q); title(im, (("Just short of Seattle...", PAPER),), a, 300, 92); return im
def glacier(t):
    a = CUTS[7]; b = CUTS[8] + .36; u = (t - a) / (b - a); e = u * u * (3 - 2 * u) * .5 + u * .5; im = pic("ice", 1330 - 330 * e, 1960 - 60 * e, 1180 + 560 * e); scrim(im, 330, 260, .62); scrim(im, 1500, 130, .4); k = ez(t, a, a + .25); q = word("running"); title(im, (("A glacier.", PAPER),), k * (1 - ez(t, q - .2, q)), 300, 140); title(im, (("The closest to the equator", PAPER), ("that reaches the sea.", COLD)), ez(t, q - .1, q + .2), 270, 82, 92); text(im, (W / 2, 446 if t > q - .1 else 420), "San Rafael, Chile. Seen from space.", 36, PAPER, k, sh=1.); return im
HI = ((36., -141., -1), (-29., -91., 1))
def highs(im, cam, t, a):
    if a <= .01: return
    L = []
    for la0, lo0, sg in HI:
        x, y, _ = cam.project(la0, lo0); Y, X = np.mgrid[:H, :W].astype(f); im += np.exp(-((X - x) / 150) ** 2 - ((Y - y) / 135) ** 2)[..., None] * A(255, 150, 70) * .34 * a
        for g in gusts()[:95]:
            r = 4 + 13 * g[0] ** .7; ph = g[1] * 2 * math.pi + sg * t * (1.15 - .035 * r); q = np.linspace(-.85, 0, 14) * sg + ph; P_ = [cam.project(la0 + r * .86 * math.sin(v), lo0 + r * math.cos(v) / math.cos(math.radians(la0)), .006) for v in q]; L.append(([p[:2] for p in P_], [k * p[2] * .8 * (.5 + .5 * g[2]) for k, p in zip(np.linspace(0, 1, 14), P_)], 2.2 + g[4], (255, 196, 132)))
    strokes(im, L, 5, a)
def storms(im, cam, t, tracks, a, spread=7., n=60, speed=.26):
    from scipy.interpolate import PchipInterpolator
    if a <= .01: return
    L = []
    for i, c in enumerate(tracks):
        C = [PchipInterpolator(np.linspace(0, 1, len(c)), [p[k] for p in c]) for k in (0, 1)]
        for g in gusts()[i * n:(i + 1) * n]:
            u = (g[1] + t * speed * (.7 + .6 * g[2])) % 1; q = np.linspace(max(0, u - .16), u, 14); w = (g[0] - .5) * 2 * spread; P_ = [cam.project(float(C[0](v)) + w, float(C[1](v)), .006) for v in q]; L.append(([p[:2] for p in P_], [(v - u + .16) / .16 * math.sin(math.pi * u) ** .5 * p[2] * .95 * (.5 + .5 * g[2]) for v, p in zip(q, P_)], 2.3 + 1.4 * g[4], (170, 206, 255)))
    strokes(im, L, 5, a)
def why(t):
    cam, im, draw = view(t, "why"); a = CUTS[8]; h = word("high", M["why"]) - .5; b = word("blocks") - .5; k = ez(t, h, h + .6); highs(im, cam, t, k); storms(im, cam, t, ([(43, -178), (47, -160), (55, -147), (60, -138)], [(-41, -135), (-45, -112), (-51, -95), (-54, -78)]), ez(t, b, b + .6), 3.5, 60, .34)
    for la0, lo0, _ in HI: x, y, _v = cam.project(la0, lo0); text(im, (min(max(x, 190), 760), y), "High pressure", 42, PAPER, k, sh=1.)
    here(im, cam, "Los Angeles", ez(t, a + .1, a + .4), "l", COLD, 42, 20, 0); q = ez(t, word("arica", M["why"]) - .2, word("arica", M["why"]) + .1); here(im, cam, "Santiago", ez(t, a + .1, a + .4), "l", GOLD, 42, 20, 0); here(im, cam, "Arica", q, "l", GOLD, 54, 24, 0); x, y, _v = cam.project(-18.48, -70.32); Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - 30 - 10 * math.sin(t * 6)) / 4) ** 2) * 150 * q)[..., None].astype(f) * A(1, .86, .56)
    z = word("arica", M["why"]) - .15; title(im, (("So why?", PAPER),), win(t, a + .1, h + .1), 300, 130); title(im, (("In summer, high pressure", WARM), ("blocks the rain.", PAPER)), win(t, h + .05, z + .1), 270, 84, 98); text(im, (W / 2, 446), "Each coast in its own summer", 34, PAPER, win(t, h + .3, z + .1), sh=1.); title(im, (("Arica never", PAPER), ("escapes it.", WARM)), ez(t, z, z + .25), 270, 104, 106); return im
@lru_cache(None)
def flakes(): return np.random.default_rng(12).random((420, 5))
def snowfall(im, t, a):
    if a <= .01: return
    lay = np.zeros((H, W), np.uint8)
    for x, y, z, p, q in flakes(): v = .10 + .20 * z; yy = (y + t * v) % 1.06 * H - 40; xx = (x + .10 * t * (.4 + z) + .012 * math.sin(t * (1 + p) + q * 6)) % 1.06 * W - 30; cv2.circle(lay, (int(xx * 16), int(yy * 16)), int((1.4 + 4.2 * z ** 2) * 16), int(110 + 145 * p), -1, cv2.LINE_AA, 4)
    im += cv2.GaussianBlur(lay, (0, 0), 1.1).astype(f)[..., None] / 255 * A(236, 242, 255) * .85 * a
def storm(t):
    cam, im, draw = view(t, "storm"); a = CUTS[9]; storms(im, cam, t, ([(-44, -128), (-45, -108), (-46, -90), (-47, -74.5)], [(-51, -126), (-51, -106), (-50, -90), (-49.5, -75)]), ez(t, a + .1, a + .8), 5.5, 85, .30); s = word("snow", M["storm"]); snowfall(im, t, ez(t, s - 1., s + .1)); z = word("andes") - .15
    title(im, (("Southern Ocean", COLD), ("storms", PAPER)), win(t, a + .15, z + .1), 280, 116, 112); title(im, (("The Andes catch them,", PAPER), ("as snow.", COLD)), ez(t, z, z + .25), 280, 92, 104); q = ez(t, z + .1, z + .5); x, y, v = cam.project(-46.69, -73.85); dot(im, x, y, 11, GOLD, q); text(im, (x - 28, y), "The glacier", 46, GOLD, q, "r", sh=1.); return im
SCENES = [twins, flip, same, lions, onward, arica, rain, ice, glacier, why, storm]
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
