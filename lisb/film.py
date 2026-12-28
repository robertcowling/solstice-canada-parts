"""film.py: "A big red bridge. Very steep hills. San Francisco? No. Lisbon." Portugal slides along its own latitude onto California.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); SL = -113.301
GOLD, PAPER, COLD, WARM = (255, 214, 140), (255, 250, 242), (176, 208, 255), (255, 178, 120); ICE = (14, 38, 84); A3 = (226, 232, 110)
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
        if (w in ("than", "lands", "built", "sits") or w == "thousand") or re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",")  or len(cur) >= 4 and w.lower() not in ("for", "as", "a", "the", "from", "an", "in", "of", "to", "and", "half", "behind", "than", "three", "one", "those,") and left(b) >= 3 and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(M["sf"] - .1, M["apart"] - .1), (M["karl_end"] - .6, M["karl_end"] + .1)]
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
            lo = lon0 + (lon1 - lon0) * q; l2 = la + .3 * math.sin(q * 5 + g[3] * 6) * (.5 + g[4]); x, y, v = cam.project(l2, lo, up); pts.append((x, y)); k = (q - u + .16) / .16; k = k * math.sin(math.pi * min(max(u, 0), 1)) ** .6 * v
            if stop: k *= 1 - G.S(lo, stop - 4, stop + (la - 50) * -.55)
            al.append(k * .8 * (.5 + .5 * g[2]))
        L.append((pts, al, 1.8 + 1.2 * g[4], col))
    strokes(im, L, 4, a)
# ---------- the continent that flips
@lru_cache(None)
def shape(k): a = np.load(f'{HERE}/data/lines.npz')[k].astype(float); b = np.flatnonzero(np.isnan(a[:, 0])); return [p[~np.isnan(p[:, 0])] for p in np.split(a, b) if (~np.isnan(p[:, 0])).sum() > 4]
@lru_cache(None)
def outline():
    return shape('pt')
def projv(cam, la, lo, up):
    a, b = np.radians(la), np.radians(lo); p = np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], 1) * (1 + up)[:, None]; q = p - cam.c; z = q @ cam.F; r2 = (p * p).sum(1); d = -q; d /= np.linalg.norm(d, axis=1)[:, None]; b0 = (p * d).sum(1); s = b0 * b0 - r2 + 1; hid = (b0 < 0) & (s > 0) if up.max() > 1e-6 else ((cam.c - p) * p).sum(1) < .015
    return W / 2 + cam.f * (q @ cam.R) / z, cam.cy - cam.f * (q @ cam.U) / z, ~hid
BLUE, AMBER = A(92, 150, 255), A(255, 190, 78)
def relief(cam, s):
    """Portugal's own hills as light and shade, s degrees east of home."""
    X, Y = np.meshgrid((np.arange(W // 2) * 2 + 1. - W / 2) / cam.f, (cam.cy - np.arange(H // 2) * 2 - 1.) / cam.f); _, p, _, _, _, _ = G.sphere(cam, X, Y, 1.); la, lo = G.ll(p); r = G.ring(G.data()["ring_pt_sh"], la, lo - s, "pt") / 255 - .5; return cv2.resize(r, (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
def solid(im, m, col, a, sh=0.):
    """Paint a country in its own colour; the ground still shows a little."""
    lum = im.mean(2, keepdims=True) / 255; k = m * a; c = col * np.clip(.82 + .35 * lum + 1.5 * sh, .30, 1.25); im *= 1 - k; im += c * k
def paint(im, cam, k, col, a, tr=lambda la, lo: (la, lo), sh=0.):
    if a <= .01: return
    msk = np.zeros((H, W), np.uint8)
    for p in shape(k):
        la, lo = tr(p[:, 0], p[:, 1]); x, y, v = projv(cam, la, lo, np.zeros(len(p))); q = np.round(np.stack([x, y], 1)[v] * 16)
        if len(q) > 3 and np.abs(q).max() < 3e5: cv2.fillPoly(msk, [q.astype(np.int32)], 255, cv2.LINE_AA, 4)
    solid(im, msk.astype(f)[..., None] / 255, col, a, sh)
def glide(t, a, b): x = min(max((t - a) / (b - a), 0), 1); return x * x * (3 - 2 * x) * .6 + ez(x) * .4
def hold(keys, t):
    for a, b in zip(keys, keys[1:]):
        if t < b[0]: k = max(0, ez(t, a[0], b[0]) * .82 + (t - a[0]) / (b[0] - a[0]) * .18); return tuple(p + (q - p) * k for p, q in zip(a[1:], b[1:]))
    return keys[-1][1:]
def scrim(im, y, s, k): im *= 1 - (np.exp(-((np.arange(H, dtype=f) - y) / s) ** 2) * k)[:, None, None]
def title(im, L, a, y=300, size=112, step=114, sh=1.):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, int(min(size, size * 960 / font("Gloock-Regular", size).getlength(s))), c, a, face="Gloock-Regular", sh=sh)
def earth(t, cam):                                             # the light follows the camera, so no country is left in the dark
    u = -cam.F; G.SUN = u * .75 + np.array([0, 0, .25 if cam.c[2] > 0 else -.25]) + cam.R * -.35; return G.earth(t, cam)
def line(im, cam, pts, col=COLD, a=1., w=3, tr=lambda la, lo: (la, lo), glow=(90, 150, 255)):
    if a <= .01: return
    lay = np.zeros((H, W), np.uint8)
    for p in pts:
        la, lo = tr(p[:, 0], p[:, 1]); x, y, v = projv(cam, la, lo, np.zeros(len(p))); v = v & (np.abs(x) + np.abs(y) < 9000); k = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
        for i in np.flatnonzero(v[:-1] & v[1:]): cv2.line(lay, tuple(map(int, k[i])), tuple(map(int, k[i + 1])), 255, w, cv2.LINE_AA, 4)
    l = lay.astype(f) / 255; g = cv2.GaussianBlur(l, (0, 0), 10); im *= 1 - np.clip(cv2.GaussianBlur(l, (0, 0), 5), 0, .5)[..., None] * a; im += g[..., None] * A(*glow) * 1.2 * a; k = l[..., None] * a; im *= 1 - k; im += k * A(*col)
# ---------- photographs
@lru_cache(None)
def photo(n): return cv2.imread(f"{HERE}/data/{n}.jpg")[..., ::-1].astype(f) if n != "corkb" else np.clip(255 * (photo("cork") / 255) ** .62 * A(1.06, 1.02, .96), 0, 255)
def pic(n, cx, cy, w, ow=W, oh=H):
    """A window w source pixels wide around (cx, cy), at ow x oh, sampled finely enough not to shimmer."""
    p = photo(n) if isinstance(n, str) else n; k = w / ow; b = max(1, k); X = np.float32([[k, 0, cx - k * (ow - 1) / 2], [0, k, cy - k * (oh - 1) / 2]]); return cv2.warpAffine(cv2.GaussianBlur(p, (0, 0), .42 * b) if b > 1.15 else p, X, (ow, oh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
@lru_cache(None)
def round_mask(w, h, r=26): m = Image.new("L", (w * 4, h * 4), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), r * 4, fill=255); return np.asarray(m.resize((w, h), Image.LANCZOS)).astype(f) / 255
CX, CY, CW, CHH = (285, 795), 720, 490, 470
def card(im, src, cx, cy, w, h, col, tag, a, xy, live=0., over=None):
    """A photograph held above the map by a fine line to its own dot."""
    if a <= .01: return
    cy = cy + 22 * (1 - a); top = int(round(cy - h / 2)); lft = int(round(cx - w / 2)); x, y = xy
    strokes(im, [([(cx, top + h), (cx, top + h + 26), (x, y - 16)], [a, a], 3, col)], 4, .9)
    m = round_mask(w, h); sh = np.zeros((H, W), f); sh[top:top + h, lft:lft + w] = m; sh = cv2.GaussianBlur(sh, (0, 0), 20); im *= 1 - sh[..., None] * .55 * a
    e = round_mask(w + 8, h + 8, 30)[..., None] * a; r = im[top - 4:top + h + 4, lft - 4:lft + w + 4]; r *= 1 - e; r += e * A(*col)
    p = pic(src[0], src[1], src[2], src[3] * (1 - .05 * live), w, h); p = over(p) if over else p; g = np.linspace(0, 1, h, dtype=f)[:, None, None]; p = np.clip(p * (1 - .55 * np.clip((g - .74) / .26, 0, 1)), 0, 255); k = m[..., None] * a; r = im[top:top + h, lft:lft + w]; r *= 1 - k; r += k * p
    text(im, (cx, top + h - 40), tag, 38, col, a, sh=1.)
def pin(im, xy, name, side, col, a, dy=0, size=46):
    if a <= .01: return
    x, y = xy; dot(im, x, y, 11, col, a); text(im, (x + (32 if side == "l" else -32), y + dy), name, size, col, a, side, sh=1.)
WG, NC, IC = (255, 168, 78), (255, 234, 184), (206, 226, 255); ORANGE = (255, 122, 74); T = "Gloock-Regular"; LIS, SF = (38.7223, -9.1393), (37.7749, -122.4194)
sl = lambda s: (lambda la, lo: (la, lo + s))
def portugal(im, cam, s, a=1., fill=.80, up=0.):
    """Portugal in solid gold, s degrees from home, on a soft shadow; up lifts the shadow away while it travels."""
    if a <= .01: return
    if up > .01:
        shd = np.zeros((H // 2, W // 2), np.uint8)
        for p in shape("pt"):
            x, y, v = projv(cam, p[:, 0], p[:, 1] + s, np.zeros(len(p))); q = np.round(np.stack([x + 14 * up, y + 26 * up], 1)[v] * 8).astype(np.int32)
            if len(q) > 3: cv2.fillPoly(shd, [q], 255, cv2.LINE_AA, 4)
        im *= 1 - cv2.resize(cv2.GaussianBlur(shd, (0, 0), 7), (W, H)).astype(f)[..., None] / 255 * .55 * a * up
    paint(im, cam, "pt", AMBER, fill * a, sl(s), relief(cam, s)); line(im, cam, shape("pt"), NC, a, 4, sl(s), WG)
def full(n, cx, cy, w, g=(.42, .55), fx=1.):
    """A photograph filling the screen, shaded a little behind the words at the top and the captions."""
    p = pic(n, cx, cy, w).copy(); p = (p - 110) * 1.05 + 110; Y = np.arange(H, dtype=f)[:, None, None]; p = p * (1 - g[0] * np.exp(-((Y - 330) / 280) ** 2)) * (1 - g[1] * np.exp(-((Y - 1520) / 210) ** 2)); return np.clip(p, 0, 255)
def mixf(a, b, k): return a() if k <= 0 else b() if k >= 1 else a() * (1 - k) + b() * k
@lru_cache(None)
def fogtex():
    r = np.random.default_rng(4); o = np.zeros((1024, 2048), f)
    for s, g in ((150, 1.), (70, .6), (30, .32), (13, .14)): q = cv2.GaussianBlur(np.pad(r.standard_normal((1024, 2048)).astype(f), 300, mode="wrap"), (0, 0), s)[300:-300, 300:-300]; o += q / q.std() * g
    return o / o.std()
def fog(im, t, a, y=1000., h=900., tint=(226, 230, 240)):
    """Fog that drifts in from the west: two sheets of soft noise at different speeds, thickest round height y."""
    if a <= .01: return
    X, Y = np.meshgrid(np.arange(0, W, 4, dtype=f), np.arange(0, H, 4, dtype=f)); n = fogtex(); g = lambda sx, sp, o: cv2.remap(n, np.mod(X * sx - t * sp + o, 2047).astype(f), np.mod(Y * sx * 1.7 + o, 1023).astype(f), cv2.INTER_LINEAR)
    k = np.clip(.5 + .30 * g(.75, 34, 0) + .22 * g(1.3, 62, 500), 0, 1) * np.exp(-((Y - y) / h) ** 2); k = cv2.resize(k.astype(f), (W, H), interpolation=cv2.INTER_CUBIC)[..., None] * a; im *= 1 - k; im += k * A(*tint)
# ---------- the riddle
C_ST, C_SU, C_Q, C_NO = word("very") - .12, word("and") - .12, M["sf"] - .14, M["lisbon"] - .16
def hook(t):
    if t < C_ST: im = full("bridge", 1215 + 14 * t, 960, 1010 - 26 * t); title(im, (("Where is this?", PAPER),), 1, 330, 136); return im
    if t < C_SU: u = t - C_ST; im = full("street", 800, 1080, 1230 - 26 * u); title(im, (("Where is this?", PAPER),), 1, 330, 136); return im
    if t < C_Q: u = t - C_SU; im = full("surf", 1075, 838, 935 - 26 * u); title(im, (("Where is this?", PAPER),), 1, 330, 136); return im
    im = full("bridge", 1190, 850, 960 - 20 * (t - C_Q), (.55, .55)); n = word("no", M["no"] - .2) - .04; k = ez(t, C_Q, C_Q + .2); title(im, (("San Francisco?", GOLD if t < n else (206, 206, 214)),), k, 300, 140)
    e = ez(t, n, n + .22)
    if e > 0: w = 470; lay = np.zeros((H, W), np.uint8); cv2.line(lay, (int((W / 2 - w) * 16), 312 * 16), (int((W / 2 - w + 2 * w * e) * 16), int((312 - 14 * e) * 16)), 255, 13, cv2.LINE_AA, 4); m = lay.astype(f)[..., None] / 255; im *= 1 - m; im += m * A(255, 92, 72); title(im, (("No.", PAPER),), e, 452, 130)
    return im
# ---------- Portugal goes west
GO, LAND = word("slide") - .1, word("california") + .55; FITS, NEAT = word("fits") - .1, word("neatly") - .08; NAPA = M["napa"] - .1; WINE, CORK, PAIR = word("wine", M["napa"]) - .1, word("portugal", M["wine"]) - .1, M["wine"] - .14
def travel(t):
    s = SL * glide(t, GO, LAND); c0 = C_NO; ap = M["apart"]
    la, lo, z = path(((c0, 38.75, -9.2, .115), (ap - .15, 39.7, -8.9, .33), (ap + 1.9, 38, -65.8, 1.80), (GO, 38, -67, 1.78), ((GO + LAND) / 2, 39.5, -78, 1.12), (LAND, 39.2, -121.3, .44), (NEAT, 39.4, -121.3, .40), (NAPA + .1, 39.2, -121.5, .385), (WINE, 38.45, -122.35, .165), (CUTS[1] + .3, 38.42, -122.35, .150)), t); cam = G.Cam(la, lo, z, 42, 1060 + 130 * ez(t, WINE - .4, WINE + .7), 0); im = earth(t, cam)
    k = win(t, ap + .2, LAND + .3, .6, .5); strokes(im, [(p, [.9] * len(p), 3, (255, 214, 140)) for p in seg(cam, 38.72, -128, -9.14, 260)], 5, k * .75)
    c = ez(t, GO, LAND - .5); paint(im, cam, "ca", BLUE, .30 * c); line(im, cam, shape("ca"), IC, c * .95, 3)
    if t > GO: line(im, cam, shape("pt"), COLD, .55 * (1 - ez(t, LAND - .6, LAND)), 2)
    mv = math.sin(math.pi * min(max((t - GO) / (LAND - GO), 0), 1)); portugal(im, cam, s, ez(t, c0 + .15, c0 + .75), .80 - .22 * ez(t, WINE - .6, WINE + .2), mv); line(im, cam, shape("ca"), IC, .8 * ez(t, LAND - .3, LAND + .2), 3); scrim(im, 330, 260, .62)
    sfa = ez(t, ap + .7, ap + 1.1); P = cam.project(LIS[0], LIS[1] + s); Q = cam.project(*SF); near = ez(t, LAND - .8, LAND)
    far = win(t, ap + .3, GO + .5, .5, .4); wide = win(t, ap + .7, LAND - .9, .4, .5); pin(im, P[:2], "Lisbon", "l", GOLD, float(P[2]) * (1 - far)); dot(im, *P[:2], 11, GOLD, far); text(im, (P[0] - 30, P[1] - 44), "Lisbon", 46, GOLD, far, "r", sh=1.)
    pin(im, Q[:2], "San Francisco", "r", COLD, near * Q[2], 30, 44); dot(im, *Q[:2], 11, COLD, wide * Q[2]); text(im, (max(Q[0] - 8, 60), Q[1] - 44), "San Francisco", 46, COLD, wide * Q[2], "l", sh=1.)
    if t < ap: title(im, (("Lisbon.", GOLD),), win(t, c0 + .05, ap - .02, .15, .2), 360, 190)
    title(im, (("5,680 miles apart", PAPER),), win(t, ap + .6, GO + .05, .25, .2), 320, 116); text(im, (W / 2, 416), "9,140 km", 50, PAPER, win(t, ap + .6, GO + .05, .25, .2), sh=1.)
    title(im, (("Now slide Portugal", PAPER), ("straight across...", GOLD)), win(t, GO, FITS, .25, .2), 290, 108); title(im, (("It fits.", PAPER),), win(t, FITS, NAPA, .15, .2), 300, 140); title(im, (("Neatly.", GOLD),), win(t, NEAT, NAPA, .15, .2), 440, 140)
    hd = word("handy") - .5; title(im, (("Lisbon lands in", PAPER), ("Napa wine country.", GOLD)), win(t, NAPA + .1, PAIR + .05, .25, .2), 280, 108)
    L, R = CX; b = CUTS[1] + .3
    if t > PAIR:
        a0, a1 = win(t, PAIR, b, .3, .2), win(t, CORK, b, .25, .2); u = (t - PAIR) / (b - PAIR); card(im, ("wine", 1700, 1050, 2350), L, 755, CW, CHH, COLD, "Napa, California", a0, Q[:2] if False else P[:2], u); card(im, ("corkb", 1500, 1400, 2300), R, 755, CW, CHH, GOLD, "Cork oaks, Portugal", a1, P[:2], u)
        title(im, (("Napa makes the wine.", COLD),), a0, 270, 100); title(im, (("Portugal, the corks.", GOLD),), a1, 385, 100); dot(im, *P[:2], 11, GOLD, 1)
    if 0 < t - LAND < 1.2: g = t - LAND; x, y, _ = cam.project(39.6, -121.4); rr = 60 + 620 * g ** .6; yy, xx = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(xx - x, yy - y) - rr) / (24 + 50 * g)) ** 2) * 80 * (1 - ez(g, 0, 1.15)))[..., None] * A(1, .80, .56)
    return im
# ---------- two panels, one above the other
PW, PH2, PY = 1040, 460, (450, 930)
@lru_cache(None)
def back():
    y = np.linspace(0, 1, H, dtype=f)[:, None, None]; return (A(24, 22, 52) * (1 - y) + A(48, 40, 84) * y) * np.ones((1, W, 1), f)
def panel(im, p, i, col, tag, a=1., dx=0., side="l"):
    x0 = int(round(20 + dx)); y0 = PY[i]; l, r = max(x0, 0), min(x0 + PW, W)
    if r <= l or a <= .01: return
    m = round_mask(PW, PH2)[..., None][:, l - x0:r - x0] * a; q = im[y0:y0 + PH2, l:r]; q *= 1 - m; q += m * p[:, l - x0:r - x0]
    if tag: text(im, (x0 + (36 if side == "l" else PW - 36), y0 + 48), tag, 40, col, a, side, sh=1.)
def bridges(t):
    im = back().copy(); c0 = CUTS[1]; u = t - c0; o, ma, no, ot, gr = word("international") - .1, word("same", M["bridge"]) - .5, word("isn't") - .22, word("other") - .1, word("grey") - .12
    panel(im, pic("bridge", 1330 - 5 * u, 888, 1500 - 10 * u, PW, PH2), 0, PAPER, "Lisbon"); e = glide(t, ot, ot + .7)
    if e < 1: panel(im, pic("golden", 1430 - 5 * u, 1080, 2800 - 18 * u, PW, PH2), 1, PAPER, "Golden Gate Bridge", 1, -1100 * e, "r")
    if e > 0: panel(im, pic("bay2", 1533 - 5 * u, 900, 2780 - 12 * u, PW, PH2), 1, PAPER, "Bay Bridge", 1, 1100 * (1 - e))
    title(im, (("That bridge...", PAPER),), win(t, c0 + .1, o, .2, .15), 320, 124); title(im, (("International Orange.", ORANGE),), win(t, o, ma, .2, .2), 320, 116); title(im, (("Same builders?", PAPER),), win(t, ma, no, .2, .12), 320, 124); title(im, (("No.", GOLD),), win(t, no, ot, .12, .15), 320, 150); title(im, (("The other bridge.", PAPER),), win(t, ot, gr, .2, .12), 320, 124); title(im, (("The grey one.", (204, 212, 222)),), ez(t, gr, gr + .15), 320, 134); return im
# ---------- the weather, twice
RAIN = dict(Lisbon=[95.9, 71.2, 66.7, 63.4, 50.7, 13.4, 2.9, 5.0, 35.9, 102.9, 114.6, 100.0], SF=[25.4 * v for v in (4.40, 4.37, 3.15, 1.60, .70, .20, .01, .06, .10, .94, 2.60, 4.76)])
@lru_cache(None)
def flat(): z = np.load(f"{HERE}/data/flat.npz"); return {k: z[k].astype(f) for k in z.files}
def geo(n, la, lo): x0, q, top, qy = flat()[n + "_geo"]; return (lo - x0) * q, (top - la) * qy
def bands(v, lv, cols):
    """Filled bands with a soft line of light between them."""
    i = np.searchsorted(lv, v).clip(0, len(cols) - 1); return np.array(cols, f)[i]
def soft(a, s=.7): return cv2.GaussianBlur(a, (0, 0), s)
@lru_cache(None)
def msl(n):
    d = flat(); v = d[n + "_msl"]; lv = np.arange(1008, 1027, 2.); cols = [(96, 134, 206), (116, 156, 216), (142, 180, 224), (172, 202, 230), (204, 220, 232), (236, 226, 208), (244, 208, 164), (246, 188, 124), (246, 168, 92), (244, 150, 74), (240, 136, 64)]; c = np.repeat(np.repeat(v, 1, 0), 1, 1); im = soft(bands(c, lv, cols)); gy, gx = np.gradient(v); g = np.hypot(gx, gy) + 1e-4; land = d[n + "_land"][..., None] / 255; im = im * (1 - land * .30) + A(250, 250, 244) * land * .30
    for L in lv: k = np.exp(-(((v - L) / g) / 1.35) ** 2)[..., None] * .85; im = im * (1 - k) + A(70, 58, 88) * k
    k = d[n + "_line"][..., None] / 255; im = im * (1 - k * .95) + A(28, 26, 60) * k * .95; return im
TOP = dict(pw=(-34, 36), cw=(-148, 37.5))
@lru_cache(None)
def high(n): v = flat()[n + "_msl"]; w = v.copy(); X, Y = np.meshgrid(np.arange(PW), np.arange(PH2)); w[(X < 60) | (X > (620 if n == "pw" else 700)) | (Y < 60) | (Y > PH2 - 60)] = 0; y, x = np.unravel_index(w.argmax(), w.shape); return x, y, v[y, x]
def ptext(p, xy, s, size, col, a=1., face="Inter-Bold", anchor="m", sh=.9):
    """Words on a panel: drawn on a full sheet, then cut back."""
    z = np.zeros((H, W, 3), f); z[:PH2, :PW] = p; text(z, xy, s, size, col, a, anchor + "m", face, sh); p[:] = z[:PH2, :PW]
def streaks(p, L, a, blur=2.):
    lay = np.zeros((PH2 * 2, PW * 2), np.uint8)
    for pts, al, w in L:
        for (x0, y0), (x1, y1), k in zip(pts, pts[1:], al):
            if k > .02: cv2.line(lay, (int(x0 * 32), int(y0 * 32)), (int(x1 * 32), int(y1 * 32)), int(255 * min(k, 1)), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
    return cv2.resize(lay, (PW, PH2), interpolation=cv2.INTER_AREA).astype(f)[..., None] / 255 * a
@lru_cache(None)
def seeds(): return np.random.default_rng(21).random((260, 5))
def rainflow(p, n, t, a):
    """Rain comes in from the west and is steered up and over the top of the high."""
    if a <= .01: return
    hx, hy, _ = high(n); L = []
    for g in seeds()[:120]:
        def at(q): x = -120 + q * (PW + 240); return x, 40 + 150 * g[0] + 215 * math.exp(-((x + 150) / 260) ** 2) * (.25 + .75 * g[0]) - 14 * math.sin(x / 170 + g[3])
        u = (g[1] + t * .16 * (.8 + .4 * g[2])) % 1.1; q = np.linspace(max(0, u - .035), u, 7); L.append(([at(v) for v in q], [(.35 + .6 * j / 6) for j in range(6)], 3.2 + 2.5 * g[4]))
    k = streaks(p, L, a); h = soft(k[..., 0], 5)[..., None] * .8; p *= 1 - h; p += h * A(120, 170, 250); p *= 1 - k; p += k * A(22, 84, 214)
SB = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]; SC = [(66, 52, 140), (62, 72, 172), (58, 96, 196), (58, 124, 208), (68, 152, 212), (88, 178, 208), (118, 198, 196), (158, 212, 178), (202, 220, 156), (238, 214, 134), (246, 192, 112), (246, 166, 96), (242, 140, 86), (236, 118, 80)]
@lru_cache(None)
def coastdist(n): from scipy.ndimage import distance_transform_edt as D; return D(flat()[n + "_land"] < 128).astype(f)
def calif(n):
    """California's own border, for the flat map."""
    m = np.zeros((PH2, PW), np.uint8)
    for p in shape("ca"): x, y = geo(n, p[:, 0], p[:, 1]); cv2.polylines(m, [np.round(np.stack([x, y], 1) * 16).astype(np.int32)], False, 255, 2, cv2.LINE_AA, 4)
    return m.astype(f)[..., None] / 255 * .8
CAL = lru_cache(None)(calif)
def seamap(n, t, u):
    """The August sea in one-degree bands. u 0: warm everywhere; 1: as it really is, with the cold strip by the coast."""
    d = flat(); v = d[n + "_sst"]; w = np.maximum(v, 20.5 if n == "pc" else 18.5); k = np.clip(u * 1.6 - coastdist(n) / 700, 0, 1); k = k * k * (3 - 2 * k); im = soft(bands(w + (v - w) * k, SB, SC)); land = d[n + "_land"][..., None] / 255; im = im * (1 - land) + A(244, 238, 222) * land; l = d[n + "_line"][..., None] / 255; l = np.maximum(l, CAL(n)) if n == "cc" else l; return im * (1 - l * .95) + A(28, 26, 60) * l * .95
@lru_cache(None)
def tracks(n):
    """Paths along the real average August wind, over the sea."""
    d = flat(); U, V = d[n + "_u"], d[n + "_v"]; o = []
    for g in seeds():
        x, y = g[0] * PW, g[1] * PH2 * 1.5 - PH2 * .45; q = [(x, y)]
        for _ in range(46): i, j = int(np.clip(y, 0, PH2 - 1)), int(np.clip(x, 0, PW - 1)); s = math.hypot(U[i, j], V[i, j]) + .5; x += U[i, j] / s * 7; y -= V[i, j] / s * 7; q.append((x, y))
        o.append(q)
    return o
def silk(p, n, t, a):
    if a <= .01: return
    L = []
    for g, q in zip(seeds(), tracks(n)):
        u = (g[2] + t * .42 * (.8 + .4 * g[3])) % 1 * 60; al = [max(0., 1 - abs((u - j) / 9 - .5) * 2) * .95 for j in range(46)]; L.append((q, al, 1.6 + 1.8 * g[4]))
    k = streaks(p, L, a); land = flat()[n + "_land"][..., None] / 255; k = k * (1 - .75 * land); s = soft(k[..., 0], 3)[..., None] * .5; p *= 1 - s; p += s * A(30, 40, 90); p *= 1 - k; p += k * A(255, 255, 255)
def push(p, n, t, a):
    """Warm water sliding away from the shore."""
    if a <= .01: return
    for i in range(4):
        la = (38.0, 39.2, 40.4, 41.5)[i] if n == "pc" else (35.9, 37.2, 38.6, 40.0)[i]; row = int(np.clip(geo(n, la, 0)[1], 0, PH2 - 1)); c = np.flatnonzero(flat()[n + "_land"][row] > 128)[0]; u = (t * .55 + i * .23) % 1; x = c - 26 - 150 * u; k = a * math.sin(math.pi * u); col = A(255, 120, 70); lay = np.zeros((PH2, PW), np.uint8); q = lambda a_, b_: (int(a_ * 16), int(b_ * 16)); cv2.arrowedLine(lay, q(x, row), q(x - 88, row + 10), 255, 9, cv2.LINE_AA, 4, .34); m = lay.astype(f)[..., None] / 255 * k; h = soft(m[..., 0], 4)[..., None] * .7; p *= 1 - h; p += h * A(60, 20, 30); p *= 1 - m; p += m * col
def rainbars(n, t, t0, ju):
    y = np.linspace(0, 1, PH2, dtype=f)[:, None, None]; p = (A(34, 48, 108) * (1 - y) + A(62, 70, 134) * y) * np.ones((1, PW, 1), f); v = RAIN[n]; base = 392
    for i, r in enumerate(v):
        x = 74 + i * 81; h = r / 125 * 285 * ez(t, t0 + .05 * i, t0 + .5 + .05 * i); hot = i == 6; k = ez(t, ju, ju + .25) if hot else 0; c = A(112, 184, 255) * (1 - k) + A(*GOLD) * k; x0, x1 = x - 27, x + 27; y0 = base - max(h, 3); iy = int(y0); p[iy:base, x0:x1] = c * (.86 + .14 * np.linspace(1, 0, base - iy, dtype=f)[:, None, None]); ptext(p, (x, 422), "JFMAMJJASOND"[i], 34, GOLD if hot else PAPER, 1, sh=.5)
    return p
CL, HI, WN, CO = M["match"] - .2, M["high"] - .2, M["wind"] - .15, word("cold", M["wind"]) - .1
def weather(t):
    im = back().copy(); ju = word("july") - .15
    def rain():
        z = im.copy()
        for i, (n, tag) in enumerate((("Lisbon", "Lisbon"), ("SF", "San Francisco"))): p = rainbars(n, t, word("wet") - .35, ju); k = ez(t, ju + .05, ju + .3); ptext(p, (74 + 6 * 81, 318), "3 mm" if i == 0 else "0.3 mm", 42, GOLD, k); ptext(p, (74 + 6 * 81, 356), "0.1 inches" if i == 0 else "0.01 inches", 27, GOLD, k); panel(z, p, i, PAPER, tag); text(z, (1024, PY[i] + 48), "Rain each month", 32, COLD, 1, "r", sh=.6)
        title(z, (("Even the weather", PAPER), ("matches.", GOLD)), win(t, CL + .1, word("wet") - .1, .25, .15), 270, 108, 112); title(z, (("Wet winters.", COLD),), win(t, word("wet") - .1, HI, .2, .2), 246, 104); title(z, (("Dry summers.", GOLD),), win(t, word("hardly") - .1, HI, .2, .2), 356, 104); return z
    def pres():
        z = im.copy(); st = word("steers") - .4
        for i, (n, tag) in enumerate((("pw", "Portugal"), ("cw", "California"))):
            p = msl(n).copy(); rainflow(p, n, t, ez(t, HI + .5, HI + 1.1)); x, y, v = high(n); k = ez(t, HI + .35, HI + .7); ptext(p, (x, y - 10), "H", int(120 + 5 * math.sin(t * 3)), (196, 44, 40), k, T, sh=.0); ptext(p, (x, y + 62), "High pressure", 34, (150, 30, 34), k, sh=0.)
            q = geo(n, *(LIS if i == 0 else SF)); zz = np.zeros((H, W, 3), f); zz[:PH2, :PW] = p; dot(zz, *q, 9, GOLD if i == 0 else (120, 170, 255), 1); text(zz, (q[0] + (-22 if i == 0 else 22), q[1] + (34 if i == 0 else 30)), "Lisbon" if i == 0 else "San Francisco", 32, PAPER, 1, "r" if i == 0 else "l", sh=1.); p = zz[:PH2, :PW]; panel(z, p, i, PAPER, None)
        title(z, (("Summer high pressure", PAPER),), ez(t, HI + .1, HI + .35), 246, 104); title(z, (("steers the rain away.", GOLD),), ez(t, st, st + .25), 356, 104); text(z, (W / 2, 910 + 10), "Average pressure in August", 27, PAPER, 1, sh=.6) if False else None; return z
    def upw():
        z = im.copy(); pu = word("pushing") - .1; u = ez(t, CO - .3, CO + 1.5)
        for i, (n, tag) in enumerate((("pc", "Portugal"), ("cc", "California"))):
            p = seamap(n, t, u); push(p, n, t, win(t, pu, CO + .9, .3, .5)); silk(p, n, t, ez(t, WN, WN + .5)); q = geo(n, *(LIS if i == 0 else SF)); zz = np.zeros((H, W, 3), f); zz[:PH2, :PW] = p; dot(zz, *q, 10, (255, 170, 60), 1); text(zz, (q[0] + 26, q[1] + 4), "Lisbon" if i == 0 else "San Francisco", 36, PAPER, 1, "l", sh=1.); p = zz[:PH2, :PW]; panel(z, p, i, PAPER, tag)
            c = ez(t, CO + .7, CO + 1.1); text(z, (190 + 130, PY[i] + 400), "Cold water rises", 38, (214, 236, 255), 0, sh=1.)
        title(z, (("A wind down the coast", PAPER),), win(t, WN + .1, pu, .2, .15), 320, 108); title(z, (("Warm water out.", ORANGE),), win(t, pu, CUTS[3], .2, .15), 246, 108); title(z, (("Cold water up.", COLD),), win(t, CO, CUTS[3], .2, .15), 358, 108); return z
    if t < HI + .3: return mixf(rain, pres, ez(t, HI, HI + .25))
    return mixf(pres, upw, ez(t, WN, WN + .25))
# ---------- the beach, the fog, and Karl
def beach(t):
    a = word("and", M["beach"]) - .1; b = CUTS[4]; so = M["beach"]
    def one(): u = t - CUTS[3]; im = full("beach", 2700 + 25 * u, 1100, 1225 - 12 * u, (.35, .5)); title(im, (("Beautiful beaches.", PAPER),), ez(t, word("beautiful") - .1, word("beautiful") + .2), 320, 124); text(im, (W / 2, 420), "Guincho, near Lisbon", 40, PAPER, ez(t, word("beautiful") + .1, word("beautiful") + .4), sh=1.); return im
    def two(): u = t - a; im = full("suits", 1700, 1100, 1225 - 34 * u, (.62, .55)); title(im, (("And a lot of", PAPER), ("wetsuits.", GOLD)), ez(t, a, a + .2), 290, 124, 136); return im
    return one() if t < a else two()
def karl(t):
    c0 = CUTS[4]; fl = word("cold", word("colder") + .3) - .15; pa, re, ka = M["part"] - .15, M["rev"] - .15, M["karl"] - .15; K = M["karl_end"] - .42; N = M["insta"]
    def sea():
        im = back().copy()
        for i, (n, tag, c, fh) in enumerate((("pc", "Lisbon", "19\u00b0C", "66\u00b0F"), ("cc", "San Francisco", "14\u00b0C", "58\u00b0F"))):
            p = seamap(n, t, 1.); silk(p, n, t, .55); q = geo(n, *(LIS if i == 0 else SF)); zz = np.zeros((H, W, 3), f); zz[:PH2, :PW] = p; dot(zz, *q, 10, (255, 170, 60), 1); text(zz, (q[0] + 26, q[1] + 4), tag, 36, PAPER, 1, "l", sh=1.); text(zz, (235, 215), c, 128, PAPER, 1, face=T, sh=1.); text(zz, (235, 312), fh, 54, PAPER, 1, sh=1.); panel(im, zz[:PH2, :PW], i, PAPER, None)
        title(im, (("The sea in August", PAPER),), ez(t, c0 + .1, c0 + .3), 262, 108); k = word("colder") - .1; title(im, (("Colder still.", COLD),), ez(t, k, k + .2), 376, 108); return im
    def pour(): u = t - fl; im = full("fog2", 1330 + 26 * u, 1100, 1235 - 14 * u, (.35, .45)); fog(im, t, .62 * ez(t, fl, fl + 2.), 1330, 420); title(im, (("Summer fog.", PAPER),), ez(t, fl + .1, fl + .4), 320, 130); return im
    def part(): u = t - pa; im = full("bridge", 1190, 960, 1040 - 10 * u, (.5, .5)); title(im, (("Where they", PAPER), ("part company.", GOLD)), win(t, pa + .1, re, .25, .2), 290, 116); k = word("revolution") - .25; title(im, (("Ponte", PAPER), ("25 de Abril", GOLD)), ez(t, re + .15, re + .5), 270, 146, 142); text(im, (W / 2, 536), "Named after a revolution", 42, PAPER, ez(t, k, k + .3), sh=1.); return im
    def fogk():
        u = t - ka; im = full("karl", 1900 + 14 * u, 1100, 1235 - 9 * u, (.15, .45)); fog(im, t, .50, 1150, 620, (206, 214, 228)); k = ez(t, K, K + .7); title(im, (("Karl", PAPER),), k, 430, 330); text(im, (W / 2, 640), "@karlthefog", 50, PAPER, ez(t, N + .1, N + .4), sh=1.); return im
    if t < pa: return mixf(sea, pour, ez(t, fl, fl + .3))
    if t < ka: return mixf(pour, part, ez(t, pa, pa + .3))
    return mixf(part, fogk, ez(t, ka, ka + .35))
def bye(t):
    c0 = CUTS[5]; ci, br, on = word("two", M["bye"]) - .1, word("two", word("cities")) - .1, word("one", M["bye"]) - .1; z = .40 - .02 * ez(t, c0, END); cy = 960; cn = G.Cam(39.4, -9.4, z, 42, cy); a = earth(t, cn); portugal(a, cn, 0., 1., .62); cs = G.Cam(39.4, -122.7, z, 42, cy); b = earth(t, cs); paint(b, cs, "ca", BLUE, .42); line(b, cs, shape("ca"), IC, 1)
    im = np.empty_like(a); im[:, :W // 2] = a[:, 270:810]; im[:, W // 2:] = b[:, 270:810]; bar(im); x, y, _ = cn.project(*LIS); pin(im, (x - 270, y), "Lisbon", "r", GOLD, 1, -34, 42); x, y, _ = cs.project(*SF); dot(im, x + 270, y, 11, COLD, 1); text(im, (x + 238, y - 24), "San", 42, COLD, 1, "r", sh=1.); text(im, (x + 238, y + 24), "Francisco", 42, COLD, 1, "r", sh=1.)
    fog(im, t, .80 * ez(t, on, on + 1.0) + .2 * ez(t, M["day"] - .5, M["day"] + .3), 1020, 380 + 700 * ez(t, M["day"] - .6, M["day"] + .5), (222, 227, 238)); scrim(im, 330, 270, .60)
    title(im, (("Two cities.", PAPER),), win(t, ci, M["day"], .2, .3), 262, 112); title(im, (("Two red bridges.", ORANGE),), win(t, br, M["day"], .2, .3), 382, 112); title(im, (("One Karl.", COLD),), win(t, on, M["day"], .2, .3), 502, 112); title(im, (("And that revolution?", GOLD),), ez(t, M["day"], M["day"] + .3), 360, 108); return im
def bar(im): im *= 1 - np.exp(-((np.arange(W, dtype=f) - W / 2) / 5) ** 2)[None, :, None] * .9
CUTS = [C_NO, M["bridge"] - .2, CL, M["beach"] - .15, M["fog"] - .15, M["bye"] - .18]; END = word("this", M["day"]) + .1
SCENES = [hook, travel, bridges, weather, beach, karl, bye]
def scene(t):
    i = sum(t >= c for c in CUTS); b = .22
    if i and t < CUTS[i - 1] + b: k = ez(t, CUTS[i - 1], CUTS[i - 1] + b); return SCENES[i - 1](t) * (1 - k) + SCENES[i](t) * k
    return SCENES[i](t)
def cover(): im = full("bridge", 1215, 960, 1010); text(im, (W / 2, 360), "This isn't", 150, PAPER, 1, face=T, sh=1.); text(im, (W / 2, 520), "San Francisco", 150, GOLD, 1, face=T, sh=1.); brand(im); return np.clip(im, 0, 255).astype(np.uint8)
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
