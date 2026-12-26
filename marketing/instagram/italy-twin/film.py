"""film.py: "Italy has a twin. And it's upside down." New Zealand turns over the equator, slides round the world and lands on Italy.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); SL = -161.5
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
        if len(cur) == 3 and w == "Stromboli" or re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") and w != "those," or len(cur) >= 4 and w.lower() not in ("for", "as", "a", "the", "from", "an", "in", "of", "to", "and", "half", "behind", "than", "three", "one", "those,") and left(b) >= 3 and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(0, word("flip") - .1)]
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
def shape(k): a = np.load(f'{HERE}/data/lines.npz')[k].astype(float); b = np.flatnonzero(np.isnan(a[:, 0])); return [p[~np.isnan(p[:, 0])] for p in np.split(a, b) if (~np.isnan(p[:, 0])).sum() > (4 if k in ('it', 'nz') else 1)]
@lru_cache(None)
def outline():
    return shape('nz')
def projv(cam, la, lo, up):
    a, b = np.radians(la), np.radians(lo); p = np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], 1) * (1 + up)[:, None]; q = p - cam.c; z = q @ cam.F; r2 = (p * p).sum(1); d = -q; d /= np.linalg.norm(d, axis=1)[:, None]; b0 = (p * d).sum(1); s = b0 * b0 - r2 + 1; hid = (b0 < 0) & (s > 0) if up.max() > 1e-6 else ((cam.c - p) * p).sum(1) < .015
    return W / 2 + cam.f * (q @ cam.R) / z, cam.cy - cam.f * (q @ cam.U) / z, ~hid
def turn(la, th): return la * math.cos(th), np.abs(np.radians(la)) * math.sin(th) * .42      # a page turning about the equator
def continent(im, cam, th, s, a=1., fill=.16):
    """New Zealand's glowing outline, th from 0 (at home) to pi (flipped), s degrees east."""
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
# ---------- places and moves
IT = {"Rome": (41.90, 12.50), "Milan": (45.464, 9.19), "Dolomites": (46.60, 11.72), "Etna": (37.75, 14.99), "Stromboli": (38.79, 15.21)}
NZ = {"Wellington": (-41.29, 174.78), "Dunedin": (-45.874, 170.503), "Aoraki": (-43.59, 170.14), "Rotorua": (-38.14, 176.25)}
def at(n): return IT[n] if n in IT else (-NZ[n][0], NZ[n][1] + SL)
CUTS = [word("flip") - .3, M["milan"] - .2, M["ask"] - .2, M["love"] - .2, M["family"] - .2]; UPS, UPE = M["guess_end"] - .1, M["flip"] + .1; END = M["nobody"] + .3
FLIP, OVER, GO, LAND = word("flip") + .05, word("equator") + .5, word("slide") - .05, word("lands") - .02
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
NZT = lambda la, lo: (-la, lo + SL); WG = (255, 168, 78); NC = (255, 234, 184); IC = (206, 226, 255)
# ---------- photographs
@lru_cache(None)
def photo(n): return cv2.imread(f"{HERE}/data/{n}.jpg")[..., ::-1].astype(f)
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
    x, y = xy; dot(im, x, y, 11, col, a); text(im, (x + (28 if side == "l" else -28), y + dy), name, size, col, a, side, sh=1.)
# ---------- the twins, side by side
PLA, PLO = 41.75, 12.4; NEW = word("new") - .08
def bar(im): im *= 1 - np.exp(-((np.arange(W, dtype=f) - W / 2) / 5) ** 2)[None, :, None] * .9
def ghost(im, cn, u, a):
    """Italy's outline lifts off and slides across to lie on its twin."""
    if a <= .01: return
    g = np.zeros_like(im); line(g, cn, shape("it"), IC, 1, 4); g = cv2.warpAffine(g, np.float32([[1, 0, -270 + 540 * u], [0, 1, 0]]), (W, H)); k = np.clip(g.max(2, keepdims=True) / 255, 0, 1) * a; im *= 1 - k * .75; im += g * a
def twins(t):
    z = .505 - .05 * ez(t, 0, CUTS[0] + .4) - .008 * math.sin(t); cy = 1050; cn = G.Cam(PLA, PLO, z, 42, cy); a = earth(t, cn); line(a, cn, shape("it"), IC, 1); th = math.pi * glide(t, UPS, UPE); s = -math.cos(th); s = s if abs(s) > .012 else .012
    cs = G.Cam(-PLA, PLO - SL, z, 42, H - cy if s < 0 else cy); b = earth(t, cs); line(b, cs, shape("nz"), NC, 1, glow=WG)
    X = np.float32([[1, 0, 0], [0, s, cn.cy - cs.cy * s]]); b = cv2.warpAffine(b, X, (W, H), flags=cv2.INTER_LINEAR if abs(s) > .5 else cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 15, 36)); b *= 1 - .45 * math.sin(th) ** 2
    im = np.empty_like(a); im[:, :W // 2] = a[:, 270:810]; im[:, W // 2:] = b[:, 270:810]; bar(im); scrim(im, 330, 270, .62); v = 1 - ez(abs(math.sin(th)), .0, .35)
    x, y, _ = cn.project(*IT["Rome"]); dot(im, x - 270, y, 9, COLD, 1); text(im, (x - 292, y + 6), "Rome", 40, COLD, 1, "r", sh=1.); x, y, _ = cs.project(*NZ["Wellington"]); x += 270; y = cn.cy + (y - cs.cy) * s; nz = ez(t, NEW, NEW + .25); dot(im, x, y, 9, GOLD, v * nz); text(im, (x - 20, y + 40), "Wellington", 40, GOLD, v * nz, "r", sh=1.)
    text(im, (270, 1490), "Italy", 66, COLD, 1, face="Gloock-Regular", sh=1.); k = nz; text(im, (810, 1490), "Its twin", 66, GOLD, 1 - k, face="Gloock-Regular", sh=1.); text(im, (810, 1490), "New Zealand", 66, GOLD, k, face="Gloock-Regular", sh=1.)
    ghost(im, cn, glide(t, M["hook"] + .75, word("and") - .05), win(t, M["hook"] + .7, M["guess_end"], .25, .4) * .95)
    q = 1 + .10 * math.sin(t * 5.2) * ez(t, .1, .6) + .35 * win(t, M["guess"], M["flip"], .3, .3); text(im, (912, 800), "?", int(round(210 * q)), GOLD, 1 - ez(t, UPS + .3, UPS + .7), face="Gloock-Regular", sh=1.)
    k = 1 - ez(t, M["guess"] - .12, M["guess"] + .06); text(im, (W / 2, 290), "Italy", 190, COLD, k, face="Gloock-Regular", sh=1.); text(im, (W / 2, 430), "has a twin.", 112, PAPER, k, face="Gloock-Regular", sh=1.); text(im, (W / 2, 538), "It's upside down.", 76, GOLD, k, face="Gloock-Regular", sh=1.)
    title(im, (("Can you guess", PAPER), ("where it is?", GOLD)), win(t, M["guess"], NEW, .2, .15), 300, 124, 128); title(im, (("New Zealand.", GOLD),), ez(t, NEW, NEW + .2), 340, 150); return im
# ---------- over the equator and round the world
def flip(t):
    th = math.pi * glide(t, FLIP, OVER); s = SL * glide(t, GO, LAND); c0 = CUTS[0]; q = lambda *k: hold(k, t)[0]
    la = -math.cos(th) * 34 if t < GO else q((GO, 34), (LAND, 38), (M["rome"] + .3, 41.6), (M["rome_end"] + .6, 41.6)); z = q((c0, 1.33), (FLIP, 1.35), (OVER, 1.30), (GO + .3, 1.22), (LAND, .95), (M["rome"] + .2, .30), (CUTS[1] + .2, .262)); lo = 173 + s - q((c0, 0), (LAND, 0), (M["rome"] + .2, -1.4), (99, -1.4)); cy = 1130; cam = G.Cam(la, lo, z, 42, cy); im = earth(t, cam)
    strokes(im, [(p, [.95] * len(p), 2.4, (196, 204, 255)) for p in seg(cam, 0, lo - 85, lo + 85, 200)], 5, win(t, c0 + .1, LAND, .4, .6) * .85); line(im, cam, shape("it"), IC, ez(t, LAND - .7, LAND)); continent(im, cam, th, s); scrim(im, 330, 270, .60)
    r = M["rome"]; title(im, (("Flip New Zealand", GOLD), ("over the equator.", PAPER)), win(t, c0 + .1, GO + .1, .3), 290); title(im, (("Slide it", PAPER), ("round the world.", COLD)), win(t, GO + .05, word("wellington") + .05, .3), 290); title(im, (("Wellington lands...", GOLD),), win(t, word("wellington"), r + .02, .3, .15), 320); title(im, (("...just down the", PAPER), ("road from Rome.", COLD)), win(t, r - .05, M["odd"] - .02, .25, .2), 290); text(im, (W / 2, 500), "94 km (58 miles) apart", 40, PAPER, win(t, r + .35, M["odd"] - .02, .3, .2), sh=1.); title(im, (("And then", PAPER), ("it gets odd.", WARM)), ez(t, M["odd"], M["odd"] + .22), 300, 120, 122)
    a, b = NZ["Wellington"]; l2, up = turn(np.array([a]), th); x, y, v = projv(cam, l2, np.array([b + s]), up); x, y = float(x[0]), float(y[0]); k = win(t, c0 + .3, 99, .3) * v[0]; dot(im, x, y, 11, GOLD, k); u = ez(t, LAND, r); text(im, (x + 26, y + 26 * u), "Wellington", int(42 + 12 * u), GOLD, k, "l", sh=1.)
    if t > LAND - .3:
        g = t - LAND; k = ez(t, LAND - .1, LAND + .3); X, Y_, _ = cam.project(*IT["Rome"]); strokes(im, [([(X, Y_), (x, y)], [ez(t, r + .2, r + .5)], 4, PAPER)], 4); pin(im, (X, Y_), "Rome", "r", COLD, k, 0, int(42 + 12 * u)); dot(im, x, y, 11, GOLD, 1)
        if 0 < g < 1.2: R = 40 + 420 * g ** .6; yy, xx = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(xx - x, yy - y) - R) / (24 + 50 * g)) ** 2) * 80 * (1 - ez(g, 0, 1.15)))[..., None] * A(1, .80, .56)
    return im
# ---------- the pairs, pinned to the map
def stink(t, a):
    """Wavy green vapour over the Rotorua picture."""
    def go(p):
        if a <= .01: return p
        h, w = p.shape[:2]; lay = np.zeros((h, w), f)
        for i in range(5):
            ys = np.linspace(.70 * h, .10 * h, 60); xs = w * (.20 + .15 * i) + 17 * np.sin(ys / 27 - t * 4.2 + i * 1.7); u = (np.linspace(0, 1, 60) * 1.4 - (t * .5 + i * .21) % 1) ; al = np.exp(-(((np.linspace(0, 1, 60) - (t * .45 + i * .23) % 1) + .5) % 1 - .5) ** 2 / .03)
            for j in range(59): cv2.line(lay, (int(xs[j] * 8), int(ys[j] * 8)), (int(xs[j + 1] * 8), int(ys[j + 1] * 8)), float(al[j]), 9, cv2.LINE_AA, 3)
        g = cv2.GaussianBlur(lay, (0, 0), 2.2)[..., None] * a * .8; b = cv2.GaussianBlur(lay, (0, 0), 14)[..., None] * a * .7; return p * (1 - g) * (1 - b * .3) + A(214, 226, 92) * g + A(150, 170, 30) * b * .5
    return go
@lru_cache(None)
def qsrc():
    y, x = np.mgrid[:CHH, :CW].astype(f); d = np.hypot((x - CW / 2) / CW, (y - CHH / 2) / CHH)[..., None]; p = A(150, 104, 122) * (1 - d) + A(70, 52, 104) * d; z = np.zeros((H, W, 3), f); z[:CHH, :CW] = p; text(z, (CW / 2, CHH / 2), "?", 300, GOLD, 1, face="Gloock-Regular", sh=.5); return z[:CHH, :CW]
def qcard(im, cx, cy, a):
    """The empty frame: what goes here?"""
    if a <= .01: return
    top, lft = cy - CHH // 2, cx - CW // 2; e = round_mask(CW + 8, CHH + 8, 30)[..., None] * a; r = im[top - 4:top + CHH + 4, lft - 4:lft + CW + 4]; r *= 1 - e; r += e * A(*GOLD); k = round_mask(CW, CHH)[..., None] * a; r = im[top:top + CHH, lft:lft + CW]; r *= 1 - k; r += k * qsrc()
STOPS = [("milan", "Milan", "Dunedin", word("that's") - .1), ("alps", "Dolomites", "Aoraki", word("southern") - .1), ("etna", "Etna", "Rotorua", word("rotorua") - .12)]
def walk(t):
    k = []
    for (m, i, n, tc), z in zip(STOPS, (.255, .30, .265)): p, q = at(i), at(n); la, lo = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2; k += [(M[m] + {"milan": -.5, "alps": .35, "etna": .85}[m], la, lo, z), (M[m + "_end"] - (.50 if m == "alps" else .05), la + .08, lo, z - .014)]
    la, lo, z = hold(k, t); cam = G.Cam(la, lo, z, 42, 1215, 6); im = earth(t, cam); line(im, cam, shape("it"), IC, .85); continent(im, cam, math.pi, SL); scrim(im, 310, 250, .62)
    for i, (m, a_, b_, tc) in enumerate(STOPS):
        a0 = M[m] - .12; b0 = (M[STOPS[i + 1][0]] if i < 2 else CUTS[2] + .3) - .06; a, b = win(t, a0, b0, .3, .24), win(t, tc, b0, .3, .24)
        if a <= .01: continue
        P0, P1 = cam.project(*at(a_))[:2], cam.project(*at(b_))[:2]; u = (t - a0) / (b0 - a0); L, R = CX; qcard(im, L if i == 1 else R, CY, a * (1 - ez(t, tc + .12, tc + .3)))
        if i == 0:
            sw = ez(t, word("more") - .1, word("more") + .12); card(im, ("milan", 990, 800, 1400), L, CY, CW, CHH, COLD, "Italy", a, P0, u); card(im, ("penguin4", 980, 640, 1250), R, CY, CW, CHH, GOLD, "New Zealand", b, P1, u)
            if sw > 0: card(im, ("penguin2", 960, 880, 1500 - 420 * ez(t, word("more"), b0)), R, CY, CW, CHH, GOLD, "New Zealand", b * sw, P1, u)
            title(im, (("Milan", COLD),), a * (1 - ez(t, tc, tc + .25)), 290); title(im, (("48 km apart.", PAPER),), b * (1 - ez(t, word("fewer") - .1, word("fewer") + .15)), 290); title(im, (("Fewer catwalks.", PAPER),), b * ez(t, word("fewer") - .1, word("fewer") + .15), 270, 104); title(im, (("More penguins.", GOLD),), b * ez(t, word("more") - .1, word("more") + .15), 390, 104)
        if i == 1:
            g = tc; card(im, ("alps", 1000, 380, 800), R, CY, CW, CHH, COLD, "Italy", a, P0, u); card(im, ("cook", 1060, 690, 1300), L, CY, CW, CHH, GOLD, "New Zealand", b, P1, u); n = ez(t, g, g + .25)
            title(im, (("The Alps.", COLD),), a, 270, 112); title(im, (("The Southern Alps.", GOLD),), b * n, 392, 104); text(im, (W / 2, 392), "...", 90, GOLD, ez(t, word("new", M["alps"]) - .05, word("new", M["alps"]) + .15) * (1 - n), face="Gloock-Regular", sh=1.)
        if i == 2:
            g = word("smells"); card(im, ("etna", 640, 1330, 1240), L, CY, CW, CHH, COLD, "Italy", a, P0, u); card(im, ("rotorua", 780, 520, 1000), R, CY, CW, CHH, GOLD, "New Zealand", b, P1, u, stink(t, ez(t, g - .3, g + .3)))
            title(im, (("Etna", COLD),), a * (1 - ez(t, tc, tc + .25)), 290); title(im, (("48 km from Etna.", PAPER),), b * (1 - ez(t, g - .2, g + .05)), 290); title(im, (("\u201cSulphur City\u201d", GOLD),), b * ez(t, g - .2, g + .05), 280, 124); text(im, (W / 2, 392), "Rotorua's own nickname", 40, PAPER, b * ez(t, g + .1, g + .35), sh=1.)
        if abs(P0[0] - P1[0]) + abs(P0[1] - P1[1]) < 60: P0, P1 = (P0[0] - 6, P0[1]), (P1[0] + 6, P1[1])
        nm = {"Dolomites": "The Alps"}.get(a_, a_); s0, s1 = ("l", "r") if i == 1 else ("r", "l"); pin(im, P0, nm, s0, COLD, a * ez(P0[1], 995, 1045), -14 if i == 2 else 0); pin(im, P1, b_, s1, GOLD, b, 14 if i == 2 else 0)
    return im
# ---------- both halves of a split screen: Italy, and New Zealand mirrored to match
def half(t, south, la, lo, z, cy, more=None):
    c = G.Cam(la, lo, z, 42, cy)
    if south: d = G.Cam(-la, lo - SL, z, 42, H - cy); im = earth(t, d)[::-1].copy()
    else: im = earth(t, c)
    if more: more(im, c, south)
    line(im, c, shape("nz" if south else "it"), NC if south else IC, 1, 3, NZT if south else (lambda a, b: (a, b)), WG if south else (90, 150, 255)); return c, im
def split(a, b): im = np.empty_like(a); im[:, :W // 2] = a[:, 270:810]; im[:, W // 2:] = b[:, 270:810]; bar(im); return im
@lru_cache(None)
def height(r): return np.load(f"{HERE}/data/h_{r}.npz")["h"].astype(f)
def peaks(im, c, south, a):
    if a <= .01: return
    X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / c.f, (c.cy - np.arange(H) - .5) / c.f); _, p, _, _, _, _ = G.sphere(c, X, Y, 1.); la, lo = G.ll(p); r = "nz" if south else "it"; X0, _, _, Y1, Q = G.REG[r]
    if south: la, lo = -la, lo - SL
    h = cv2.remap(height(r), ((lo - X0) * Q - .5).astype(f), ((Y1 - la) * Q - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0); ln = (2600 if south else 3200) - (1900 if south else 2200) * a; m = G.S(h, ln, ln + 900).astype(f)[..., None] * a; g = cv2.GaussianBlur(m, (0, 0), 9)[..., None]; im *= 1 - m * .85; im += A(238, 244, 255) * m * .85 + g * A(120, 160, 255) * .35
VO = {0: [("Vesuvius", 40.82, 14.43), ("Stromboli", 38.79, 15.21), ("", 38.40, 14.96), ("Etna", 37.75, 14.99)], 1: [("Ruapehu", 39.28, 14.07), ("", 39.13, 14.14), ("", 38.81, 14.50), ("Rotorua", 38.14, 14.75)]}
def why(t):
    bo, sh_, rs = word("both") - .1, word("shape") - .12, word("rest") - .12; p0, mt, vo = word("two") - .15, word("mountains") - .15, word("volcanoes") - .2
    def more(im, c, south):
        peaks(im, c, south, ez(t, mt, mt + .8)); k = ez(t, p0, p0 + .5); hot = (255, 96, 60); pl = shape("pl_nz" if south else "pl_it"); pl = [NZT(p[:, 0], p[:, 1]) if south else (p[:, 0], p[:, 1]) for p in pl]
        L = []
        for a, b in pl: x, y, v = projv(c, a, b, np.zeros(len(a))); L.append((list(zip(x, y)), [.95] * len(x), 4 + 1.2 * math.sin(t * 5), hot))
        strokes(im, L, 9, k * (1 - .35 * ez(t, mt, mt + .5)))
        for i in range(9):                                     # the moving plate: Africa from the south, the Pacific from the east
            u = (t * .42 + i * .37) % 1; al = k * math.sin(math.pi * u) * (1 - .6 * ez(t, mt, mt + .5))
            la, lo, da, do = (33.4 + 3.2 * u - .3 * (i % 2), 8.6 + (i % 5) * 2.0, .55, -.15) if not south else (36.4 + (i % 5) * 2.0 + .4 * u, 19.6 - 3.0 * u, .12, -.75); q = [c.project(la - da + (do * .8), lo - do - da * .9), c.project(la, lo), c.project(la - da - do * .8, lo - do + da * .9)]; strokes(im, [([j[:2] for j in q], [1, 1], 6, (255, 190, 140))], 5, al)
        for j, (n, la, lo) in enumerate(VO[int(south)]):
            e = ez(t, vo + .07 * j, vo + .07 * j + .25); x, y, _ = c.project(la, lo); dot(im, x, y, 10 + 3 * math.sin(t * 7 + j), (255, 84, 40), e); text(im, (x + (24 if n == "Etna" else -92 if south else -24), y + (12 if n in ("Rotorua", "Etna") else -6)), n, 36, PAPER, e, "l" if n == "Etna" else "r", sh=1.)
    z = .60 - .02 * ez(t, CUTS[2], CUTS[3]); cc, a = half(t, 0, 40.6, 12.6, z, 1010, more); _, b = half(t, 1, 40.6, 12.6, z, 1010, more); im = split(a, b); ghost(im, cc, glide(t, sh_, sh_ + .75), win(t, sh_ - .1, rs + .1, .2, .35) * .95); scrim(im, 330, 250, .66); scrim(im, 1400, 130, .5)
    title(im, (("Is it all", PAPER), ("a coincidence?", GOLD)), win(t, M["ask"], sh_ + .05, .25, .18), 290, 120, 122); title(im, (("The shape?", PAPER), ("Yes.", COLD)), win(t, sh_ + .05, rs + .05, .2, .18), 290, 120, 122); title(im, (("The rest?", PAPER),), win(t, rs + .05, bo + .05, .2, .18), 290, 120); title(im, (("No.", WARM),), win(t, word("no", rs) - .08, bo + .05, .12, .18), 412, 120); title(im, (("Both sit where", PAPER), ("two plates collide.", WARM)), win(t, bo + .05, mt + .1, .2, .2), 280, 104); title(im, (("Hence the mountains.", COLD),), ez(t, mt + .1, mt + .35), 280, 104); title(im, (("And the volcanoes.", WARM),), ez(t, vo + .1, vo + .35), 394, 104)
    for x, n, c, s in ((270, "Italy", COLD, "Africa meets Europe"), (810, "New Zealand", GOLD, "Pacific meets Australia")): text(im, (x, 1318), n, 60, c, 1, face="Gloock-Regular", sh=1.); text(im, (x, 1386), s, 36, PAPER, ez(t, p0 + .3, p0 + .6), sh=1.)
    return im
# ---------- Stromboli to Wellington
def arc(a, b, n=160):
    p, q = G.vec(*a), G.vec(*b); w = math.acos(p @ q); u = np.linspace(0, 1, n)[:, None]; v = (np.sin((1 - u) * w) * p + np.sin(u * w) * q) / math.sin(w); return np.degrees(np.arcsin(v[:, 2])), np.degrees(np.arctan2(v[:, 1], v[:, 0]))
def strom(t):
    fr, go, wh, st, on = CUTS[3], word("left") - .1, word("and", M["strom"]) - .1, word("wellington", M["strom"]) - .1, word("on", M["strom"] + 3.5) - .22
    def voyage():
        la, lo = arc(IT["Stromboli"], NZ["Wellington"]); lo = np.unwrap(np.radians(lo)); lo = np.degrees(lo); u = glide(t, go, st + .15); i = u * (len(la) - 1); La, Lo = np.interp(i, range(len(la)), la), np.interp(i, range(len(la)), lo); z = .55 + .85 * math.sin(math.pi * u) ** .8 - .006 * (t - fr); cam = G.Cam(float(La), float(Lo), z, 42, 1060); im = earth(t, cam); scrim(im, 330, 250, .6); line(im, cam, shape("it"), IC, .9); line(im, cam, shape("nz"), NC, .9, glow=WG)
        n = int(i) + 1; x, y, v = projv(cam, np.r_[la[:n], La], np.r_[lo[:n], Lo], np.full(n + 1, .004)); strokes(im, [(list(zip(x, y)), list(v[1:] * .95), 5, (255, 226, 160))], 7); dot(im, float(x[-1]), float(y[-1]), 13, GOLD, 1)
        X, Y, v = cam.project(*IT["Stromboli"]); pin(im, (X, Y), "Stromboli", "l", COLD, v * (1 - ez(u, .1, .3))); X, Y, v = cam.project(*NZ["Wellington"]); pin(im, (X, Y), "Wellington", "r", GOLD, v * ez(t, st, st + .3))
        title(im, (("But here's the bit", PAPER), ("I love.", WARM)), win(t, fr + .1, M["strom"], .25, .2), 290, 112); title(im, (("The 1890s.", PAPER),), win(t, M["strom"], go + .1, .25, .2), 300); title(im, (("Families leave", PAPER), ("Stromboli...", COLD)), win(t, go + .1, word("far") + .05, .2, .2), 280, 108); title(im, (("...for the far side", PAPER), ("of the world.", GOLD)), win(t, word("far"), wh + .05, .2, .2), 280, 108); title(im, (("And where did", PAPER), ("they settle?", GOLD)), win(t, wh + .05, st + .05, .2, .15), 280, 112); title(im, (("18,000 km away.", GOLD),), ez(t, st + .1, st + .35), 320, 108); return im
    def door():
        a, b = at("Stromboli"), at("Wellington"); cam = G.Cam((a[0] + b[0]) / 2 + .1, (a[1] + b[1]) / 2, .29 - .016 * ez(t, on, CUTS[4] + .2), 42, 1215, 6); im = earth(t, cam); line(im, cam, shape("it"), IC, .85); continent(im, cam, math.pi, SL); scrim(im, 310, 250, .62); P0, P1 = cam.project(*a)[:2], cam.project(*b)[:2]; k = ez(t, on + .1, on + .4); u = (t - on) / 2.4
        nx = word("practically") - .1; e = ez(t, nx, nx + .4); strokes(im, [([P0, (P0[0] + (P1[0] - P0[0]) * e, P0[1] + (P1[1] - P0[1]) * e)], [1], 6, PAPER)], 6)
        card(im, ("stromboli", 900, 540, 1050), CX[1], CY, CW, CHH, COLD, "Italy", k, P0, u); card(im, ("welly", 950, 560, 1250), CX[0], CY, CW, CHH, GOLD, "New Zealand", k, P1, u); pin(im, P0, "Stromboli", "l", COLD, k); pin(im, P1, "Wellington", "r", GOLD, k); title(im, (("On this map:", PAPER),), k, 270, 100); title(im, (("323 km.", GOLD),), e, 390, 124); return im
    k = ez(t, on, on + .18); return voyage() if k <= 0 else door() if k >= 1 else voyage() * (1 - k) + door() * k
# ---------- the falling out
@lru_cache(None)
def slice_(s):
    """One slice of salami: (colour, alpha), 300 px across."""
    r = np.random.default_rng(s); n = 300; Y, X = np.mgrid[:n, :n].astype(f); d = np.hypot(X - 150, Y - 150); th = np.arctan2(Y - 150, X - 150); R = 138 + 3 * np.sin(3 * th + s) + 2 * np.sin(7 * th + 2 * s); al = np.clip(R - d, 0, 1)
    fat = np.zeros((n, n), f)
    for _ in range(330): x, y = r.uniform(10, 290, 2); q = r.uniform(1.5, 8) * r.uniform(.5, 1); cv2.ellipse(fat, (int(x * 8), int(y * 8)), (int(q * 8), int(q * r.uniform(.45, 1) * 8)), r.uniform(0, 180), 0, 360, float(r.uniform(.6, 1)), -1, cv2.LINE_AA, 3)
    fat = cv2.GaussianBlur(fat, (0, 0), 1.1); no = cv2.GaussianBlur(r.standard_normal((n, n)).astype(f), (0, 0), 2.2); no /= no.std(); c = A(158, 44, 42) * (1 + .10 * no[..., None]); c = c * (1 - fat[..., None] * .82) + A(236, 190, 172) * fat[..., None] * .82; rim = np.clip((d - R + 9) / 6, 0, 1)[..., None]; c = c * (1 - rim * .7) + A(110, 34, 30) * rim * .7; sh = np.exp(-(((X - 105) / 80) ** 2 + ((Y - 95) / 46) ** 2))[..., None]; return c * .98 + sh * 34, al
SAL = [(.27, .48, 7, 13), (.51, .33, 8, -20), (.72, .47, 9, 31), (.47, .60, 11, -9), (.67, .68, 12, 22), (.33, .72, 13, -33)]
def lay_salami(im, t, x0, y0, k, t0):
    """Slices drop on to the pavlova one after another."""
    for i, (u, v, s, ro) in enumerate(SAL):
        g = t - (t0 + .13 * i)
        if g < 0: continue
        e = min(1, g / .16); lift = (1 - e * e) * 420; sq = 1 - .10 * math.sin(min(1, max(0, g - .16) / .2) * math.pi); c, al = slice_(s); z = k * 1.02 * (1 + .25 * (1 - e)); cx, cy = x0 + u * 1080 * k, y0 + v * 760 * k; a = math.radians(ro); R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * z; R[1] *= .72 * sq; X = np.hstack([R, [[cx - R[0] @ [150, 150]], [cy - lift - R[1] @ [150, 150]]]]).astype(f)
        m = cv2.warpAffine(al, X, (W, H), flags=cv2.INTER_AREA); X2 = X.copy(); X2[1, 2] += lift + 12; X2[0, 2] += 8 + lift * .1; sh = cv2.GaussianBlur(cv2.warpAffine(al, X2, (W, H)), (0, 0), 7 + lift * .05); im *= 1 - sh[..., None] * .5; p = cv2.warpAffine(c, X, (W, H), flags=cv2.INTER_AREA); im *= 1 - m[..., None]; im += p * m[..., None]
@lru_cache(None)
def stamp_():
    ft = font("Inter-Bold", 150); s = "VENDETTA"; w = int(ft.getlength(s)) + 120; m = Image.new("L", (w, 260), 0); d = ImageDraw.Draw(m); d.rounded_rectangle((10, 10, w - 11, 249), 24, outline=255, width=13); d.text((w / 2, 132), s, font=ft, fill=255, anchor="mm"); a = np.asarray(m).astype(f) / 255; r = np.random.default_rng(4); n = cv2.GaussianBlur(r.standard_normal(a.shape).astype(f), (0, 0), 1.8); n /= n.std(); return a * np.clip(1.25 - np.clip(n - .9, 0, 1) * 1.2, .25, 1)
def stamp(im, t, t0, cx, cy):
    g = t - t0
    if g < 0: return
    m = stamp_(); z = .98 * (1 + 1.6 * (1 - min(1, g / .11)) ** 2); a = math.radians(-9); R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * z; h, w = m.shape; X = np.hstack([R, [[cx - R[0] @ [w / 2, h / 2]], [cy - R[1] @ [w / 2, h / 2]]]]).astype(f); m = np.clip(cv2.warpAffine(m, X, (W, H), flags=cv2.INTER_LINEAR), 0, 1); b = np.zeros((h, w), f); b[8:h - 8, 8:w - 8] = round_mask(w - 16, h - 16, 24); b = np.clip(cv2.warpAffine(b, X, (W, H)), 0, 1) * min(1, g / .06); o = cv2.GaussianBlur(np.roll(b, 14, 0), (0, 0), 16)[..., None]; im *= 1 - o * .6; im *= 1 - b[..., None] * .95; im += A(250, 240, 222) * b[..., None] * .95; m = (m * min(1, g / .06))[..., None]; im *= 1 - m; im += m * A(206, 22, 30)
def plate_(n, cx, cy, w, tone, y=1015):
    """The whole dish across the screen, melting into its own table above and below."""
    h0 = photo(n).shape[0]; k = W / w; im = pic(n, cx, cy + (H / 2 - y) / k, w, W, H).copy(); sy = (np.arange(H) - y) / k + cy; m = np.clip(np.minimum(sy, h0 - sy) / 110, 0, 1).astype(f); m = (m * m * (3 - 2 * m))[:, None, None]; return im * m + A(*tone) * (1 - m), lambda x, yy: ((x - cx) * k + W / 2, (yy - cy) * k + y), k
def pizza(t):
    a0, y0, v0, s0 = CUTS[4], M["pizza"] - .2, word("declared") - .1, word("and", word("vendetta")) - .12; vd = word("vendetta") - .05
    if t < y0 + .16:
        g = ez(t, word("fight") - .05, word("fight") + .55); hop = abs(math.sin(min(1, max(0, (t - word("fight")) / .6)) * math.pi * 2)); cam = G.Cam(41.8, 12.2 - 3 * g, .52 + .12 * g, 42, 1010); im = earth(t, cam); line(im, cam, shape("it"), IC); continent(im, cam, math.pi, SL - 11.5 * g + .25 * math.sin(t * 34) * math.sin(math.pi * g)); scrim(im, 330, 250, .62); e_ = word("and", M["family"]); title(im, (("So they're", PAPER), ("family.", GOLD)), win(t, a0 + .1, e_, .25, .2), 290, 120, 122); title(im, (("And like any", PAPER), ("family...", GOLD)), win(t, e_, word("they", e_) - .02, .2, .15), 290, 120, 122); title(im, (("...they fight", PAPER), ("about food.", WARM)), ez(t, word("they", e_) - .02, word("they", e_) + .2), 290, 120, 122); x, y, _ = cam.project(42.6, 13.0); text(im, (x + 90, y - 190), "Italy", 56, COLD, 1, face="Gloock-Regular", sh=1.); x, y, _ = cam.project(42.0, 11.9 - 11.5 * g); text(im, (max(x, 200), y + 40), "New Zealand", 50, GOLD, g, face="Gloock-Regular", sh=1.)
        if t <= y0: return im
    def ex_a():
        u = (t - y0) / (s0 - y0); sk = 14 * math.exp(-max(0, t - vd) * 9) * (t > vd); im = plate_("pizza", 955 + sk * math.sin(t * 90), 960, 1900 - 170 * u, (22, 30, 52))[0]; scrim(im, 330, 200, .55); scrim(im, 1510, 90, .5); k = 1 - ez(t, v0, v0 + .2); title(im, (("New Zealand's", PAPER), ("prime minister made this.", GOLD)), ez(t, word("prime") - .2, word("prime") + .1) * k, 280, 104); text(im, (W / 2, 492), "April 2017. Tinned spaghetti. (A reconstruction.)", 36, PAPER, ez(t, word("tinned") - .1, word("tinned") + .2) * k, sh=1.); title(im, (("The Italian embassy", PAPER), ("was not amused.", WARM)), ez(t, v0 + .1, v0 + .3), 280, 104); text(im, (W / 2, 492), "(It was, a bit.)", 38, PAPER, ez(t, vd + .25, vd + .5), sh=1.); stamp(im, t, vd, 540, 960); return im
    def ex_b():
        u = (t - s0) / (END - s0); im, X, kk = plate_("pav", 960, 610, 1640 - 110 * u, (40, 50, 54), 1000); lay_salami(im, t, *X(330, 60), kk, word("salami") - .02); scrim(im, 330, 200, .55); scrim(im, 1510, 90, .5); title(im, (("It retaliated with", PAPER), ("a salami pavlova.", WARM)), ez(t, s0 + .1, s0 + .35), 280, 104); text(im, (W / 2, 492), "New Zealand's own dessert. (Australia, hush.)", 36, PAPER, ez(t, word("pavlova") - .1, word("pavlova") + .2), sh=1.); return im
    k = ez(t, s0, s0 + .16); r = ex_a() if k <= 0 else ex_b() if k >= 1 else ex_a() * (1 - k) + ex_b() * k; return r if t >= y0 + .16 else im * (1 - ez(t, y0, y0 + .16)) + r * ez(t, y0, y0 + .16)
SCENES = [twins, flip, walk, why, strom, pizza]
def scene(t):
    i = sum(t >= c for c in CUTS); b = .16
    if i and t < CUTS[i - 1] + b: k = ez(t, CUTS[i - 1], CUTS[i - 1] + b); return SCENES[i - 1](t) * (1 - k) + SCENES[i](t) * k
    return SCENES[i](t)
def cover(): im = twins(0.); brand(im); return np.clip(im, 0, 255).astype(np.uint8)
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
