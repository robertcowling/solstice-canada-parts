"""film.py: "Italy has a twin. And it's upside down." New Zealand turns over the equator, slides round the world and lands on Italy.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); SL = -161.5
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
        if len(cur) == 3 and w == "Stromboli" or re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") and w != "in,"  or len(cur) >= 4 and w.lower() not in ("for", "as", "a", "the", "from", "an", "in", "of", "to", "and", "half", "behind", "than", "three", "one", "those,") and left(b) >= 3 and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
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
BLUE, AMBER = A(92, 150, 255), A(255, 190, 78)
def relief(cam, s, south):
    """New Zealand's own hills as light and shade, lying where it has landed (south=False: turned over the equator)."""
    X, Y = np.meshgrid((np.arange(W // 2) * 2 + 1. - W / 2) / cam.f, (cam.cy - np.arange(H // 2) * 2 - 1.) / cam.f); _, p, _, _, _, _ = G.sphere(cam, X, Y, 1.); la, lo = G.ll(p); r = G.ring(G.data()["ring_nz_sh"], la if south else -la, lo - s, "nz") / 255 - .5; return cv2.resize(r if south else -r, (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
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
def continent(im, cam, th, s, a=1., fill=.80):
    """New Zealand in solid gold, th from 0 (at home) to pi (flipped), s degrees east. It floats a little above the map, on a soft shadow."""
    if a <= .01: return
    lay, msk = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8); shd = np.zeros((H // 2, W // 2), np.uint8); lift = math.sin(th)
    for p in outline():
        la, up = turn(p[:, 0], th); x, y, v = projv(cam, la, p[:, 1] + s, up); ok = np.abs(x) + np.abs(y) < 9000; v &= ok; k = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
        if v.sum() < 3: continue
        cv2.fillPoly(msk, [k[v]], 255, cv2.LINE_AA, 4); e = np.flatnonzero(~(v[:-1] & v[1:])); st = 0
        for j in list(e) + [len(v) - 1]:
            if j > st: cv2.polylines(lay, [k[st:j + 1]], False, 255, 4, cv2.LINE_AA, 4)
            st = j + 1
        x, y, v = projv(cam, la, p[:, 1] + s, np.zeros(len(la))); q = np.round(np.stack([x + 10, y + 16], 1)[v] * 8).astype(np.int32)
        if len(q) > 3: cv2.fillPoly(shd, [q], 255, cv2.LINE_AA, 4)
    im *= 1 - cv2.resize(cv2.GaussianBlur(shd, (0, 0), 5 + 9 * lift), (W, H)).astype(f)[..., None] / 255 * .55 * a
    l = lay.astype(f) / 255; m = msk.astype(f)[..., None] / 255; g = cv2.GaussianBlur(l, (0, 0), 10); r = max(0., 1 - lift * 5); sh = relief(cam, s, math.cos(th) > 0) * r if r > .01 else 0.
    solid(im, m, AMBER, fill * a, sh); im += g[..., None] * (1 - m) * A(255, 168, 78) * .9 * a; k = l[..., None] * a; im *= 1 - k; im += k * A(255, 246, 214)
# ---------- places and moves
IT = {"Rome": (41.90, 12.50), "Milan": (45.464, 9.19), "Dolomites": (46.60, 11.72), "Etna": (37.75, 14.99), "Stromboli": (38.79, 15.21)}
NZ = {"Wellington": (-41.29, 174.78), "Dunedin": (-45.874, 170.503), "Aoraki": (-43.59, 170.14), "Rotorua": (-38.14, 176.25)}
def at(n): return IT[n] if n in IT else (-NZ[n][0], NZ[n][1] + SL)
CUTS = [word("flip") - .3, M["alps"] - .2, M["ask"] - .2, M["love"] - .2, M["snow"] - .25]; UPS, UPE = M["guess_end"] - .1, M["flip"] + .1; END = M["nobody"] + .3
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
    z = .505 - .05 * ez(t, 0, CUTS[0] + .4) - .008 * math.sin(t); cy = 1050; cn = G.Cam(PLA, PLO, z, 42, cy); a = earth(t, cn); paint(a, cn, "it", BLUE, .42); line(a, cn, shape("it"), IC, 1); th = math.pi * glide(t, UPS, UPE); s = -math.cos(th); s = s if abs(s) > .012 else .012
    cs = G.Cam(-PLA, PLO - SL, z, 42, H - cy if s < 0 else cy); b = earth(t, cs); paint(b, cs, "nz", AMBER, .80, sh=relief(cs, 0, True) * (1 if s > 0 else -1)); line(b, cs, shape("nz"), NC, 1, glow=WG)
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
    la = -math.cos(th) * 34 if t < GO else q((GO, 34), (LAND, 38), (M["rome"] + 1.1, 41.6), (M["rome_end"] + .6, 41.6)); z = q((c0, 1.33), (FLIP, 1.35), (OVER, 1.30), (GO + .3, 1.22), (LAND, .95), (M["rome"] + 1.1, .31), (CUTS[1] + .2, .275)); lo = 173 + s - q((c0, 0), (LAND, 0), (M["rome"] + 1.1, -1.4), (99, -1.4)); cy = 1130; cam = G.Cam(la, lo, z, 42, cy); im = earth(t, cam)
    strokes(im, [(p, [.95] * len(p), 2.4, (196, 204, 255)) for p in seg(cam, 0, lo - 85, lo + 85, 200)], 5, win(t, c0 + .1, LAND, .4, .6) * .85); k = ez(t, LAND - .7, LAND); paint(im, cam, "it", BLUE, .42 * k); line(im, cam, shape("it"), IC, k); continent(im, cam, th, s); line(im, cam, shape("it"), IC, k * ez(t, LAND, LAND + .4) * .9); scrim(im, 330, 270, .60)
    r = M["rome"]; title(im, (("Flip New Zealand", GOLD), ("over the equator.", PAPER)), win(t, c0 + .1, GO + .1, .3), 290); title(im, (("Slide it", PAPER), ("round the world.", COLD)), win(t, GO + .05, word("wellington") + .05, .3), 290); title(im, (("Wellington lands...", GOLD),), win(t, word("wellington"), r + .02, .25, .15), 320); title(im, (("...just down the", PAPER), ("road from Rome.", COLD)), win(t, r - .05, M["look"] - .02, .25, .2), 290); text(im, (W / 2, 500), "94 km (58 miles) apart", 40, PAPER, win(t, r + .35, M["look"] - .02, .3, .2), sh=1.); title(im, (("Now look", PAPER), ("what lines up.", GOLD)), ez(t, M["look"], M["look"] + .22), 300, 116, 120)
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
STOPS = [("alps", "Dolomites", "Aoraki", word("southern") - .1), ("etna", "Etna", "Rotorua", word("rotorua") - .12), ("milan", "Milan", "Dunedin", word("penguins") - .08)]
def merged(im, cam):
    paint(im, cam, "it", BLUE, .42); line(im, cam, shape("it"), IC, .85); continent(im, cam, math.pi, SL); line(im, cam, shape("it"), IC, .9, 4)
def walk(t):
    k = []
    for (m, i, n, tc), z in zip(STOPS, (.30, .265, .255)): p, q = at(i), at(n); la, lo = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2; k += [(M[m] + {"alps": -.5, "etna": .85, "milan": 1.0}[m], la, lo, z), (M[m + "_end"] - {"alps": .3, "etna": .3, "milan": .05}[m], la + .08, lo, z - .014)]
    la, lo, z = hold(k, t); cam = G.Cam(la, lo, z, 42, 1215, 6); im = earth(t, cam); merged(im, cam); scrim(im, 310, 250, .62)
    for i, (m, a_, b_, tc) in enumerate(STOPS):
        a0 = M[m] - .12; b0 = (M[STOPS[i + 1][0]] if i < 2 else CUTS[2] + .3) - .06; a, b = win(t, a0, b0, .3, .24), win(t, tc, b0, .12 if m == "milan" else .3, .24)
        if a <= .01: continue
        P0, P1 = cam.project(*at(a_))[:2], cam.project(*at(b_))[:2]; u = (t - a0) / (b0 - a0); L, R = CX; qcard(im, L if m == "alps" else R, CY, a * (1 - ez(t, tc + .08, tc + .26)))
        if m == "milan":
            fa, nz, um, bd = word("fashion") - .15, word("new", M[m]) - .1, word("umm") - .05, word("beautifully") - .08; sw = ez(t, fa, fa + .3); card(im, ("milan", 990, 800, 1400), L, CY, CW, CHH, COLD, "Milan", a * (1 - sw), P0, u); card(im, ("fashion", 900, 760, 1420), L, CY, CW, CHH, COLD, "Milan", a * sw, P0, u)
            s2 = ez(t, bd, bd + .15); card(im, ("penguin4", 980, 640, 1250), R, CY, CW, CHH, GOLD, "Dunedin", b, P1, u)
            if s2 > 0: card(im, ("penguin2", 960, 880, 1500 - 420 * ez(t, bd, b0)), R, CY, CW, CHH, GOLD, "Dunedin", b * s2, P1, u)
            title(im, (("Milan.", COLD),), win(t, a0, fa + .05, .3, .2), 300, 124); title(im, (("A fashion capital", COLD), ("of the world.", PAPER)), win(t, fa + .05, nz, .25, .18), 280, 106, 112); title(im, (("New Zealand has...", GOLD),), a * win(t, nz, bd, .2, .18), 270, 104); title(im, (("umm...", PAPER),), win(t, um, tc, .15, .1), 396, 120); title(im, (("penguins.", GOLD),), win(t, tc, bd, .1, .18), 396, 130); title(im, (("Beautifully dressed,", GOLD), ("to be fair.", PAPER)), a * ez(t, bd + .05, bd + .25), 280, 104, 112)
        if m == "alps":
            card(im, ("alps", 1000, 380, 800), R, CY, CW, CHH, COLD, "Italy", a, P0, u); card(im, ("cook", 1060, 690, 1300), L, CY, CW, CHH, GOLD, "New Zealand", b, P1, u); n = ez(t, tc, tc + .25)
            title(im, (("The Alps.", COLD),), a, 270, 112); title(im, (("The Southern Alps.", GOLD),), b * n, 392, 104); text(im, (W / 2, 392), "...", 90, GOLD, ez(t, word("new", M["alps"]) - .05, word("new", M["alps"]) + .15) * (1 - n), face="Gloock-Regular", sh=1.)
        if m == "etna":
            g = word("smells"); v = word("volcanic") - .15; card(im, ("etna", 640, 1330, 1240), L, CY, CW, CHH, COLD, "Italy", a, P0, u); card(im, ("rotorua", 780, 520, 1000), R, CY, CW, CHH, GOLD, "New Zealand", b, P1, u, stink(t, ez(t, g - .3, g + .3)))
            q = ez(t, g - .25, g); title(im, (("Etna.", COLD),), a * (1 - q), 270, 112); title(im, (("Rotorua.", GOLD),), b * (1 - q), 392, 112); title(im, (("Rotorua", GOLD), ("smells of eggs.", A3)), b * q, 275, 112, 116)
        if abs(P0[0] - P1[0]) + abs(P0[1] - P1[1]) < 60: P0, P1 = (P0[0] - 6, P0[1]), (P1[0] + 6, P1[1])
        nm = {"Dolomites": "The Alps"}.get(a_, a_); s0, s1 = ("l", "r") if m == "alps" else ("r", "l"); pin(im, P0, nm, s0, COLD, a * ez(P0[1], 995, 1045), -14 if m == "etna" else 0); pin(im, P1, b_, s1, GOLD, b, 14 if m == "etna" else 0)
    return im
# ---------- both halves of a split screen: Italy, and New Zealand mirrored to match
def half(t, south, la, lo, z, cy, more=None):
    c = G.Cam(la, lo, z, 42, cy)
    if south: d = G.Cam(-la, lo - SL, z, 42, H - cy); im = earth(t, d)[::-1].copy()
    else: im = earth(t, c)
    paint(im, c, "nz" if south else "it", AMBER if south else BLUE, .72 if south else .42, NZT if south else (lambda a, b: (a, b)), relief(c, SL, False) if south else 0.); line(im, c, shape("nz" if south else "it"), NC if south else IC, 1, 3, NZT if south else (lambda a, b: (a, b)), WG if south else (90, 150, 255))
    if more: more(im, c, south)
    return c, im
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
    bo, sh_, rs = word("both") - .1, word("shape") - .12, word("mountains", M["why"]) - .22; p0, mt, vo = word("two") - .15, word("mountains") - .1, word("volcanoes") - .1
    def more(im, c, south):
        peaks(im, c, south, ez(t, mt, mt + .8)); k = ez(t, p0, p0 + .5); hot = (255, 96, 60); pl = shape("pl_nz" if south else "pl_it"); pl = [NZT(p[:, 0], p[:, 1]) if south else (p[:, 0], p[:, 1]) for p in pl]
        L = []
        for a, b in pl: x, y, v = projv(c, a, b, np.zeros(len(a))); L.append((list(zip(x, y)), [.95] * len(x), 4 + 1.2 * math.sin(t * 5), hot))
        strokes(im, L, 9, k * 1.)
        for i in range(9):                                     # the moving plate: Africa from the south, the Pacific from the east
            u = (t * .42 + i * .37) % 1; al = k * math.sin(math.pi * u) 
            la, lo, da, do = (33.4 + 3.2 * u - .3 * (i % 2), 8.6 + (i % 5) * 2.0, .55, -.15) if not south else (36.4 + (i % 5) * 2.0 + .4 * u, 19.6 - 3.0 * u, .12, -.75); q = [c.project(la - da + (do * .8), lo - do - da * .9), c.project(la, lo), c.project(la - da - do * .8, lo - do + da * .9)]; strokes(im, [([j[:2] for j in q], [1, 1], 6, (255, 190, 140))], 5, al)
        for j, (n, la, lo) in enumerate(VO[int(south)]):
            e = ez(t, vo + .07 * j, vo + .07 * j + .25); x, y, _ = c.project(la, lo); dot(im, x, y, 10 + 3 * math.sin(t * 7 + j), (255, 84, 40), e); text(im, (x + (24 if n == "Etna" else -92 if south else -24), y + (12 if n in ("Rotorua", "Etna") else -6)), n, 36, PAPER, e, "l" if n == "Etna" else "r", sh=1.)
    z = .60 - .02 * ez(t, CUTS[2], CUTS[3]); cc, a = half(t, 0, 40.6, 12.6, z, 1010, more); _, b = half(t, 1, 40.6, 12.6, z, 1010, more); im = split(a, b); ghost(im, cc, glide(t, sh_, sh_ + .75), win(t, sh_ - .1, rs + .1, .2, .35) * .95); scrim(im, 330, 250, .66); scrim(im, 1400, 130, .5)
    title(im, (("Is it all", PAPER), ("a coincidence?", GOLD)), win(t, M["ask"], sh_ + .05, .25, .18), 290, 120, 122); title(im, (("The shape?", PAPER), ("Yes.", COLD)), win(t, sh_ + .05, rs + .05, .2, .18), 290, 120, 122); no = word("no", rs) - .08; title(im, (("The mountains", COLD), ("and volcanoes?", WARM)), win(t, rs + .05, no, .2, .12), 290, 112, 118); title(im, (("No.", WARM),), win(t, no, bo + .05, .1, .18), 340, 170); title(im, (("Both sit where", PAPER), ("two plates collide.", WARM)), ez(t, bo + .05, bo + .25), 280, 104)
    for x, n, c, s in ((270, "Italy", COLD, "Africa meets Europe"), (810, "New Zealand", GOLD, "Pacific meets Australia")): text(im, (x, 1318), n, 60, c, 1, face="Gloock-Regular", sh=1.); text(im, (x, 1386), s, 36, PAPER, ez(t, p0 + .3, p0 + .6), sh=1.)
    return im
# ---------- Stromboli to Wellington
def arc(a, b, n=160):
    p, q = G.vec(*a), G.vec(*b); w = math.acos(p @ q); u = np.linspace(0, 1, n)[:, None]; v = (np.sin((1 - u) * w) * p + np.sin(u * w) * q) / math.sin(w); return np.degrees(np.arcsin(v[:, 2])), np.degrees(np.arctan2(v[:, 1], v[:, 0]))
def strom(t):
    fr, go, wh, st, on = CUTS[3], word("left") - .1, word("and", M["strom"]) - .1, word("wellington", M["strom"]) - .1, word("on", M["strom"] + 3.5) - .22
    def voyage():
        la, lo = arc(IT["Stromboli"], NZ["Wellington"]); lo = np.unwrap(np.radians(lo)); lo = np.degrees(lo); u = glide(t, go, st + .15); i = u * (len(la) - 1); La, Lo = np.interp(i, range(len(la)), la), np.interp(i, range(len(la)), lo); z = .55 + .85 * math.sin(math.pi * u) ** .8 - .006 * (t - fr); cam = G.Cam(float(La), float(Lo), z, 42, 1060); im = earth(t, cam); scrim(im, 330, 250, .6); paint(im, cam, "it", BLUE, .42); line(im, cam, shape("it"), IC, .9); paint(im, cam, "nz", AMBER, .80, sh=relief(cam, 0, True)); line(im, cam, shape("nz"), NC, .9, glow=WG)
        n = int(i) + 1; x, y, v = projv(cam, np.r_[la[:n], La], np.r_[lo[:n], Lo], np.full(n + 1, .004)); strokes(im, [(list(zip(x, y)), list(v[1:] * .95), 5, (255, 226, 160))], 7); dot(im, float(x[-1]), float(y[-1]), 13, GOLD, 1)
        X, Y, v = cam.project(*IT["Stromboli"]); pin(im, (X, Y), "Stromboli", "l", COLD, v * (1 - ez(u, .1, .3))); X, Y, v = cam.project(*NZ["Wellington"]); pin(im, (X, Y), "Wellington", "r", GOLD, v * ez(t, st, st + .3))
        title(im, (("But here's the bit", PAPER), ("I love.", WARM)), win(t, fr + .1, M["strom"], .25, .2), 290, 112); title(im, (("The 1890s.", PAPER),), win(t, M["strom"], go + .1, .25, .2), 300); title(im, (("Families leave", PAPER), ("Stromboli...", COLD)), win(t, go + .1, word("far") + .05, .2, .2), 280, 108); title(im, (("...for the far side", PAPER), ("of the world.", GOLD)), win(t, word("far"), wh + .05, .2, .2), 280, 108); title(im, (("And where did", PAPER), ("they settle?", GOLD)), win(t, wh + .05, st + .05, .2, .15), 280, 112); title(im, (("18,000 km away.", GOLD),), ez(t, st + .1, st + .35), 320, 108); return im
    def door():
        a, b = at("Stromboli"), at("Wellington"); cam = G.Cam((a[0] + b[0]) / 2 + .1, (a[1] + b[1]) / 2, .29 - .016 * ez(t, on, CUTS[4] + .2), 42, 1215, 6); im = earth(t, cam); merged(im, cam); scrim(im, 310, 250, .62); P0, P1 = cam.project(*a)[:2], cam.project(*b)[:2]; k = ez(t, on + .1, on + .4); u = (t - on) / 2.4
        nx = word("practically") - .1; e = ez(t, nx, nx + .4); strokes(im, [([P0, (P0[0] + (P1[0] - P0[0]) * e, P0[1] + (P1[1] - P0[1]) * e)], [1], 6, PAPER)], 6)
        card(im, ("stromboli", 900, 540, 1050), CX[1], CY, CW, CHH, COLD, "Italy", k, P0, u); card(im, ("welly", 950, 560, 1250), CX[0], CY, CW, CHH, GOLD, "New Zealand", k, P1, u); pin(im, P0, "Stromboli", "l", COLD, k); pin(im, P1, "Wellington", "r", GOLD, k); title(im, (("On this map:", PAPER),), k, 270, 100); title(im, (("323 km.", GOLD),), e, 390, 124); return im
    k = ez(t, on, on + .18); return voyage() if k <= 0 else door() if k >= 1 else voyage() * (1 - k) + door() * k
# ---------- snow days
@lru_cache(None)
def flakes(): r = np.random.default_rng(12); return r.random((420, 5))
def snowfall(im, t, a, drift=60.):
    """Soft flakes at three depths, over everything but the words."""
    if a <= .01: return
    lay = np.zeros((H, W), f)
    for x, y, z, p, q in flakes():
        d = .35 + .65 * z; yy = (y * H + t * 230 * d) % (H + 40) - 20; xx = (x * W + drift * d * t + 22 * math.sin(t * 1.3 + p * 6.3) * d) % (W + 40) - 20; cv2.circle(lay, (int(xx * 16), int(yy * 16)), int((1.6 + 4.2 * z * z) * 16), .35 + .55 * z, -1, cv2.LINE_AA, 4)
    lay = cv2.GaussianBlur(lay, (0, 0), 1.3)[..., None] * a; im *= 1 - lay; im += lay * 250
def blow(im, cam, t, src, dst, spread, a):
    """Cold air on the move, along great circles from src to dst and a little beyond."""
    L = []; C = np.array([src, dst], float)
    for g in gusts()[:84]:
        o = (g[0] - .5) * 2; bend = 5 * math.sin(g[3] * 6.3); p = (C[0, 0] + o * spread[0] + (g[3] - .5) * 5, C[0, 1] + o * spread[1]); q = (C[1, 0] + o * spread[2], C[1, 1] + o * spread[3]); la, lo = arc(p, q, 60); lo = np.degrees(np.unwrap(np.radians(lo))); u = (g[1] + t * .42 * (.75 + .5 * g[2])) % 1.25; e = np.linspace(max(0, u - .20), min(1, u), 22)
        if u - .20 >= 1: continue
        x, y, v = projv(cam, np.interp(e * 59, range(60), la), np.interp(e * 59, range(60), lo), np.full(22, .012)); y = y + bend * 5 * np.sin(e * 5 + g[4] * 6); x = x + bend * 3 * np.sin(e * 6 + g[2] * 6); k = np.clip((e - u + .20) / .20, 0, 1) * np.clip(e / .12, 0, 1) * v; L.append((list(zip(x, y)), list(k * (.25 + .45 * g[2])), 2 + 3 * g[4], (226, 240, 255)))
    strokes(im, L, 6, a)
def snow(t):
    c0, rm, ne, wn, wl = CUTS[4], word("rome", M["snow"]) - .1, word("neither") - .05, word("when") - .12, word("wellington's") - .22
    def pair():
        a, b = at("Rome"), at("Wellington"); cam = G.Cam((a[0] + b[0]) / 2 + .1, (a[1] + b[1]) / 2, .285 - .016 * ez(t, c0, wn + .2), 42, 1215, 6); im = earth(t, cam); merged(im, cam); scrim(im, 310, 250, .62); P0, P1 = cam.project(*a)[:2], cam.project(*b)[:2]; k, n = ez(t, rm, rm + .3), ez(t, ne, ne + .3); u = (t - c0) / (wn - c0)
        card(im, ("rsnow3", 700, 330, 620), CX[0], CY, CW, CHH, COLD, "Rome, 2018", k, P0, u); card(im, ("wsnow9", 640, 700, 1150), CX[1], CY, CW, CHH, GOLD, "Wellington, 2011", n, P1, u); pin(im, P0, "Rome", "r", COLD, 1); pin(im, P1, "Wellington", "l", GOLD, 1); snowfall(im, t, .8 * ez(t, c0 + .1, c0 + .9))
        title(im, (("They even share", PAPER), ("their snow days.", COLD)), win(t, c0 + .1, rm, .25, .18), 290, 112); title(im, (("Rome? Hardly ever.", COLD),), ez(t, rm, rm + .25), 280, 100); title(im, (("Wellington? Same.", GOLD),), ez(t, ne, ne + .25), 396, 100); return im
    def globe(la, lo, z, src, dst, sp, L, name, city, tl, t0, k0):
        cam = G.Cam(la, lo, z - .05 * (t - t0), 42, 1090); im = earth(t, cam); paint(im, cam, "it", BLUE, .5); line(im, cam, shape("it"), IC, 1); paint(im, cam, "nz", AMBER, .85, sh=relief(cam, 0, True)); line(im, cam, shape("nz"), NC, 1, glow=WG); blow(im, cam, t + 3, src, dst, sp, ez(t, t0, t0 + .5)); scrim(im, 330, 260, .6)
        x, y, _ = cam.project(*L); text(im, (x, y), name, 66, PAPER, ez(t, k0, k0 + .3), face="Gloock-Regular", sh=1.) if name != "Antarctica" else None; n, p, side, col = city; pin(im, cam.project(*p)[:2], n, side, col, 1); snowfall(im, t, .45); title(im, tl, ez(t, t0 + .1, t0 + .35), 280, 106, 114); return im
    sib = lambda: globe(51, 38, 1.10, (64, 92), IT["Rome"], (10, 16, 6, 5), (63.5, 72), "Siberia", ("Rome", IT["Rome"], "l", COLD), (("Rome's blows in", COLD), ("from Siberia.", PAPER)), wn, word("siberia") - .1)
    ant = lambda: globe(-60, 173, 1.12, (-77, 168), NZ["Wellington"], (0, 44, 2, 10), (-71, 172), "Antarctica", ("Wellington", NZ["Wellington"], "l", GOLD), (("Wellington's,", GOLD), ("from Antarctica.", PAPER)), wl, word("antarctica") - .1)
    if t < wn: return pair()
    if t < wl: k = ez(t, wn, wn + .18); r = sib(); return r if k >= 1 else pair() * (1 - k) + r * k
    k = ez(t, wl, wl + .18); r = ant(); return r if k >= 1 else sib() * (1 - k) + r * k
SCENES = [twins, flip, walk, why, strom, snow]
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
