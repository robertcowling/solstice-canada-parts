"""film.py: California's twin is Japan, back to front. A globe opens into a flat map, the map folds down 170.75 W, and the two fault lines, wine, rice, whisky and zebras land on each other.
    py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4      The print ending is ending.py, on this PC only."""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f = G.HERE, G.W, G.H, 30, np.float32; A = lambda *v: np.array(v, f)
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8"))
GOLD, PAPER, COLD, WARM = (255, 204, 102), (255, 253, 248), (176, 208, 255), (255, 178, 120); ICE = (14, 38, 84)
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.3, o=.3): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
def text(im, xy, s, size, col=PAPER, a=1., anchor="mm", face="Inter-Bold", sh=.8):
    if a <= .01: return
    ft = font(face, size); w, h = int(ft.getlength(s)) + 120, int(size * 1.6) + 90; x, y = xy; ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]; m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m", stroke_width=max(1, round(size * .013)) if face[0] == "G" else 0)      # the thin strokes of the title face hold up on a phone
    fx, fy = x - ax, y - h / 2; ix, iy = math.floor(fx), math.floor(fy); m = cv2.warpAffine(np.asarray(m), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f) / 255
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 3) * 1.8 + cv2.GaussianBlur(m, (0, 0), 15) * 1.7, 0, 1) * min(sh * 1.12, 1); x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; dark = col == ICE; k = s1[q][..., None] * a * (.92 if dark else 1); r *= 1 - k; r += k * (A(246, 250, 255) if dark else A(4, 7, 22)); m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
def strokes(im, L, blur=0., gain=1.):
    """L: (points, alphas, width, colour) in screen pixels, drawn at twice the size, added as light."""
    lay = np.zeros((H * 2, W * 2, 3), np.uint8)
    for pts, al, w, c in L:
        for (x0, y0), (x1, y1), a in zip(pts, pts[1:], al):
            if a > .01 and -300 < x0 < W + 300 and -300 < x1 < W + 300 and -300 < y0 < H + 300: cv2.line(lay, (int(x0 * 32), int(y0 * 32)), (int(x1 * 32), int(y1 * 32)), tuple(int(v * min(a, 1)) for v in c), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
    l = cv2.resize(lay, (W, H), interpolation=cv2.INTER_AREA).astype(f) * gain; g = l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.7 if blur else 0); im[:] = im + g * (1 - im / 300).clip(.15, 1)
def dot(im, x, y, r, col, a):
    if a <= .01 or not (-r * 7 < x < W + r * 7 and -r * 7 < y < H + r * 7): return
    Y, X = np.ogrid[max(0, int(y - r * 7)):min(H, int(y + r * 7)), max(0, int(x - r * 7)):min(W, int(x + r * 7))]; d = np.hypot(X + .5 - x, Y + .5 - y); s = im[max(0, int(y - r * 7)):min(H, int(y + r * 7)), max(0, int(x - r * 7)):min(W, int(x + r * 7))]
    if s.size == 0: return
    s *= 1 - (np.exp(-(d / (r * 2.1)) ** 2) * .45 * a)[..., None]; s += (np.exp(-(d / (r * 2.4)) ** 2) * .45 * a)[..., None] * A(*col); k = (np.clip(r - d + .5, 0, 1) * a)[..., None]; s *= 1 - k; s += k * A(*col); k = (np.clip(r * .45 - d + .5, 0, 1) * a)[..., None]; s *= 1 - k; s += k * 255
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
        if re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",")  or len(cur) >= 4 and w.lower() not in ("as", "a", "the", "from", "an", "in", "of", "to", "and", "half", "behind", "than", "three", "one", "those,", "times", "is", "runs") and left(b) >= (2 if len(" ".join(x[2] for x in cur)) > 24 else 3) and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = []
SHOW = ("Fold the world down", "of the Pacific", "Same latitude", "Same distance", "And it lands", "San Francisco has", "called SoMa", "And the Japanese city", "lands beside it", "It lands by", "Whose old zoo", "happens to", "just happens", "have left", "to have left", "left behind", "And now")      # captions; every other line is the title itself
def caption(im, t, y=1470):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06 and s.startswith(SHOW):
            k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, int(min(54, 54 * 880 / font("Inter-Bold", 54).getlength(s))), PAPER, k, sh=1.)
def brand(im, a=.92): text(im, (W / 2, 1562), "warmsector.com", 31, PAPER, a, sh=.7)
@lru_cache(None)
def gusts():
    r = np.random.default_rng(8); return r.random((170, 5))
def title(im, L, a, y=300, size=118, step=114, sh=.9):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=sh)
@lru_cache(None)
def photo(n): return cv2.imread(f"{HERE}/data/{n}.jpg")[..., ::-1].astype(f)
@lru_cache(None)
def clip(n):
    """A short filmed clip, already cut to the card's shape, 30 frames a second."""
    c = cv2.VideoCapture(f"{HERE}/data/clips/{n}.mp4"); o = []
    while True:
        ok, a = c.read()
        if not ok: assert o, n; return o
        o.append(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
def pic(n, cx, cy, w, ow=W, oh=H):
    """A window w source pixels wide around (cx, cy), at ow x oh, sampled finely enough not to shimmer."""
    p = photo(n); k = w / ow; b = max(1, k); X = np.float32([[k, 0, cx - k * (ow - 1) / 2], [0, k, cy - k * (oh - 1) / 2]]); return cv2.warpAffine(cv2.GaussianBlur(p, (0, 0), .42 * b) if b > 1.15 else p, X, (ow, oh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
@lru_cache(None)
def round_mask(w, h, r=26): m = Image.new("L", (w * 4, h * 4), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), r * 4, fill=255); return np.asarray(m.resize((w, h), Image.LANCZOS)).astype(f) / 255
def pop(im, x, y, t, t0, col, a, r=23):
    """A strong dot: a white core, a clean bright ring, and one pulse going out each second and a half."""
    q = ez(t, t0 - .1, t0 + .15) * a
    if q <= .01: return
    r *= 1 + .55 * math.exp(-max(t - t0, 0) / .16); u = max(t - t0, 0) / 1.5 % 1; dot(im, x, y, r, col, q); R0 = int(r + 150); x0, x1, y0, y1 = max(int(x) - R0, 0), min(int(x) + R0, W), max(int(y) - R0, 0), min(int(y) + R0, H)
    if x1 <= x0 or y1 <= y0: return
    im = im[y0:y1, x0:x1]; Y, X = np.ogrid[y0:y1, x0:x1]; d = np.hypot(X + .5 - x, Y + .5 - y)
    for R, w, g in ((r + 13, 3.4, 1.), (r + 16 + 90 * u, 4 + 4 * u, .85 * (1 - u) ** 1.4)): k = (np.exp(-((d - R) / w) ** 2) * g * q)[..., None].astype(f); im *= 1 - k; im += k * A(*col)
def card(im, src, cx, cy, w, h, col, tag, a, xy=None, live=0.):
    """A photograph beside the map, tied to its own dot by a fine line."""
    if a <= .01: return
    cy = cy + 26 * (1 - a); top, lft = int(round(cy - h / 2)), int(round(cx - w / 2))
    if xy is not None: x, y = xy[:2]; strokes(im, [([(cx, top + h), (cx, top + h + 18), (x + (cx - x) * .10, y - 40)], [a, a], 5, col)], 4, 1.)
    m = round_mask(w, h); sh = np.zeros((H, W), f); sh[top:top + h, lft:lft + w] = m; im *= 1 - cv2.GaussianBlur(sh, (0, 0), 20)[..., None] * .55 * a
    e = round_mask(w + 8, h + 8, 30)[..., None] * a; r = im[top - 4:top + h + 4, lft - 4:lft + w + 4]; r *= 1 - e; r += e * A(*col); p = cv2.resize(clip(src[0][1:])[min(max(int(round(live * 180)), 0), len(clip(src[0][1:])) - 1)], (w, h), interpolation=cv2.INTER_AREA).astype(f) if src and src[0][0] == '>' else pic(src[0], src[1], src[2], src[3] * (1 - .10 * min(live, 1.3)), w, h) if src else np.full((h, w, 3), (58, 48, 92), f); g = np.linspace(0, 1, h, dtype=f)[:, None, None]; p = np.clip(p * (1 - .6 * np.clip((g - .72) / .28, 0, 1)), 0, 255); k = m[..., None] * a; r = im[top:top + h, lft:lft + w]; r *= 1 - k; r += k * p; text(im, (cx, top + h - 36), tag, 38, col, a, sh=1.)
def ripple(im, x, y, g):
    if -.02 <= g < 1.05: Y, X = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(X - x, (Y - y) / .92) - 24 - 300 * max(g, 0) ** .6) / (14 + 44 * g)) ** 2) * 105 * (1 - ez(g, 0, 1.05)))[..., None] * A(1, .80, .56)
# ---------- the ground
D = json.load(open(f"{HERE}/data/shapes.json")); JP, CA = [np.array(r) for r in D["japan"]], [np.array(r) for r in D["california"]]; MTL = np.array(D["mtl"]); SAF = [np.array(l) for l in D["saf"]]
FOLD = G.LON0; fold = lambda lo: 2 * FOLD - lo + 360; EARTH = None; ICEB, ROSE = (112, 200, 255), (255, 150, 128)
YY, XX = np.mgrid[:H, :W].astype(f); VIG = f(1 - .30 * np.clip(np.hypot((XX - 540) / 900, (YY - 980) / 1250), 0, 1.2) ** 2.4)[..., None]; _r = np.random.default_rng(4); STAR = _r.normal(size=(2600, 3)); STAR /= np.linalg.norm(STAR, axis=1, keepdims=True); SB = _r.random(2600) ** 3
def sky(c, k):
    v = np.linspace(0, 1, H, dtype=f)[:, None, None]; s = np.repeat(A(.011, .008, .026) * (1 - v) + A(.022, .015, .044) * v, W, 1).astype(f); q = float(G.S(k, .5, 1))
    if q <= 0: return s
    x, y, z = c.project(c.c + STAR * 40); ok = (STAR @ c.F > .05) & (x > 2) & (x < W - 3) & (y > 2) & (y < H - 3); m = np.zeros((H, W), f)
    for a, b, w in zip(x[ok], y[ok], SB[ok]): cv2.circle(m, (int(a * 16), int(b * 16)), int((.7 + .8 * w) * 16), float(.06 + .5 * w), -1, cv2.LINE_AA, 4)
    s = s + m[..., None] * A(.95, .92, 1.) * q; q = float(G.S(k, .9, 1))
    if q > 0:
        X = (XX[::4, ::4] - W / 2) / c.f; Y = (c.cy - YY[::4, ::4]) / c.f; d = c.F[None, None].astype(f) + X[..., None] * c.R.astype(f) + Y[..., None] * c.U.astype(f); d /= np.linalg.norm(d, axis=-1, keepdims=True); e = c.c.astype(f); b = d @ e; h = np.sqrt(np.maximum(e @ e - b * b, 0)) - 1; h = np.where(b > 0, 9, h); a = np.exp(-np.maximum(h, 0) / .011)[..., None] * A(.15, .17, .42) + np.exp(-np.maximum(h, 0) / .07)[..., None] * A(.05, .040, .12); s = s + cv2.resize(a.astype(f), (W, H), interpolation=cv2.INTER_LINEAR) * q
    return s.astype(f)
def grade(im):
    """Deeper sea, richer colour, highlights kept: nothing washed out."""
    x = im / 255; y = np.clip(x, 0, 1) ** 1.27; y = y + .50 * y * (1 - y) * (2 * y - .62); l = y @ A(.3, .59, .11); return (np.clip(l[..., None] + (y - l[..., None]) * 1.20, 0, 1.2) * 255).astype(f)
def spot(im, V, a):
    """California lit, the land and sea round it a step back."""
    if a <= .01: return
    m = np.zeros((H, W), np.uint8)
    for p in CA:
        x, y, v = V.xy(p[:, 0], p[:, 1]); v = v & (np.abs(x) + np.abs(y) < 12000)
        if v.sum() > 2: cv2.fillPoly(m, [np.round(np.stack([x, y], 1) * 16).astype(np.int32)[v]], 255, cv2.LINE_AA, 4)
    k = m.astype(f)[..., None] / 255; im *= 1 + a * ((.30 - .26 * float(G.S(V.px, 3800, 6500))) * k - .24 * (1 - k))
class View:
    """The camera at one moment, and what is drawn on the ground through it."""
    def __init__(s, la, lo, k, scale, tilt=0., cy=960.): s.k = k; s.c = G.look(la, lo, k, scale, tilt, 6., cy); s.px = scale
    def xy(s, la, lo, page=0., up=.001):
        P = G.place(la, lo, s.k, up, page); x, y, z = s.c.project(P); v = z > .02
        if s.k > .3: n = G.normal(np.asarray(la, float), np.asarray(lo, float), s.k); v = v & (((s.c.c - P) * n).sum(-1) > 0)
        return x, y, v
    def ground(s, page=0., veil=1., dim=1., lights=1., grat=.03):
        global EARTH
        if EARTH is None: EARTH = G.Earth()
        a = EARTH.draw(s.c, s.k, page, veil, grat, lights, dim); im = sky(s.c, s.k) * (1 - a[..., 3:]) + a[..., :3]; b = cv2.resize(np.maximum(im - .42, 0), (W // 4, H // 4), interpolation=cv2.INTER_AREA); im = im + cv2.resize(cv2.GaussianBlur(b, (0, 0), 3) * .5 + cv2.GaussianBlur(b, (0, 0), 12) * .35, (W, H)); im = ((1 - np.exp(-im * 2.5)) ** f(1 / 2.05) * f(255) * VIG).astype(f); return grade(im)
def box(m, p):
    """The part of the picture that has anything drawn in it, with room for the glow."""
    x, y, w, h = cv2.boundingRect(m); return np.s_[max(y - p, 0):min(y + h + p, H), max(x - p, 0):min(x + w + p, W)] if w else None
def shape(im, V, R, col, a=1., fill=.14, page=0., dlon=0., w=5):
    """A country's glowing outline with a light fill."""
    if a <= .01: return
    lay, msk = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    for p in R:
        x, y, v = V.xy(p[:, 0], p[:, 1] + dlon, page); v = v & (np.abs(x) + np.abs(y) < 12000)
        if v.sum() < 3: continue
        k = np.round(np.stack([x, y], 1) * 16).astype(np.int32); cv2.fillPoly(msk, [k[v]], 255, cv2.LINE_AA, 4); e = np.flatnonzero(~(v[:-1] & v[1:])); st = 0
        for j in list(e) + [len(v) - 1]:
            if j > st: cv2.polylines(lay, [k[st:j + 1]], False, 255, w, cv2.LINE_AA, 4)
            st = j + 1
    q = box(lay | msk, 44)
    if q is None: return
    im, lay, msk = im[q], lay[q], msk[q]
    l = lay.astype(f) / 255; m = msk.astype(f)[..., None] / 255; g = cv2.GaussianBlur(l, (0, 0), 10); d = cv2.GaussianBlur(l, (0, 0), 5); c = A(*col); im *= 1 - np.clip(d * .6 + cv2.GaussianBlur(l, (0, 0), 16) * 1.5, 0, .62)[..., None] * a; im *= 1 - m * fill * .4 * a; im += (m * c * fill + g[..., None] * c * 1.15) * a; k = l[..., None] * a; im *= 1 - k; im += k * (c * .8 + 255 * .2)
def path_on(V, la, lo, page=0., up=.002): x, y, v = V.xy(la, lo, page, up); return list(zip(x, y)), v.astype(float)
def glow(im, V, lines, col, w, a, blur=9, page=0.):
    if a <= .01: return
    m = np.zeros((H, W), np.uint8)
    for l in lines:
        if len(l) < 2: continue
        x, y, v = V.xy(l[:, 0], l[:, 1], page); cv2.polylines(m, [np.round(np.stack([x, y], 1) * 16).astype(np.int32)], False, 255, w, cv2.LINE_AA, 4)
    q = box(m, 44)
    if q is None: return
    im, m = im[q], m[q]
    m = m.astype(f) / 255; c = A(*col); im *= 1 - np.clip(cv2.GaussianBlur(m, (0, 0), 7), 0, .6)[..., None] * a; im += cv2.GaussianBlur(m, (0, 0), blur)[..., None] * c * 1.3 * a; k = m[..., None] * a; im *= 1 - k; im += k * (c * .72 + 255 * .28)
# ---------- the camera: time, latitude, longitude, how many degrees wide, height on screen, globe (1) or flat (0), tilt
T_ = M; HM = [(-1, 37, -128.3, 42, 1010, 0, 0), (-.12, 37, -128.3, 41.5, 1010, 0, 0), (.62, 37, -128.3, 33.4, 1010, 0, 0), (T_["front"] + 2.05, 37, -128.2, 31.0, 1010, 0, 0), (T_["japan"] + .1, 31, -166, 121, 980, 1, 0), (T_["fold"] - .15, 31, -170.75, 118, 980, 1, 0), (word("middle", T_["fold"]) + .05, 33, -170.75, 132, 980, 0, 0), (T_["dist"], 33.5, -170.75, 129, 980, 0, 0), (T_["dist"] + 1.45, 33.8, -168.5, 120, 985, 0, 0),
  (T_["right"] + .1, 38.4, -120.0, 25, 1030, 0, 0), (T_["saf"] - .2, 38.2, -119.9, 23.4, 1030, 0, 0), (T_["saf"] + 1.4, 37.0, -119.6, 14, 1010, 0, 0), (T_["mtl"], 37.0, -119.6, 13.7, 1010, 0, 0), (T_["mtl"] + 1.7, 36.4, -119.0, 12.5, 1010, 0, 0), (T_["hundred"] - .1, 36.4, -119.0, 12.1, 1010, 0, 0),
  (T_["hundred"] + 2.6, 34.85, -118.45, 5.6, 1010, 0, 0), (T_["bend"] - .1, 34.85, -118.45, 5.4, 1010, 0, 0), (T_["bend"] + .9, 35.0, -118.75, 7.2, 1010, 0, 0), (T_["wine"] - .35, 35.0, -118.75, 7.05, 1010, 0, 0), (T_["wine"] + .9, 35.75, -120.6, 5.5, 1255, 0, 0), (T_["sf"] - .1, 35.75, -120.6, 5.3, 1255, 0, 0),
  (T_["sf"] + 1.3, 37.82, -122.42, 2.08, 1255, 0, 0), (T_["tokyo"] - .2, 37.82, -122.42, 2.0, 1255, 0, 0), (T_["tokyo"] + 1.2, 35.70, -121.05, 3.55, 1255, 0, 0), (T_["size"] - .2, 35.70, -121.05, 3.35, 1255, 0, 0),
  (T_["size"] + .85, 36.9, -127.6, 31.5, 985, 0, 0), (T_["trains"] - .5, 36.9, -127.4, 30.4, 985, 0, 0), (T_["trains"] + .5, 36.6, -118.3, 23.5, 985, 0, 0), (T_["real"] - .1, 36.6, -118.3, 22.6, 985, 0, 0), (T_["real"] + 1.2, 37.3, -119.6, 15.0, 1010, 0, 0), (T_["cookie"] - .1, 37.3, -119.6, 14.4, 1010, 0, 0), (T_["cookie"] + 1.0, 37.77, -120.6, 12, 1255, 0, 0), (T_["king"] - .1, 37.77, -120.6, 11.6, 1255, 0, 0), (T_["king"] + 1.0, 38.6, -122.6, 9, 1290, 0, 0), (T_["print"] - 1.7, 38.6, -122.6, 8.5, 1290, 0, 0), (T_["print"] - .55, 38.2, -119.9, 25, 1030, 0, 0), (T_["its"] + 1., 38.2, -119.9, 23.6, 1030, 0, 0)]
def view(t):
    for a, b in zip(HM, HM[1:]):
        if t < b[0]: break
    u = min(max((t - a[0]) / (b[0] - a[0]), 0), 1); k = u if b[0] - a[0] > 0 and abs(math.log(b[3] / a[3])) < .12 else ez(u) * .6 + (u * u * (3 - 2 * u)) * .4; g = a[5] + (b[5] - a[5]) * k
    z = math.exp(math.log(a[3]) * (1 - k) + math.log(b[3]) * k); r = b[3] / a[3]
    q = k if .7 < r < 1.4 else (z - a[3]) / (b[3] - a[3]); la, lo = a[1] + (b[1] - a[1]) * q, a[2] + (b[2] - a[2]) * q; far = math.hypot(b[1] - a[1], (b[2] - a[2]) * .8) if max(a[3], b[3]) < 9 else 0; z += .55 * far * math.sin(math.pi * k)
    return View(la, lo, g, W / math.radians(z), a[6] + (b[6] - a[6]) * k, a[4] + (b[4] - a[4]) * k)
PG0, PG1 = M["lat"] + .15, M["right"] - .02
def page(t): u = min(max((t - PG0) / (PG1 - PG0), 0), 1); return math.pi * (1 - math.cos(math.pi * .56 * u)) / (1 - math.cos(math.pi * .56)) if t < PG1 else math.pi      # comes down with some speed and lands on "right on"
# ---------- pieces
def head(im, L, a, y=292, size=108, step=116): title(im, L, a, y, size, step)
def duo(im, t, V, p, q, tp, tq, out, L, R, names, old=None, live0=None):
    """Two places a few miles apart, each tied to its photograph. p, q: (lat, lon); L, R: (photo window, tag, colour, side)."""
    a = 1 - ez(t, out - .3, out); xp, yp, _ = V.xy(*p); xq, yq, _ = V.xy(*q); xp, yp, xq, yq = map(float, (xp, yp, xq, yq))
    c0, c1 = (798, 282) if p[1] - q[1] > .1 else (282, 798)     # each card on its own pin's side, so the lines never cross
    if old and t < tq + .5:           # the card being replaced stays put until the new one covers it
        card(im, old[0], c1, 782, 484, 580, old[2], "" if old[1] == "?" else old[1], a, (xq, yq), (t - old[3]) / 6 if len(old) > 3 else .5)
        if old[1] == "?": text(im, (c1, 770), "?", 330, old[2], a * (1 - ez(t, tq - .05, tq + .15)), face="Gloock-Regular")
    for (src, tag, col), cx, (x, y), t0 in ((L, c0, (xp, yp), tp), (R, c1, (xq, yq), tq)):
        k = ez(t, t0 - .1, t0 + .3) * a; card(im, src, cx, 782, 484, 580, col, "" if tag == "?" else tag, k, (x, y), (t - (live0 if live0 and cx == c0 else t0)) / 6)
        if tag == "?": text(im, (cx, 770), "?", 330, col, k, face="Gloock-Regular")
    pop(im, xp, yp, t, tp, L[2], a, 19); pop(im, xq, yq, t, tq, R[2], a, 19)
    for (x, y), n, col, t0 in (((xp, yp), names[0], L[2], tp), ((xq, yq), names[1], R[2], tq)):
        if n: text(im, (x + n[1], y + n[2]), n[0], 46, col, (1 if old and old[0] and t0 == tq else ez(t, t0, t0 + .3)) * a, n[3], sh=1.)
def pt(V, la, lo): x, y, v = V.xy(la, lo); return float(x), float(y), bool(v)
def curl(V, t, n, cen, r0, r1, sq, col, u0=0., u1=1., i0=0):
    """Streaks of wind going clockwise round a high."""
    L = []
    for g in gusts()[i0:i0 + n]:
        r = r0 + (r1 - r0) * g[0]; th0 = 2 * math.pi * g[1] + t * (.62 - .30 * g[0]); s = np.linspace(-.42, 0, 15) * (.7 + .6 * g[2]); th = th0 + s; la = cen[0] + r * sq * np.cos(th); lo = cen[1] + r * np.sin(th) / math.cos(math.radians(cen[0])) * 1.05; q, v = path_on(V, la, lo); w = ((s - s[0]) / -s[0]); ph = (th0 / (2 * math.pi)) % 1
        c = col(ph); L.append((q, w * v * (.45 + .5 * g[2]), 2.6 + 1.8 * g[4], c))
    return L
HI = (35., -161.)
def windcol(ph):                      # clockwise from north: 0 top, .25 east (California), .5 south, .75 west (Japan's side)
    cold, warm = np.array((150, 205, 255.)), np.array((255, 146, 112.)); k = .5 - .5 * math.cos(2 * math.pi * (ph - .25)); return tuple(cold * (1 - k) + warm * k)
def arrow(im, V, P, col, a, u=1., w=15):
    from scipy.interpolate import PchipInterpolator
    s = np.linspace(0, 1, len(P)); q = np.linspace(0, max(u, .02), 70); la, lo = PchipInterpolator(s, [p[0] for p in P])(q), PchipInterpolator(s, [p[1] for p in P])(q); xy, v = path_on(V, la, lo); L = [(xy, np.linspace(.15, 1, 70) * v, w, col)]; (x0, y0), (x1, y1) = xy[-6], xy[-1]; d = np.array([x1 - x0, y1 - y0]); d /= np.linalg.norm(d) + 1e-6; n = np.array([-d[1], d[0]]); e = np.array([x1, y1]) + d * 10
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.array([e + d * 34, e + n * 32 - d * 14, e - n * 32 - d * 14]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); strokes(im, L, 6, a); k = m[..., None].astype(f) / 255 * a; im *= 1 - k; im += k * A(*col)
# ---------- recut pieces (1 January 2027)
HOT = (255, 104, 72); FMTL = np.stack([MTL[:, 0], fold(MTL[:, 1])], 1); BEND = (34.85, -118.95); RAIL = [e for e in json.load(open(f"{HERE}/data/shinkansen.json")) if e[5] - e[4] < 30]
def line(im, v, L, col, w, a=1.):
    """A fault: dark bed, wide glow, strong colour, white-hot middle."""
    if a <= .01: return
    m = np.zeros((H, W), np.uint8); n = np.zeros((H, W), np.uint8)
    for l in L:
        if len(l) < 2: continue
        x, y, _ = v.xy(l[:, 0], l[:, 1]); q = [np.round(np.stack([x, y], 1) * 16).astype(np.int32)]; cv2.polylines(m, q, False, 255, w, cv2.LINE_AA, 4); cv2.polylines(n, q, False, 255, max(2, w // 3), cv2.LINE_AA, 4)
    b = box(m, 80)
    if b is None: return
    im, m, n = im[b], m[b].astype(f) / 255, n[b].astype(f) / 255; g = lambda s: cv2.GaussianBlur(m, (0, 0), s)[..., None]; c = A(*col); im *= 1 - np.clip(g(16) * 2.4, 0, .6) * a; im += (g(26) * 1.5 + g(9) * .9) * c * a; im *= 1 - m[..., None] * a; im += m[..., None] * c * a; im *= 1 - n[..., None] * .8 * a; im += n[..., None] * 255 * .8 * a
def ring(im, x, y, r, a, w=5):
    if a <= .01: return
    Y, X = np.ogrid[:H, :W]; d = np.abs(np.hypot(X + .5 - x, Y + .5 - y) - r); q = (np.clip(w - d, 0, 1) * a)[..., None].astype(f); im *= 1 - q; im += q * 255
@lru_cache(None)
def _inset(x0=70, y0=1085, h=300):
    my = lambda la: np.degrees(np.log(np.tan(np.pi / 4 + np.radians(la) / 2))); k = h / (my(42.1) - my(32.4)); to = lambda la, lo: np.stack([x0 + (np.asarray(lo) + 124.6) * k, y0 + (my(42.1) - my(np.asarray(la))) * k], 1); m = np.zeros((H, W), np.uint8)
    for p in CA: cv2.fillPoly(m, [np.round(to(p[:, 0], p[:, 1]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    b = m.astype(f)[..., None] / 255; sh = np.clip(cv2.GaussianBlur(b[..., 0], (0, 0), 22)[..., None] * 1.1, 0, .6); L = []
    for S_, c, w in ((CA, ICEB, 4), (SAF, ICEB, 5), ([FMTL], HOT, 5)):
        m = np.zeros((H, W), np.uint8)
        for l in S_: cv2.polylines(m, [np.round(to(l[:, 0], l[:, 1]) * 16).astype(np.int32)], False, 255, w, cv2.LINE_AA, 4)
        L.append((m.astype(f)[..., None] / 255, c))
    return sh, b, L, to([BEND[0]], [BEND[1]])[0]
def inset(im, a, x0=70, y0=1085, h=300):
    """A little map of the whole state, no box: both faults, and a ring where we are."""
    if a <= .01: return
    sh, b, L, (x, y) = _inset(); im *= 1 - sh * a; im *= 1 - b * .75 * a; im += b * A(52, 62, 112) * .75 * a
    for m, c in L: im *= 1 - m * a; im += m * A(*c) * a
    ring(im, x, y, 34, a, 4); text(im, (x0 + 128, y0 + h + 36), "You are here", 40, PAPER, a, sh=1.)
def flip_text(im, s, y, size, col, a, k):
    """Words printed back to front (k=-1) that turn the right way (k=1)."""
    if a <= .01: return
    if k > .995: return text(im, (W / 2, y), s, size, col, a, face="Gloock-Regular", sh=.9)
    k = k if abs(k) > .03 else .03; lay = np.zeros((H, W), f); ft = font("Gloock-Regular", size); m = Image.new("L", (W, 260), 0); ImageDraw.Draw(m).text((W / 2, 130), s, font=ft, fill=255, anchor="mm", stroke_width=max(1, round(size * .013))); t0 = int(y - 130); lay[t0:t0 + 260] = np.asarray(m).astype(f) / 255; lay = cv2.warpAffine(lay, np.float32([[k, 0, (W - 1) / 2 * (1 - k)], [0, 1, 0]]), (W, H)); im *= 1 - np.clip(cv2.GaussianBlur(lay, (0, 0), 10) * 1.1, 0, .6)[..., None] * a; l = lay[..., None] * a; im *= 1 - l; im += l * A(*col)
def rail(im, V, u, a, t):
    """Japan's bullet train lines, running out from Tokyo as the map has them: folded. u: 0 to 1 of the way."""
    if u <= 0 or a <= .01: return
    R = u * 1590; m = np.zeros((H, W), np.uint8); E = np.array([e for e in RAIL if e[4] < R]); k = np.clip((R - E[:, 4]) / np.maximum(E[:, 5] - E[:, 4], .01), 0, 1); x0, y0, _ = V.xy(E[:, 0], fold(E[:, 1])); x1, y1, _ = V.xy(E[:, 0] + (E[:, 2] - E[:, 0]) * k, fold(E[:, 1] + (E[:, 3] - E[:, 1]) * k))
    for p in np.round(np.stack([x0, y0, x1, y1], 1) * 16).astype(int): cv2.line(m, tuple(map(int, p[:2])), tuple(map(int, p[2:])), 255, 7, cv2.LINE_AA, 4)
    m = m.astype(f) / 255; g = lambda s: cv2.GaussianBlur(m, (0, 0), s)[..., None]; c = A(255, 236, 190); im *= 1 - np.clip(g(8) * 2, 0, .7) * a; im += g(13) * A(255, 170, 70) * 1.9 * a; l = m[..., None] * a; im *= 1 - l; im += l * c
    if u < 1:
        for i in np.flatnonzero((E[:, 4] < R) & (E[:, 5] >= R)): dot(im, float(x1[i]), float(y1[i]), 9, (255, 214, 140), a)
    else:                             # trains keep running
        for j in range(6): s = (t * 210 + j * 265) % 1590; i = np.flatnonzero((E[:, 4] <= s) & (E[:, 5] > s)); [dot(im, float(x1[q]), float(y1[q]), 7, (255, 214, 140), a * .9) for q in i]
def pair(im, l, r, a, y=1372, size=92, sub=42):
    """Two big figures, one for each place. l, r: (figure, words under it, colour)."""
    for (n, s, c), x in ((l, 290), (r, 790)): text(im, (x, y), n, size, c, a, face="Gloock-Regular", sh=1.1); text(im, (x, y + 74), s, sub, c, a, sh=1.1)
# ---------- the film
def scene(t):
    X = M; V = view(t); th = page(t) if PG0 < t < X["right"] + 1.2 else 0.; flt = win(t, X["saf"] - .1, X["wine"] + .4, .7, .8); duo_ = win(t, X["wine"] - .3, X["size"] + .5, .7, .9); rl = win(t, X["size"] - .2, X["real"] + .6, .8, .8); nt = win(t, X["trains"] - .1, X["real"] + .5, .9, .7)
    dim = 1 - .5 * flt - .36 * duo_ * (1 - flt) - .30 * rl * (1 - duo_); veil = 1 - .52 * G.S(th, 1.2, 3.0) if t < X["right"] else .48 * (1 - ez(t, X["right"] + .12, X["right"] + 1.16)); lights = (.85 - .57 * float(G.S(V.px, 5000, 11000))) * (1 - .65 * max(flt, rl * .5)) * (1 - .9 * nt); im = V.ground(th, veil, dim * (1 - .38 * nt), lights); im *= 1 - .18 * max(flt, nt); im *= 1 - .46 * duo_ * np.clip((620 - YY) / 300, 0, 1)[..., None]      # the land darkens softly behind the titles
    spot(im, V, (1 - flt) * (1 - duo_) * (1 - nt)); im *= 1 - .50 * (1 - duo_) * (1 - .6 * max(flt, nt)) * (1 - G.S(YY, 330, 640).astype(f))[..., None]      # the top steps back softly so the words lead
    two = win(t, X["size"] - .1, X["trains"] + .1, .6, .5); apart = 14.2 * ez(t, X["size"] - .1, X["size"] + .7) * (1 - ez(t, X["trains"] - .5, X["trains"] + .3)); im *= 1 - .34 * two
    erm = win(t, X["trains"] + 1.6, X["real"] + .3, .9, .6)
    jf = win(t, X["mtl"] - .05, X["wine"] - .1, .7, .6); shape(im, V, CA, ICEB, (1 - .78 * jf) * (1 - .4 * flt - .3 * duo_ * (1 - flt)) * (1 - .25 * nt) * (1 - .4 * erm), .16 * (1 - .8 * max(flt, duo_)) * (1 - .7 * erm) + .52 * two)
    # California, and something back to front beside it
    out = X["front"] + 2.1
    if t < out + .7:
        g = 1 - ez(t, out - .2, out + .1)
        if V.k < .02: shape(im, V, JP, GOLD, g, .24, math.pi, 14.2); x, y, _ = pt(V, 40.3, -131.4); text(im, (x, y), "?", int(260 * (1 + .05 * math.sin(t * 3.4))), PAPER, g, face="Gloock-Regular", sh=1.)
    if out + .3 < t < PG0 + .01: shape(im, V, JP, GOLD, ez(t, out + .5, X["japan"] + .05), .26)
    if PG0 <= t < X["size"] - .1 or X["size"] - .1 <= t < X["real"] + .9:
        lit = 1. if t < X["saf"] else 1 - ez(t, X["saf"] - .9, X["saf"] + .2) + .5 * ez(t, X["wine"] - .2, X["wine"] + .6) * (1 - ez(t, X["size"] - .2, X["size"] + .4)) + win(t, X["size"] - .2, X["real"] + .8, .6, .5); lit = max(lit, two); shape(im, V, JP, GOLD, min(lit, 1) * (1 - .78 * nt), (.26 if t < X["saf"] else .05 if t < X["size"] - .1 else .05 + .15 * ez(t, X["size"] - .1, X["size"] + .6) * (1 - .6 * ez(t, X["trains"], X["trains"] + .6)) + .50 * two), th or math.pi, apart)
    a = 1 - ez(t, X["front"] - .12, X["front"] + .02); tw = word("twin", 0); text(im, (W / 2, 300), "California has", 128, PAPER, a, face="Gloock-Regular"); text(im, (W / 2, 440), "another twin.", int(140 * (1 + .16 * math.exp(-max(t - tw, 0) / .11) * (t >= tw))), ICEB, a, face="Gloock-Regular")
    b = ez(t, X["front"], X["front"] + .15) * (1 - ez(t, out + .35, out + .6)); text(im, (W / 2, 300), "It's just...", 122, PAPER, b, face="Gloock-Regular"); w = word("back", X["front"]); flip_text(im, "back to front.", 426, 122, GOLD, b * ez(t, w - .05, w + .08), -1 + 2 * ez(t, w + .30, w + .72))
    x, y, _ = pt(V, 37, 139); (V.k > .5 and 0 <= t - X["japan"] < 1.1) and ripple(im, x, y, t - X["japan"]); text(im, (W / 2, 330), "It's Japan.", int(164 * (1 + .25 * math.exp(-max(t - X["japan"], 0) / .1))), GOLD, win(t, X["japan"] - .02, X["fold"] - .1, .15, .3), face="Gloock-Regular")
    if X["japan"] - .1 < t < X["lat"] + 1:
        b = ez(t, X["fold"] - .2, X["fold"] + .1) * (1 - ez(t, X["lat"], X["lat"] + .4)); x, y, _ = pt(V, 30.5, 136.5); text(im, (max(x, 130), y + 34), "Japan", 58, GOLD, b, sh=1.); x, y, _ = pt(V, 30.5, -121.5); text(im, (min(x, W - 175), y + 34), "California", 52, ICEB, b, sh=1.)
    # the fold
    u = word("middle", X["fold"]); a = win(t, u - .55, X["right"] - .6, .5, .5)
    if a > .01:
        la = np.linspace(8, 63, 120); q, v = path_on(V, la, np.full(120, FOLD), 0., .004); n = max(2, int(120 * ez(t, u - .5, u + .1))); strokes(im, [(q[:n], v[:n], 8, (255, 224, 160))], 9, a); x, y, _ = pt(V, 16, FOLD); text(im, (x + 26, y), "170.75°W", 46, (255, 230, 176), a * ez(t, u - .1, u + .2) * (120 < x < 800), "lm", sh=1.)
    a = win(t, X["lat"] - .05, X["right"] - .5, .3, .4)
    if a > .01:
        lo0, lo1 = 140.9, fold(140.9); s = np.linspace(0, 1, 60); y = 37.8; left = path_on(V, np.full(60, y), lo0 + (FOLD + 360 - lo0) * s, th, .003); right = path_on(V, np.full(60, y), FOLD + (lo1 - FOLD) * s); strokes(im, [(left[0], left[1], 6, GOLD), (right[0], right[1], 6, ICEB)], 5, a * .95)
        for (q, v), c in ((left, GOLD), (right, ICEB)): x, y_ = q[0 if c == GOLD else -1]; dot(im, x, y_, 13, c, a)
        b = a * ez(t, X["dist"] - .05, X["dist"] + .25); x, y_ = left[0][30]; text(im, (x, y_ - 46), "48.3°", 50, GOLD, b * (1 - ez(t, X["lands"] - .5, X["lands"] - .1)), sh=1.); x, y_ = right[0][30]; text(im, (x, y_ - 46), "48.3°", 50, ICEB, b * (x < W - 60), sh=1.)
    if 0 <= t - X["right"] < 1.1: ripple(im, *pt(V, 37, -119.7)[:2], t - X["right"])
    u = word("top", X["right"]); b = win(t, X["right"], X["amaz"] - .05, .06, .2); pu = 1 + .22 * math.exp(-max(t - X["right"], 0) / .1); text(im, (W / 2, 306), "Bang", int(190 * pu), GOLD, b, face="Gloock-Regular", sh=1.); text(im, (W / 2, 448), "on top of California.", 98, PAPER, b * ez(t, u - .2, u), face="Gloock-Regular", sh=1.)
    head(im, (("And the similarities", PAPER), ("are amazing.", GOLD)), win(t, X["amaz"], X["saf"] - .1, .12, .25), 300, 106, 124)
    # the faults
    if jf > .01: o_ = im.copy(); shape(im, V, JP, GOLD, .82 * jf, .10, math.pi, 0., 4); k_ = np.clip((YY - 470) / 130, 0, 1)[..., None]; im *= k_; im += o_ * (1 - k_)      # Japan's own outline, clear of the words
    if X["saf"] - .1 < t < X["wine"] + .6:
        o = 1 - ez(t, X["wine"] - .15, X["wine"] + .45); s0 = 40.6 - 8.6 * ez(t, X["saf"] + .35, X["saf"] + 1.9); wd = 15 if V.px > 4300 else 13; line(im, V, [l[l[:, 0] > s0] for l in SAF if l[:, 0].max() > s0], ICEB, wd, o); n = int(len(FMTL) * ez(t, X["mtl"] + .45, X["mtl"] + 1.9)); line(im, V, [FMTL[:n]], HOT, wd, o * (n > 1)); c = o * (1 - ez(t, X["hundred"] - .1, X["hundred"] + .25))
        x, y, _ = pt(V, 36.4, -121.3); text(im, (x - 30, y + 90), "San Andreas", 50, ICEB, c * ez(t, X["mtl"] + .1, X["mtl"] + .4), sh=1.); x, y, _ = pt(V, 34.35, -115.4); text(im, (min(x, 930), y + 96), "Japan's", 50, HOT, c * ez(t, X["they"] - .15, X["they"] + .15), sh=1.)
        head(im, (("San Andreas", ICEB), ("Fault", ICEB)), win(t, X["saf"] + .5, X["mtl"] - .05, .25, .2), 300, 122, 126); head(im, (("Japan's longest", HOT), ("fault line", HOT)), win(t, word("japan's", X["mtl"]) - .05, X["they"] - .1, .2, .2), 292, 108, 116)
        b = win(t, X["they"], X["hundred"] - .05, .12, .25); text(im, (W / 2, 292), "They...", 128, PAPER, b, face="Gloock-Regular"); text(im, (W / 2, 426), "match?", 150, GOLD, b * ez(t, X["match"] - .02, X["match"] + .1), face="Gloock-Regular")
        head(im, (("Over 100 miles,", PAPER), ("within 10 miles", GOLD)), win(t, X["hundred"] + .05, X["cross"] - .05, .2, .2), 292, 112, 118); b = win(t, X["cross"], X["bend"] - .05, .12, .2); text(im, (W / 2, 292), "They cross.", 124, PAPER, b, face="Gloock-Regular"); text(im, (W / 2, 422), "Twice.", 140, GOLD, b * ez(t, X["twice"] - .02, X["twice"] + .1), face="Gloock-Regular")
        for la, lo, t0 in ((34.81, -118.88, X["cross"] + .25), (34.45, -117.88, X["twice"])): x, y, _ = pt(V, la, lo); pop(im, x, y, t, t0, PAPER, o * (1 - ez(t, X["bend"] - .1, X["bend"] + .2)), 19)
        head(im, (("They even bend in", PAPER), ("the same place!", GOLD)), win(t, X["bend"], X["wine"] - .3, .15, .25), 292, 104, 116); b = win(t, X["bend"] + .35, X["wine"] - .2, .3, .3); inset(im, b); x, y, _ = pt(V, *BEND); ring(im, x, y, 118 + 90 * (1 - ez(t, X["bend"] + .3, X["bend"] + .75)), b); text(im, (x + 140, y - 62), "Tejon Pass", 48, PAPER, b, "lm", sh=1.)
    # next door
    n = X["wine"]; e = X["sf"] - .05
    if n - .1 < t < e + .3: duo(im, t, V, (35.63, -120.69), (35.66, fold(138.73)), n + .45, X["next"] + .05, e + .1, (P_["paso"], "Paso Robles", ICEB), (P_["katsunuma"], "Katsunuma, Japan", GOLD), (("Paso Robles", -40, 40, "rm"), ("Katsunuma", 40, 40, "lm")))
    b = win(t, n, e, .15, .25); text(im, (W / 2, 282), "Japan's wine country?", 98, PAPER, b, face="Gloock-Regular"); text(im, (W / 2, 396), "Next door to California's.", 82, GOLD, b * ez(t, X["next"] - .02, X["next"] + .12), face="Gloock-Regular")
    # SoMa, Soma
    n = X["sf"]; s = X["soma"]; e = X["tokyo"] - .05
    if n + .4 < t < e + .2: duo(im, t, V, (37.7772, -122.4111), (37.7967, fold(140.9197)), n + 1.15, s if t > s - .1 else X["beside"] + .9, e + .1, (GG, "San Francisco", ICEB), (RIDE if t > s - .1 else None, "Soma, Japan" if t > s - .1 else "?", GOLD), (("SoMa", -36, 40, "rm"), ("Soma" if t > s - .1 else "", 36, -36, "lm")), (None, "?", GOLD) if t > s - .1 else None)
    text(im, (W / 2, 320), "Soma.", 176, GOLD, win(t, s - .02, e, .06, .2), face="Gloock-Regular")
    # the zebra crossing
    n = X["tokyo"]; h = word("hearst", X["hearst"]) - .05; z = X["zeb"]; c = X["actual"]; e = X["size"] - .1
    if n + .5 < t < e + .3:
        nowq = z - .02 <= t; cr = t > c - .05; b0 = word("busiest", n) - .05; sw = X["also"] - .05
        duo(im, t, V, SHIB, SSIM, b0, c - .03 if cr else z if nowq else h, e + .1, ((">stripes",) if t > sw else (">shibuya",), "Shibuya, Tokyo", GOLD), ((">cross",) if cr else (">herd",) if nowq else POOL, "Zebras" if nowq else "Hearst Castle", ICEB), (("Tokyo", -40, -26, "rm"), ("San Simeon", 40, 36, "lm")), ((">herd",), "Zebras", ICEB, z) if cr else (POOL, "Hearst Castle", ICEB, h) if nowq else None, sw if t > sw else None)
    head(im, (("The busiest", GOLD), ("zebra crossing on Earth", GOLD)), win(t, word("busiest", n) - .05, X["also"] - .1, .2, .2), 282, 84, 106); b = win(t, z - .02, c - .05, .06, .1); text(im, (W / 2, 320), "A lot of zebras.", 142, ICEB, b, face="Gloock-Regular"); text(im, (W / 2, 320), "Crossing.", 172, ICEB, win(t, c - .03, e, .08, .2), face="Gloock-Regular")
    # nearly the same
    n = X["size"]; e = X["econ"]; r = X["trains"]; B = word("bullet", r); O = X["ok"] - .72; end = X["real"] - .05; jp, ca = "Japan", "California"
    head(im, (("Nearly the", PAPER), ("same size", GOLD)), win(t, n + .15, e - .03, .2, .15), 292, 122, 124); pair(im, ("146,000", "square miles", GOLD), ("164,000", "square miles", ICEB), win(t, n + .45, e, .25, .15)); head(im, (("Nearly the same", PAPER), ("size economy", GOLD)), win(t, e, r - .05, .15, .2), 292, 116, 122); pair(im, ("$4.0 trillion", "2024", GOLD), ("$4.1 trillion", "2024", ICEB), win(t, e + .3, r, .2, .2), size=78)
    if r - .1 < t < end + .5:
        rail(im, V, ez(t, r + .2, r + 1.75), 1 - ez(t, end - .1, end + .35), t); head(im, (("Nearly the same", PAPER), ("bullet trains", GOLD)), win(t, r, X["ok"] - .06, .15, .08), 292, 116, 122); text(im, (W / 2, 320), "OK.", 176, PAPER, win(t, X["ok"] - .01, X["maybe"] - .03, .05, .05), face="Gloock-Regular"); head(im, (("Maybe not", PAPER), ("the trains.", PAPER)), win(t, X["maybe"] - .02, end, .06, .2), 292, 128, 132)
        b = 1 - ez(t, end - .25, end); text(im, (290, 1372), "1,800 miles", 84, GOLD, b * ez(t, B + .1, B + .3), face="Gloock-Regular", sh=1.1); text(im, (290, 1446), "since 1964", 42, GOLD, b * ez(t, B + .1, B + .3), sh=1.1); text(im, (790, 1372), "0 miles", int(96 * (1 + .45 * math.exp(-max(t - O, 0) / .11))), ICEB, b * ez(t, O, O + .06), face="Gloock-Regular", sh=1.1); text(im, (790, 1446), "so far", 42, ICEB, b * ez(t, X["ok"] - .2, X["ok"]), sh=1.1)
    b = win(t, n + .3, end, .3, .3); text(im, (290, 1296), jp, 46, GOLD, b, sh=1.1); text(im, (790, 1296), ca, 46, ICEB, b, sh=1.1)
    # the real connection
    n = X["real"]; e = X["cookie"]; a = win(t, n + .3, e + .1, .4, .3); head(im, (("But the connection", PAPER), ("is real.", GOLD)), win(t, n, X["most"] - .02, .15, .2), 282, 100, 120); head(im, (("More Japanese Americans", PAPER), ("than any other state", ICEB)), win(t, X["most"], e - .05, .2, .2), 282, 82, 108)
    if a > .01:
        for j, (nm, la, lo, dx, dy, sd) in enumerate((("San Francisco", 37.785, -122.43, 40, -40, "lm"), ("San Jose", 37.349, -121.895, 58, 30, "lm"), ("Los Angeles", 34.05, -118.24, 44, -30, "lm"))): x, y, _ = pt(V, la, lo); t0 = X["most"] + .2 + .45 * j; q = ez(t, t0, t0 + .3) * a; lantern(im, x + (-15, 17, 0)[j], y + (-22, 22, 0)[j], q, t + j); text(im, (x + dx, y + dy), nm, 46, PAPER, q, sd, sh=1.)
    # the cookie
    n = X["cookie"]; e = X["king"] - .05; a = win(t, n + .45, e + .1, .3, .2)
    if a > .01: x, y, _ = pt(V, 37.77, -122.43); card(im, FORT, 540, 782, 900, 580, GOLD, "", a, (x, y), (t - n) / 4); text(im, (540, 1036), "Began in Japan. Took off in California." if t > X["took"] - .05 else "Began in Japan.", 38, GOLD, a * ez(t, word("japan", n) - .1, word("japan", n) + .1), sh=1.); dot(im, x, y, 19, ICEB, a); text(im, (x + 40, y + 34), "San Francisco", 46, ICEB, a, "lm", sh=1.)
    b = win(t, n + .15, e, .2, .2); text(im, (W / 2, 282), "The fortune cookie?", 102, PAPER, b, face="Gloock-Regular"); q = word("japan", n); text(im, (W / 2, 398), "Japanese.", 112, GOLD, b * ez(t, q - .02, q + .12), face="Gloock-Regular")
    # the Wine King
    n = X["king"]; s = X["son"]; tw = X["tweed"]; e = X["print"] - 1.5; shape(im, V, JP, GOLD, ez(t, e + .25, e + .75), .26, math.pi); a = win(t, n + .6, e + .1, .3, .3)
    if a > .01:
        x, y, _ = pt(V, 38.49, -122.71)
        if t < s + .3: card(im, None, 540, 800, 620, 660, GOLD, "", a, (x, y)); text(im, (540, 800), "?", 340, GOLD, a * (1 - ez(t, s - .05, s + .1)), face="Gloock-Regular")
        k = ez(t, tw - .15, tw + .9); nn, cx, cy, ww = P_["nagasawa"]; q = a * ez(t, s - .04, s + .16); card(im, (nn, 895 + (cx - 895) * k, 800 + 260 * k, 900 + 620 * k), 540, 800, 620, 660, GOLD, "Kanaye Nagasawa", q, (x, y)); dot(im, x, y, 16, GOLD, a); text(im, (x + 44, y + 10), "Santa Rosa", 46, PAPER, a, "lm", sh=1.)
    text(im, (W / 2, 312), "The Wine King", 124, GOLD, win(t, n + .1, X["who"] - .03, .2, .1), face="Gloock-Regular"); head(im, (("helped put California", PAPER), ("wine on the map?", GOLD)), win(t, X["who"], s - .04, .12, .1), 262, 98, 112); text(im, (W / 2, 312), "A samurai's son.", 118, PAPER, win(t, s - .02, tw - .05, .08, .12), face="Gloock-Regular"); b = win(t, tw - .02, X["school"] - .04, .08, .12); text(im, (W / 2, 262), "In tweed,", 116, PAPER, b, face="Gloock-Regular"); text(im, (W / 2, 374), "with a Scottish accent.", 88, GOLD, b * ez(t, X["scot"] - .02, X["scot"] + .12), face="Gloock-Regular"); head(im, (("Well... he did go to", PAPER), ("school in Aberdeen.", GOLD)), win(t, X["school"], e, .12, .25), 262, 98, 112)
    return im
GG, RIDE, POOL = (">gate",), ("riders", 1330, 720, 1150), ("pool", 954, 640, 1040); SHIB, SSIM = (35.6595, fold(139.7005)), (35.6439, -121.1892); FORT = ("fortune", 1700, 1250, 2500)
def gcircle(p, q, s):
    v = lambda a: np.array([math.cos(math.radians(a[0])) * math.cos(math.radians(a[1])), math.cos(math.radians(a[0])) * math.sin(math.radians(a[1])), math.sin(math.radians(a[0]))]); a, b = v(p), v(q); w = math.acos(a @ b); r = (np.sin((1 - s) * w)[:, None] * a + np.sin(s * w)[:, None] * b) / math.sin(w); return np.degrees(np.arcsin(r[:, 2])), np.degrees(np.arctan2(r[:, 1], r[:, 0]))
def lantern(im, x, y, a, t):
    """A small paper lantern, alight."""
    if a <= .01: return
    y = y - 4 + 2 * math.sin(t * 2); d = np.hypot(XX - x, YY - y); im += (np.exp(-(d / 46) ** 2) * (.85 + .1 * math.sin(t * 3)) * a)[..., None] * A(255, 132, 66) * .42; q = 4; w, h = 34, 44; m = Image.new("L", (90 * q, 110 * q), 0); g = ImageDraw.Draw(m); g.ellipse(((45 - w / 1.55) * q, (55 - h / 1.7) * q, (45 + w / 1.55) * q, (55 + h / 1.7) * q), fill=255); m = np.asarray(m.resize((90, 110), Image.LANCZOS)).astype(f) / 255; Y, X = np.mgrid[:110, :90].astype(f); c = A(255, 226, 170) - ((np.hypot(X - 45, (Y - 55) * .8) / 26) ** 2)[..., None].clip(0, 1) * A(6, 96, 104); c *= (1 - .22 * (np.abs(((Y - 55) % 11) - 5.5) < .9))[..., None]
    x0, y0 = int(round(x - 45)), int(round(y - 55))
    if x0 < 0 or y0 < 0 or x0 + 90 > W or y0 + 110 > H: return
    k = m[..., None] * a; r = im[y0:y0 + 110, x0:x0 + 90]; r *= 1 - k; r += k * c
    for dy in (-29, 26): q = im[int(y + dy):int(y + dy) + 6, int(x - 10):int(x + 10) + 1]; q *= 1 - a; q += a * A(52, 26, 34)
P_ = json.load(open(f"{HERE}/data/photos.json")) if os.path.exists(f"{HERE}/data/photos.json") else {}; P_ = {k: P_.get(k) for k in "katsunuma paso akita sacrice sushi napa whisky somasf soma shibuya hearst zebra zebra2 nagasawa osaka mojave".split()}
END = M["its"] + .1
def frame(t):
    im = scene(t); d = t - M["right"]
    if 0 <= d < .6: q = math.exp(-d / .13); im += 70 * math.exp(-d / .07); im = cv2.warpAffine(im, np.float32([[1, 0, 16 * q * math.sin(d * 74)], [0, 1, 24 * q * math.cos(d * 61)]]), (W, H), borderMode=cv2.BORDER_REFLECT)      # it lands with a bump
    caption(im, t); brand(im); g = np.random.default_rng(int(t * FPS)).normal(0, 1.5, (H // 2, W // 2, 1)).astype(f); im += cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]; return np.clip(im, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    cv2.setNumThreads(3)
    if sys.argv[1] == "--one":
        Image.fromarray(frame(float(sys.argv[3]))).save(sys.argv[2], quality=93)
    if sys.argv[1] == "--stills":
        o = [cv2.resize(frame(float(t)), (540, 960), interpolation=cv2.INTER_AREA) for t in sys.argv[3:]]; Image.fromarray(np.hstack(o)).save(sys.argv[2], quality=92)
    if sys.argv[1] in ("--part", "--range"):      # --range first last OUT.mp4: just those frames
        import imageio_ffmpeg
        i, n = int(sys.argv[2]), int(sys.argv[3]); N = round(END * FPS); a, b = (N * i // n, N * (i + 1) // n) if sys.argv[1] == "--part" else (i, n)
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k / FPS).tobytes()); print(k, flush=True)
        p.stdin.close(); assert p.wait() == 0
