"""film.py: "A big red bridge. Very steep hills. San Francisco? Nope. Lisbon." Portugal slides along its own latitude onto California.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
V = os.environ.get("START", "a")          # a: the riddle start; b: "Lisbon has a twin", as the Italy film opens
M = json.load(open(f"{HERE}/data/marks_{V}.json")); WORDS = json.load(open(f"{HERE}/data/words_{V}.json", encoding="utf-8")); SL = -113.301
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
        if (w in ("know", "than", "lands", "built", "sits") or w == "thousand" and left(b) > 1) or re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") and w != "coast,"  or len(cur) >= 4 and w.lower() not in ("for", "as", "a", "the", "from", "an", "in", "of", "to", "and", "half", "behind", "than", "three", "one", "those,") and left(b) >= 3 and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(M["sf"] - .1, M["apart"] - .1) if V == "a" else (0, M["slide"] - .1), (0, M["hook"] + .5), (M["er"] - .1, M["other"] - .1), (M["grey"] - .1, M["match"] - .1), (word("umm") - .1, M["karl_end"] + .1)]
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
# ---------- filmed clips (clips/use, cut by clips.sh; they stay on this PC, so runners leave those stretches black)
CLIPS = os.path.isdir(f"{HERE}/clips/use"); _cap = {}
def clip(n, u):
    """The clip's frame u seconds in; holds its last frame."""
    k = max(int(round(u * 30)), 0); c = _cap.get(n)
    if c is None: v = cv2.VideoCapture(f"{HERE}/clips/use/{n}.mp4"); assert v.isOpened(), n; c = _cap[n] = [v, -1, None, int(v.get(cv2.CAP_PROP_FRAME_COUNT))]
    k = min(k, c[3] - 1)
    if k != c[1]:
        if k != c[1] + 1: c[0].set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, m = c[0].read(); assert ok, (n, k); c[1], c[2] = k, m[..., ::-1].astype(f)
    return c[2]
def shot(n, u, push=0., g=(.42, .55)):
    """A clip filling the screen, with a slow push in, shaded a little behind the words."""
    p = clip(n, u)
    if push: z = 1 + push * u; p = cv2.warpAffine(p, np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    Y = np.arange(H, dtype=f)[:, None, None]; return np.clip(p * (1 - g[0] * np.exp(-((Y - 330) / 280) ** 2)) * (1 - g[1] * np.exp(-((Y - 1520) / 210) ** 2)), 0, 255)
def pair(a, b, da=0., db=0.):
    """Two clips, one above the other, each filling the width; da and db slide them sideways."""
    im = np.zeros((H, W, 3), f) + A(20, 18, 40)
    for i, (p, d) in enumerate(((a, da), (b, db))):
        for q, d in (p if isinstance(p, list) else [(p, d)]):
            d = int(round(d)); x0, x1 = max(d, 0), min(W + d, W)
            if x1 > x0: im[i * 960:i * 960 + 960, x0:x1] = q[:, x0 - d:x1 - d]
    im[957:963] = A(20, 18, 40); Y = np.arange(H, dtype=f)[:, None, None]; return im * (1 - .45 * np.exp(-((Y - 290) / 200) ** 2)) * (1 - .40 * np.exp(-((Y - 1520) / 170) ** 2))
# ---------- the riddle
if V == "a": C_ST, C_SU, C_Q, C_NO, C_SL = word("very") - .12, word("and") - .12, M["sf"] - .14, M["lisbon"] - .16, word("shockingly") + .12
else: C_NO = M["slide"] - .42
@lru_cache(None)
def dusk():
    y = np.linspace(0, 1, H, dtype=f)[:, None, None]; k = np.clip(y / .42, 0, 1); return A(1.02, .86, .74) * (1 - k) + A(1.20, .98, .70) * k
def golden(im):
    """Late sun over the same clip: warm light, strongest at the horizon."""
    l = im.mean(2, keepdims=True); g = (im * .62 + l * .38) * dusk(); return np.clip((g - 118) * 1.10 + 136, 0, 255)
def hook(t):
    if V == "b": return twins(t)
    if t < C_Q:
        im = golden(shot("br1", t, .02)) if t < C_ST else shot("hill", t - C_ST, .035) if t < C_SU else shot("ride", t - C_SU, .05) if t < C_SL else shot("slap", t - C_SL, 0, (.12, .5))
        title(im, (("Where am I?", PAPER),), 1 - ez(t, C_SL - .05, C_SL + .1), 330, 150); return im
    im = shot("br2", t - C_Q, .015, (.35, .5)); n = word("nope") - .04; k = ez(t, C_Q, C_Q + .2); title(im, (("San Francisco?", GOLD if t < n else (206, 206, 214)),), k, 300, 140)
    e = ez(t, n, n + .16)
    if e > 0: w = 470; lay = np.zeros((H, W), np.uint8); cv2.line(lay, (int((W / 2 - w) * 16), 312 * 16), (int((W / 2 - w + 2 * w * e) * 16), int((312 - 14 * e) * 16)), 255, 13, cv2.LINE_AA, 4); m = lay.astype(f)[..., None] / 255; im *= 1 - m; im += m * A(255, 92, 72); title(im, (("Nope.", PAPER),), e, 452, 130)
    return im
def twins(t):
    """The Italy film's opening: two coasts at one scale and one latitude, a question mark, and an outline that slides across."""
    z = .40 - .035 * ez(t, 0, C_NO) - .006 * math.sin(t); hf = lambda lo: G.Cam(39.5, lo, z, 42, 1050, 0); ca, cb = hf(-9.6), hf(-9.6 + SL); gu, an = M["guess"], M["lisbon"] - .06; nw = ez(t, an, an + .25)
    a = earth(t, ca); portugal(a, ca, 0.); b = earth(t, cb); paint(b, cb, "ca", BLUE, .30 * nw); line(b, cb, shape("ca"), IC, .95 * nw, 3)
    im = np.empty_like(a); im[:, :W // 2] = a[:, 270:810]; im[:, W // 2:] = b[:, 270:810]; im *= 1 - np.exp(-((np.arange(W, dtype=f) - W / 2) / 5) ** 2)[None, :, None] * .9; scrim(im, 330, 270, .62)
    u = glide(t, M["hook"] + .9, word("and") + .9); k = win(t, M["hook"] + .8, an, .25, .3) * .95; g = np.zeros_like(im); line(g, ca, shape("pt"), IC, 1, 4); g = cv2.warpAffine(g, np.float32([[1, 0, -270 + 540 * u], [0, 1, 0]]), (W, H)); m = np.clip(g.max(2, keepdims=True) / 255, 0, 1) * k; im *= 1 - m * .75; im += g * k
    x, y, _ = ca.project(*LIS); dot(im, x - 270, y, 10, GOLD, 1); text(im, (x - 296, y + 4), "Lisbon", 44, GOLD, 1, "r", sh=1.); x, y, _ = cb.project(*SF); dot(im, x + 270, y, 10 + 2 * math.sin(t * 5), COLD, 1); text(im, (x + 246, y - 8), "San", 42, COLD, nw, "r", sh=1.); text(im, (x + 246, y + 40), "Francisco", 42, COLD, nw, "r", sh=1.)
    text(im, (270, 1390), "Portugal", 62, GOLD, 1, face=T, sh=1.); text(im, (810, 1390), "Its twin", 62, COLD, 1 - nw, face=T, sh=1.); text(im, (810, 1390), "California", 62, COLD, nw, face=T, sh=1.)
    q = 1 + .10 * math.sin(t * 5.2) + .35 * win(t, gu, an, .3, .2); text(im, (655, 830), "?", int(round(210 * q)), COLD, 1 - ez(t, an - .1, an + .1), face=T, sh=1.)
    k = 1 - ez(t, gu - .12, gu + .06); text(im, (W / 2, 290), "Lisbon", 190, GOLD, k, face=T, sh=1.); text(im, (W / 2, 430), "has a twin.", 112, PAPER, k, face=T, sh=1.); text(im, (W / 2, 538), "5,680 miles away", 70, COLD, k * ez(t, word("and") - .05, word("and") + .2), face=T, sh=1.)
    title(im, (("Can you guess", PAPER), ("where it is?", GOLD)), win(t, gu, an + .05, .2, .12), 300, 124, 128); title(im, (("San Francisco!", COLD),), ez(t, an, an + .15), 340, 150); return im
# ---------- Portugal goes west
GO, LAND = word("slide") - .1, word("california") + .55; FITS, NEAT = word("fits") - .1, word("perfectly") - .06; NAPA = M["napa"] - .1; WINE, CORK, PAIR = word("wine", M["napa"]) - .1, word("portugal", M["napa"]) - .1, word("napa", word("because") - .1) - .14
def travel(t):
    s = SL * glide(t, GO, LAND); c0 = C_NO; ap = M["apart"] if V == "a" else c0 - 2.; near_ = ((c0, 38.75, -9.2, .115), (ap - .15, 39.7, -8.9, .33), (ap + 1.9, 38, -65.8, 1.80)) if V == "a" else ((c0, 38, -65.4, 1.62),)
    la, lo, z = path((*near_, (GO, 38, -67, 1.78), ((GO + LAND) / 2, 39.5, -78, 1.12), (LAND, 39.2, -121.3, .44), (NEAT, 39.4, -121.3, .40), (NAPA + .1, 39.2, -121.5, .385), (WINE, 38.45, -122.35, .165), (CUTS[1] + .3, 38.42, -122.35, .150)), t); cam = G.Cam(la, lo, z, 42, 1060 + 130 * ez(t, WINE - .4, WINE + .7), 0); im = earth(t, cam)
    k = win(t, ap + .2, LAND + .3, .6, .5); strokes(im, [(p, [.9] * len(p), 3, (255, 214, 140)) for p in seg(cam, 38.72, -128, -9.14, 260)], 5, k * .75)
    c = ez(t, GO, LAND - .5); paint(im, cam, "ca", BLUE, .30 * c); line(im, cam, shape("ca"), IC, c * .95, 3)
    if t > GO: line(im, cam, shape("pt"), COLD, .55 * (1 - ez(t, LAND - .6, LAND)), 2)
    mv = math.sin(math.pi * min(max((t - GO) / (LAND - GO), 0), 1)); portugal(im, cam, s, ez(t, c0 + .15, c0 + .75), .80 - .22 * ez(t, WINE - .6, WINE + .2), mv); line(im, cam, shape("ca"), IC, .8 * ez(t, LAND - .3, LAND + .2), 3); scrim(im, 330, 260, .62)
    sfa = ez(t, ap + .7, ap + 1.1); P = cam.project(LIS[0], LIS[1] + s); Q = cam.project(*SF); near = ez(t, LAND - .8, LAND)
    far = win(t, ap + .3, GO + .5, .5, .4); wide = win(t, ap + .7, LAND - .9, .4, .5); pin(im, P[:2], "Lisbon", "l", GOLD, float(P[2]) * (1 - far)); dot(im, *P[:2], 11, GOLD, far); text(im, (P[0] - 30, P[1] - 44), "Lisbon", 46, GOLD, far, "r", sh=1.)
    pin(im, Q[:2], "San Francisco", "r", COLD, near * Q[2], 30, 44); dot(im, *Q[:2], 11, COLD, wide * Q[2]); text(im, (max(Q[0] - 8, 60), Q[1] - 44), "San Francisco", 46, COLD, wide * Q[2], "l", sh=1.)
    if t < ap: title(im, (("Lisbon.", GOLD),), win(t, c0 + .05, ap - .02, .15, .2), 360, 190)
    title(im, (("5,680 miles apart", PAPER),), (V == "a") * win(t, ap + .6, GO + .05, .25, .2), 320, 116); text(im, (W / 2, 416), "9,140 km", 50, PAPER, (V == "a") * win(t, ap + .6, GO + .05, .25, .2), sh=1.)
    title(im, (("Now slide Portugal", PAPER), ("straight across...", GOLD)), win(t, GO, FITS, .25, .2), 290, 108); mo = M["more"] - .1; title(im, (("It fits.", PAPER),), win(t, FITS, mo, .15, .2), 300, 140); title(im, (("Perfectly!", GOLD),), win(t, NEAT, mo, .12, .2), 440, 140); title(im, (("And the similarities", PAPER), ("continue...", GOLD)), win(t, mo, NAPA + .12, .2, .15), 280, 108)
    title(im, (("Lisbon lands in", PAPER), ("Napa wine country.", GOLD)), win(t, NAPA + .1, PAIR + .05, .25, .2), 280, 108)
    L, R = CX; b = CUTS[1] + .3
    if t > PAIR:
        a0, a1 = win(t, PAIR, b, .3, .2), win(t, CORK, b, .25, .2); u = (t - PAIR) / (b - PAIR); card(im, ("wine", 1700, 1050, 2350), L, 755, CW, CHH, COLD, "Napa", a0, Q[:2] if False else P[:2], u); card(im, ("corks", 1000, 760, 1180), R, 755, CW, CHH, GOLD, "Portugal", a1, P[:2], u)
        title(im, (("Napa makes the wine.", COLD),), a0, 270, 100); title(im, (("Portugal, the corks.", GOLD),), a1, 385, 100); dot(im, *P[:2], 11, GOLD, 1)
    if 0 < t - LAND < 1.2: g = t - LAND; x, y, _ = cam.project(39.6, -121.4); rr = 60 + 620 * g ** .6; yy, xx = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(xx - x, yy - y) - rr) / (24 + 50 * g)) ** 2) * 80 * (1 - ez(g, 0, 1.15)))[..., None] * A(1, .80, .56)
    return im
# ---------- two panels, one above the other
PW, PH2, PY = 1040, 460, (450, 930)
def bridges(t):
    c0 = CUTS[1]; u = t - c0; tw, co, lk, bu, no, ot, gr = word("they're", M["bridge"]) - .1, word("same", M["bridge"]) - .1, word("look", M["bridge"]) - .15, word("so", M["bridge"] + 1) - .1, M["er"] - .05, word("other", M["other"]) - .15, M["grey"] - .05
    e = glide(t, ot, ot + .6); low = [(clip("gold", u), -W * e)] if e < 1 else []
    if e > 0: low.append((clip("bay", t - ot), W * (1 - e)))
    im = pair(clip("top", u), low); text(im, (60, 900), "Lisbon", 44, PAPER, 1, "l", sh=1.); text(im, (W - 60 - W * e, 1030), "Golden Gate Bridge", 44, PAPER, 1 - e, "r", sh=1.); text(im, (W - 60 + W * (1 - e), 1030), "Bay Bridge", 44, PAPER, e, "r", sh=1.)
    title(im, (("The bridges...", PAPER),), win(t, c0 + .1, co, .2, .15), 250, 116); title(im, (("They're twins!", GOLD),), win(t, tw, co, .12, .15), 382, 140)
    title(im, (("Same colour.", ORANGE),), win(t, co, bu, .12, .15), 250, 128); title(im, (("Same look.", GOLD),), win(t, lk, bu, .12, .15), 382, 128)
    title(im, (("Same builders?", GOLD),), win(t, bu, no, .15, .08), 320, 140); title(im, (("Nope.", PAPER),), win(t, no, ot + .1, .06, .15), 320, 190); title(im, (("The other bridge.", PAPER),), ez(t, ot + .15, ot + .35), 250, 124); title(im, (("The grey one.", (206, 214, 224)),), ez(t, gr, gr + .10), 382, 134); return im
# ---------- the weather, twice
RAIN = dict(Lisbon=[95.9, 71.2, 66.7, 63.4, 50.7, 13.4, 2.9, 5.0, 35.9, 102.9, 114.6, 100.0], SF=[25.4 * v for v in (4.40, 4.37, 3.15, 1.60, .70, .20, .01, .06, .10, .94, 2.60, 4.76)])
CL, HI, WN = M["match"] - .2, word("because", M["match"]) - .1, M["wind"] - .15
def weather(t):
    import wx
    return mixf(lambda: wx.rains(t), lambda: wx.seas(t), ez(t, WN, WN + .35))
# ---------- the beach, the fog, and Karl
def beach(t):
    a = word("and", M["beach"]) - .1; be = word("gorgeous") - .1
    if t >= M["sard"] - .12: return sardines(t)
    if t < a: u = t - CUTS[3]; im = pair(clip("guinw", u), clip("bch", u)); title(im, (("Gorgeous beaches.", PAPER),), ez(t, be, be + .25), 300, 124); text(im, (60, 900), "Guincho, near Lisbon", 44, PAPER, 1, "l", sh=1.); text(im, (W - 60, 1030), "San Francisco", 44, PAPER, 1, "r", sh=1.); return im
    im = shot("suits", t - a, 0, (.40, .5)); title(im, (("You definitely", PAPER), ("need a wetsuit.", GOLD)), ez(t, a, a + .2), 270, 118, 128); return im
def sardines(t):
    """Cold water, sardines, Portugal's tins, the war, California's canneries, and who was packing there."""
    s0, sa, ti, wa, ca, wh, tn, po, an = M["sard"] - .12, word("sardines") - .04, M["tins"] - .12, M["war"] - .12, word("california", M["war"]) - .12, word("whole", M["war"]) - .1, word("just", M["war"]) - .08, M["port"] - .12, word("the", M["port"]) - .06
    if t < sa: im = shot("ride2", t - s0, 0, (.42, .5)); title(im, (("Guess what else", PAPER), ("loves cold water?", COLD)), ez(t, s0 + .15, s0 + .35), 290, 116, 124); return im
    if t < ti: im = shot("fish", t - sa, .03, (.55, .5)); title(im, (("Sardines.", GOLD),), 1, 380, 200); return im
    if t < wa: im = full("tins", 960, 926, 1040 - 14 * (t - ti), (.62, .60)); title(im, (("Portugal tinned them", PAPER), ("for the world.", GOLD)), ez(t, ti, ti + .2), 290, 112, 124); return im
    if t >= an: im = shot("hill2", t - an, .02, (.5, .5)); title(im, (("The Portuguese!", GOLD),), 1, 350, 140); return im
    e = glide(t, ca, ca + .55); k = t - ca; can = lambda: cv2.resize(pic("cannery", 1515, 1896 - (1984 - 9 * k) * 914 / 2160, 1984 - 9 * k, W, 914), (W, 960), interpolation=cv2.INTER_CUBIC)
    if t >= po: im = pair(pic("pack", 590, 324, 715 - 8 * (t - po), W, 960), can()); text(im, (60, 900), "A sardine cannery, 1899", 40, PAPER, 1, "l", sh=1.); text(im, (W - 60, 1024), "Cannery Row, Monterey", 44, PAPER, 1, "r", sh=1.); title(im, (("Guess who helped", PAPER), ("to pack them?", GOLD)), ez(t, po, po + .15), 250, 118, 128); return im
    low = [(pic("tins", 960, 926, 1300, W, 960), -W * e)] if e < 1 else []
    if e > 0: low.append((can(), W * (1 - e)))
    im = pair(pic("army", 640, 505, 1010 - 10 * (t - wa), W, 960), low); text(im, (60, 900), "US Army canteen, France", 40, PAPER, 1, "l", sh=1.); text(im, (W - 60 - W * e, 1024), "Portugal", 44, PAPER, 1 - e, "r", sh=1.); text(im, (W - 60 + W * (1 - e), 1024), "Cannery Row, Monterey", 44, PAPER, e, "r", sh=1.)
    title(im, (("Then the First World War", PAPER), ("cut off the sardines.", GOLD)), win(t, wa, ca + .1, .15, .15), 250, 100, 118); title(im, (("So: a whole street...", PAPER),), ez(t, wh - .3, wh - .1), 250, 116); title(im, (("to tin its own.", GOLD),), ez(t, tn, tn + .1), 382, 130); return im
FL, PA, NA, VA, SQ, RE, KA = word("cold", word("colder") + .3) - .15, M["part"] - .12, M["names"] - .15, M["vasco"] - .10, M["square"] - .10, M["rev"] - .10, M["karl"] - .15
def karl(t):
    """Fog, the one difference, three grand Lisbon names, and then San Francisco's."""
    U, K, TH = word("umm") - .05, word("karl") - .03, word("three", M["foll"]) - .08
    def sea(): import wx; return wx.seas(t, True)
    def pour(): im = shot("fogb", t - FL, .012, (.35, .45)); title(im, (("Summer fog.", PAPER),), ez(t, FL + .1, FL + .4), 320, 130); return im
    def names(): im = shot("wide", t - NA, .012, (.50, .5)); e = word("great", word("great") + .3) - .15; title(im, (("Lisbon names things after", PAPER),), ez(t, NA + .2, NA + .4), 250, 84); title(im, (("great people...", GOLD),), ez(t, word("great") - .1, word("great") + .1), 366, 112); title(im, (("great events.", GOLD),), ez(t, e, e + .15), 486, 112); return im
    def part():                                                # the two halves really do part company
        g = ez(t, NA, NA + .40); q = pair(clip("top", t - PA + 11), clip("gold", t - PA + 7), -W * 1.02 * g, W * 1.02 * g); title(q, (("One big", PAPER), ("difference.", GOLD)), win(t, PA + .1, NA + .1, .2, .2), 270, 116)
        if g > 0: r = names(); m = np.zeros((H, W, 1), f); d = int(W * 1.02 * g); m[:960, max(W - d, 0):] = 1; m[960:, :d] = 1; q = q * (1 - m) + r * m
        return q
    def sign(im, a, b, c, t0): title(im, ((a, PAPER),), ez(t, t0, t0 + .10), 262, 88); title(im, ((b, GOLD),), ez(t, t0 + .1, t0 + .25), 384, 136); text(im, (W / 2, 496), c, 42, PAPER, ez(t, t0 + .35, t0 + .6), sh=1.); return im
    def fogk(): im = shot("karl", t - KA, .006, (.12, .45)); title(im, (("umm...", PAPER),), win(t, U, K, .12, .1), 380, 130); title(im, (("Karl", PAPER),), ez(t, K, K + .10), 380, 300); text(im, (W / 2, 610), "@karlthefog", 50, PAPER, ez(t, M["foll"] - .1, M["foll"] + .2), sh=1.); text(im, (W / 2, 678), "300,000+ followers", 50, GOLD, ez(t, TH, TH + .25), sh=1.); return im
    if t < PA: return mixf(sea, pour, ez(t, FL, FL + .25))
    if t < NA + .45: return mixf(pour, part, ez(t, PA, PA + .25))
    if t < VA: return names()
    if t < SQ: u = t - VA; return sign(full("vasco", 390 + 26 * u, 575, 632 - 10 * u, (.35, .60)), "A bridge for", "Vasco da Gama.", "Ponte Vasco da Gama", VA)
    if t < RE: u = t - SQ; return sign(full("obelisk", 850, 1400 - 20 * u, 1520 - 30 * u, (.35, .60)), "A square for", "independence.", "Praça dos Restauradores", SQ)
    def rev(): return sign(shot("br2", t - RE + .3, .012, (.35, .5)), "And that big red bridge?", " ", " ", RE)
    def rev2(): im = rev(); k = word("revolution") - .28; title(im, (("A revolution.", GOLD),), ez(t, k, k + .12), 384, 136); text(im, (W / 2, 496), "Ponte 25 de Abril", 42, PAPER, ez(t, k + .1, k + .3), sh=1.); return im
    return mixf(rev2, fogk, ez(t, KA, KA + .3))
CUTS = [C_NO, M["bridge"] - .2, CL, M["beach"] - .15, M["fog"] - .15]; END = M["both"] + .1
LOCAL = [*([(0, C_NO + .24)] if V == "a" else []), (CUTS[1] - .02, CUTS[2] + .24), (CUTS[3] - .02, CUTS[4] + .24), (FL - .02, END + 1)]          # stretches that use filmed clips
def filmed(t): return any(a <= t < b for a, b in LOCAL)
SCENES = [hook, travel, bridges, weather, beach, karl]
def scene(t):
    i = sum(t >= c for c in CUTS); b = .22
    if i and t < CUTS[i - 1] + b: k = ez(t, CUTS[i - 1], CUTS[i - 1] + b); return SCENES[i - 1](t) * (1 - k) + SCENES[i](t) * k
    return SCENES[i](t)
# the short dissolves between a map and a clip: (start, length, is the map the scene arriving)
BLENDS = [*([(CUTS[0], .22, True)] if V == "a" else []), (CUTS[1], .22, False), (CUTS[2], .22, True), (CUTS[3], .22, False), (CUTS[4], .22, True), (FL, .25, False)]
def blend(t): return next((q for q in BLENDS if q[0] <= t < q[0] + q[1]), None)
def halves(t, q):
    """The two scenes of a dissolve, leaving first."""
    if q[0] == FL: import wx; return lambda: wx.seas(t, True), lambda: shot("fogb", t - FL, .012, (.35, .45))
    i = CUTS.index(q[0]); return lambda: SCENES[i](t), lambda: SCENES[i + 1](t)
def dissolve(t, q, m):
    """Finish a dissolve here from the runner's map frame m."""
    a, b = halves(t, q); k = ez(t, q[0], q[0] + q[1]); m = m.astype(f); return dress(a() * (1 - k) + m * k if q[2] else m * (1 - k) + b() * k, t)
def cover(): im = shot("br1", .6); text(im, (W / 2, 360), "This isn't", 150, PAPER, 1, face=T, sh=1.); text(im, (W / 2, 520), "San Francisco", 150, GOLD, 1, face=T, sh=1.); brand(im); return np.clip(im, 0, 255).astype(np.uint8)
def frame(t): return dress(scene(t), t)
def dress(im, t):
    caption(im, t); brand(im); g = np.random.default_rng(int(t * FPS)).normal(0, 1.5, (H // 2, W // 2, 1)).astype(f); im += cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]; return np.clip(im, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    cv2.setNumThreads(3)
    if sys.argv[1] == "--one":
        Image.fromarray(frame(float(sys.argv[3]))).save(sys.argv[2], quality=93)
    if sys.argv[1] == "--cover": Image.fromarray(cover()).save(sys.argv[2], quality=94)
    if sys.argv[1] == "--stills":
        o = [cv2.resize(frame(float(t)), (540, 960), interpolation=cv2.INTER_AREA) for t in sys.argv[3:]]; Image.fromarray(np.hstack(o)).save(sys.argv[2], quality=92)
    if sys.argv[1] == "--blends":                             # the map side of every dissolve, for finish.py
        import imageio_ffmpeg
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", sys.argv[2]], stdin=subprocess.PIPE)
        for i in range(round(END * FPS)):
            q = blend(i / FPS)
            if q: p.stdin.write(np.clip(halves(i / FPS, q)[1 if q[2] else 0](), 0, 255).astype(np.uint8).tobytes()); print(i, flush=True)
        p.stdin.close(); assert p.wait() == 0
    if sys.argv[1] == "--span":                               # START=b: the twin start, up to where the two films become one
        import imageio_ffmpeg
        i, n = int(sys.argv[2]), int(sys.argv[3]); N = round(M["napa"] * FPS); a, b = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k / FPS).tobytes()); print(k, flush=True)
        p.stdin.close(); assert p.wait() == 0
    if sys.argv[1] == "--part":
        import imageio_ffmpeg
        i, n = int(sys.argv[2]), int(sys.argv[3]); N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write((frame(k / FPS) if CLIPS or not filmed(k / FPS) else np.zeros((H, W, 3), np.uint8)).tobytes()); print(k, flush=True)
        p.stdin.close(); assert p.wait() == 0
