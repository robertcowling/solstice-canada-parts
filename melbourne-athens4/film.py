"""film.py: Athens has a twin, upside down. Marathon lands on Frankston, the pyramids get a banana, and the weather does not match.
Built by build.sh from src/. py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); SL = -121.23
GOLD, PAPER, COLD, WARM, REEF = (255, 214, 140), (255, 250, 242), (176, 208, 255), (255, 178, 120), (110, 240, 226); ICE = (14, 38, 84)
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
def flow(cam, t, pts, spread, n, speed, col, i0=0, w=2.4, cross=1.):
    from scipy.interpolate import PchipInterpolator
    C = [PchipInterpolator(np.linspace(0, 1, len(pts)), [p[k] for p in pts]) for k in (0, 1)]; L = []
    for g in gusts()[i0:i0 + n]:
        u = (g[1] + t * speed * (.7 + .6 * g[2])) % 1; o = (g[0] - .5) * 2 * spread; q = np.linspace(max(0, u - .2), u, 16); P_ = [cam.project(float(C[0](v)) + o * (1 - cross), float(C[1](v)) + o * cross, .004) for v in q]; L.append(([p[:2] for p in P_], [(v - u + .2) / .2 * math.sin(math.pi * u) ** .5 * p[2] * (.55 + .45 * g[2]) for v, p in zip(q, P_)], w + 1.4 * g[4], col))
    return L
def grid(c): X, Y = np.meshgrid((np.arange(W, dtype=f) + .5 - W / 2) / c.f, (c.cy - np.arange(H, dtype=f) - .5) / c.f); _, p, h, _, _, _ = G.sphere(c, X, Y, 1.); la, lo = G.ll(p); return la.astype(f), lo.astype(f), h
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
# ---------- places
AU = {"Melbourne": (-37.81, 144.96), "Frankston": (-38.144, 145.126), "Sydney": (-33.857, 151.215), "Kosciuszko": (-36.456, 148.263), "Reef": (-19.76, 149.13), "Perth": (-31.95, 115.86), "Canberra": (-35.281, 149.128), "Banana": (-30.274, 153.134)}
REAL = {"Athens": (37.98, 23.73), "Marathon": (38.153, 23.963), "Kos": (36.85, 27.24), "Sahara": (22.6, 25.6)}
def at(n): la, lo = AU[n]; return -la, lo + SL
QUIET += [(-1., M["greek"] - .1), (M["big"] - .1, M["perth"] - .1), (M["canb"] - .1, M["ski"] - .1), (M["pyr"] - .1, M["reef"] - .1), (M["lat"] - .1, M["why"] - .1), (M["same"] - .1, M["athn"] - .1), (M["why"] - .1, M["cont"] - .1), (M["swap"] - .1, M["ocean"] - .1), (M["flip"] - .1, M["off"] - .1), (M["t31"] - .1, M["nobody"])]
# ---------- the opening: Australia whole, then over the equator and across towards Greenwich, the camera staying with it
FLIP, OVER, GO, LAND = -.9, M["slide"] - .32, M["slide"] + .02, word("athens", M["land"]) + .12     # over; a held beat, upside down; then along the same latitude
def theta(t): return math.pi * glide(t, FLIP, OVER)     # already turning over on the first frame
def shift(t): return SL * glide(t, GO, LAND)
def follow(t):
    """The camera keeps the continent in the middle while the Earth goes by beneath it, and stands still for the beat between the two moves."""
    th, s = theta(t), shift(t); u, v = (min(max((t - a) / (b - a), 0), 1) for a, b in ((FLIP, OVER), (GO, LAND))); b = .55 * math.sin(math.pi * u) ** 2 + math.sin(math.pi * v) ** 2
    return (-25.5 * math.cos(th), 133.4 + s, 1.12 + .40 * b, 1085 + 10 * b, 0.)
X0 = LAND + .30
CAM = [(X0, 25.5, 12.17, 1.12, 1085, 0), (M["odd"] + 1.0, 36.6, 23.9, .30, 1240, 4), (M["greek_end"] - .5, 36.7, 23.9, .27, 1240, 4), (M["big"] + 1.5, 25.8, 12.0, 1.10, 1050, 0), (M["perth_end"] + .15, 25.8, 12.3, 1.05, 1050, 0), (M["canb"] + 1.15, 34.75, 28.9, .33, 1240, 6), (M["cansea_end"] + .1, 34.7, 28.95, .30, 1240, 6), (M["ski"] + .9, 36.6, 26.9, .20, 1235, 6), (M["fair_end"], 36.62, 26.95, .18, 1235, 6),
       (M["pyr"] + .55, 30.15, 31.5, .098, 1360, 0), (M["beach"] - .2, 30.15, 31.5, .090, 1360, 0), (M["beach"] + 1.0, 28.45, 31.5, .158, 1000, 0), (M["nile_end"] + .35, 28.35, 31.4, .150, 1000, 0), (M["reef"] + .75, 21.6, 25.4, .60, 1235, 4), (M["sahara_end"] + .2, 21.6, 25.6, .55, 1235, 4), (M["same"] + 1.5, 36., 15.5, 1.16, 1030, 0), (M["why"], 36.5, 15.5, 1.14, 1030, 0), (M["back"], 37.5, 16.0, 1.10, 1030, 0)]
def camkeys(t):
    """Between the globe and the ground the height changes a hundredfold, so it is moved by its logarithm."""
    if t < X0: return follow(t)
    k = hold([(q[0], q[1], q[2], math.log(q[3]), q[4], q[5]) for q in CAM], t); d = math.exp(k[2])
    for a, b in zip(CAM, CAM[1:]):
        if a[0] <= t < b[0] and abs(math.log(b[3] / a[3])) > 1.2: u = (a[3] - d) / (a[3] - b[3]); return (a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u, d, k[3], k[4])     # a dive goes straight at its target
    return (k[0], k[1], d, k[3], k[4])
CX, CY, CW, CHH = (285, 795), 720, 490, 470
STOPS = [  # Australia: from, place, name, photo, tag / the other: from, place, name, photo, tag / until
    (M["ski"] + .25, "Kosciuszko", "Kosciuszko", ("ski", 820, 560, 700), "Thredbo, Australia", M["kos"] - .1, "Kos", "Kos", ("kos", 520, 400, 680), "Kos, Greece", M["pyr"] - .15),
    (M["reef"] + .3, "Reef", "The reef", ("reef", 640, 440, 860), "Great Barrier Reef", M["sahara"] - .1, "Sahara", "Sahara", ("dune2", 640, 420, 800), "Sahara", M["same"] - .05)]
RL = np.array([(-10.7, 143.9), (-12, 143.7), (-13.4, 143.9), (-14.5, 145.3), (-16, 145.95), (-17.4, 146.6), (-18.4, 147.4), (-19.3, 148.8), (-20.2, 150.4), (-21.2, 151.9), (-22.4, 152.5), (-23.9, 152.1)])
def reef(im, cam, t, a):
    """The Great Barrier Reef's own line, drawn on the desert in its own colour."""
    if a <= .01: return
    from scipy.interpolate import PchipInterpolator
    k = np.linspace(0, len(RL) - 1, 150); la, lo = (PchipInterpolator(np.arange(len(RL)), RL[:, j])(k) for j in (0, 1)); g = glide(t, M["reef"] + .7, M["sahara"] + 1.1); r = np.random.default_rng(3); L = []; pts = [cam.project(-p, q + SL) for p, q in zip(la, lo)]; n = int(g * 149) + 1
    q = [p[:2] for p in pts[:n]]; al = [float(p[2]) for p in pts[:n]]; L.append((q, [.55 * x for x in al], 20, (24, 120, 124)))
    for j in range(7): o = r.normal(0, .28, (150, 2)); o = cv2.GaussianBlur(o, (1, 0), sigmaX=.01, sigmaY=2.2) * 2.2; q = [cam.project(-p + o[i, 0], z + SL + o[i, 1])[:2] for i, (p, z) in enumerate(zip(la[:n], lo[:n]))]; L.append((q, [x * (.45 + .4 * math.sin(i * .7 + j * 2 + t * 2) ** 2) for i, x in enumerate(al)], 3.2, REEF))
    strokes(im, L, 9, a)
def outline_glow(t): return .12 + .20 * (1 - ez(t, X0, X0 + .7)) + .16 * win(t, M["big"] + .5, M["canb"] + .5, .8, .5) + .10 * ez(t, M["same"], M["same"] + 1)
# ---------- two cities, two Olympics
def olympics(im, cam, t):
    a0, me, fr, gr, bg = M["odd"], M["mel"], M["fr1"], M["greek"], M["big"]; a = win(t, a0 + .1, bg + .1, .3, .3); b = win(t, me, bg + .1, .28, .3)
    ti = lambda L, b, e, y, z: title(im, L, win(t, b, e, .12, .12), y, z, z + 2); ti((("The first modern", PAPER), ("Olympics.", COLD)), a0 - .02, me - .04, 270, 112); ti((("And Melbourne?", GOLD),), me - .02, fr - .04, 320, 122); ti((("The first one", PAPER), ("upside down.", GOLD)), fr - .02, gr - .04, 270, 118); ti((("And already", PAPER), ("rather Greek.", COLD)), gr - .02, bg - .05, 270, 116)
    if a <= .01: return
    x, y, _ = cam.project(*REAL["Athens"]); u = (t - a0) / (bg - a0); up = word("upside", fr); r = 180 * ez(t, up - .05, up + .6)
    card(im, ("ath96", 455, 310, 560), CX[0], CY, CW, CHH, COLD, "Athens, 1896", a, (x, y), u); card(im, ("mcg", 610, 440, 800, r), CX[1], CY, CW, CHH, GOLD, "Melbourne, 1956", b, (x, y), u)
    k = a * ez(y, 1050, 1110); dot(im, x, y, 13, PAPER, k); text(im, (x - 30, y + 4), "Athens", 54, COLD, k, "r", sh=1.); text(im, (x + 30, y + 4), "Melbourne", 54, GOLD, k, "l", sh=1.); boom(im, x, y, t - up, k, 200)
    text(im, (W / 2, 1290), "The first in the southern hemisphere", 42, PAPER, win(t, up + .2, gr - .04, .2, .14), sh=1.); text(im, (W / 2, 1290), "171,480 people with Greek roots (2021 census)", 38, GOLD, win(t, gr + .3, bg - .05, .2, .14), sh=1.)
def boom(im, x, y, e, a=1., r=150):
    for d in (0, .28): (ring(im, x, y, 0, a * 1.3 * (1 - ez(e - d, 0, 1.1)), 24 + r * (e - d) ** .6) if 0 < e - d < 1.1 else None)
# ---------- Egypt: real ground, the Nile, and Australia's east coast beside it
EGY = (27.6, 32.6, 320.)
def ground(im, cam, k):
    """Sentinel-2 ground, dimmed to the film's dusk, coming in as the camera drops over Egypt."""
    a = 1 - ez(k, .17, .25)
    if a <= .01: return im
    la, lo, h = grid(cam); m = G.S(lo, 27.6, 28.4) * (1 - G.S(lo, 34.4, 35.4)) * G.S(la, 22.6, 23.4) * (1 - G.S(la, 31.9, 32.6)) * h * a
    if m.max() < .01: return im
    q = (k * .768 / W * 57.3) * EGY[2]; p = photo("egypt"); p = cv2.GaussianBlur(p, (0, 0), .45 * q) if q > 1.3 else p; g = cv2.remap(p, ((lo - EGY[0]) * EGY[2]).astype(f), ((EGY[1] - la) * EGY[2]).astype(f), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); g = np.clip(g, 0, 255)
    lum = g.mean(-1, keepdims=True); sea = np.clip((g[..., 2:] - g[..., :1] - 14) / 14, 0, 1); land = (g / 255) ** 1.5 * 176 * A(.92, .84, .98) + A(12, 9, 22); wat = lum * A(.42, .62, 1.25) + A(16, 28, 76); g = land * (1 - sea) + wat * sea; m = m[..., None].astype(f); return im * (1 - m) + g * m
@lru_cache(None)
def lines(n): d = np.load(f"{HERE}/data/{n}.npz")["line"].astype(float); return [p[~np.isnan(p[:, 0])] for p in np.split(d, np.flatnonzero(np.isnan(d[:, 0]))) if len(p) > 5]
def egypt(im, cam, t):
    """The river and the coast light up together, from the sea towards Luxor."""
    a = win(t, M["pyr"] - .1, M["reef"] + .75, .3, .55)
    if a <= .01: return
    hl = 33.4 - 9.2 * glide(t, M["beach"] + .35, M["nile_end"] + .25); on = lambda la: np.clip((la - hl) / .5, 0, 1)
    for n, col, base, w in (("nile", (40, 120, 255), .0, 8), ("east", GOLD, .62, 4.5)):
        L = []
        for p in lines(n): x, y, v = projv(cam, p[:, 0], p[:, 1], np.zeros(len(p))); L.append((list(zip(x, y)), list(v * (base + (1 - base) * on(p[:, 0])) * np.clip((y - 500) / 90, 0, 1)), w, col))
        strokes(im, L, 10, a * (.62 if n == "nile" else 1))
    b = a * ez(t, M["beach"] + .4, M["beach"] + .8) * (1 - ez(t, M["nile_end"] + .35, M["nile_end"] + .7))
    for n, la, lo, sd, col in (("Byron Bay", 28.64, 32.38, "l", GOLD), ("Gold Coast", 28.0, 32.20, "l", GOLD), ("Sunshine Coast", 26.65, 31.87, "l", GOLD), ("Cairo", 30.04, 31.24, "r", COLD), ("Luxor", 25.69, 32.64, "l", COLD)): X, Y, _ = cam.project(la, lo); q = b * float(on(la)); dot(im, X, Y, 9, col, q); text(im, (X + (28 if sd == "l" else -28), Y), n, 44, col, q, sd, sh=1.)
    X, Y, _ = cam.project(28.35, 30.75); text(im, (X - 40, Y), "The Nile", 62, COLD, b * float(on(28.35)), "r", "Gloock-Regular", 1.)
# ---------- the pyramids, and what arrives beside them
@lru_cache(None)
def banana(): b = cv2.imread(f"{HERE}/data/banana.png", -1).astype(f); return b[..., 2::-1], b[..., 3:] / 255
@lru_cache(None)
def desert():
    """Giza across the top half: the photograph's own sky carried on upwards, its own sand carried on down."""
    p = photo("giza"); h, w = p.shape[:2]; s = .62; y0 = 236; q = cv2.warpAffine(cv2.GaussianBlur(p, (0, 0), .6), np.float32([[s, 0, W / 2 - s * w * .53], [0, s, y0]]), (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT); top = q[y0 + 6:y0 + 16].mean((0, 1)); y = np.arange(H, dtype=f)[:, None, None]; sky = top * (1 - .45 * np.clip((y0 + 40 - y) / 280, 0, 1)); m = np.clip((y - y0 - 6) / 50, 0, 1); return (sky * (1 - m) + q * m) * A(1.05, .95, .88)
DROP = M["ban"] + .62
SEAM = 985
def pyramids(im, t):
    """The top half: Giza, with the banana dropping in. It lifts away when the map takes over."""
    a = ez(t, M["pyr"] - .12, M["pyr"] + .12); off = 1100 * ez(t, M["beach"] - .22, M["beach"] + .42)
    if a <= .01 or off > 1090: return im
    u = (t - M["pyr"]) / (M["beach"] - M["pyr"]); z = 1.0 + .05 * u; e = t - DROP; sk = 12 * math.exp(-e * 6) * math.sin(e * 46) if e > 0 else 0; p = cv2.warpAffine(desert(), np.float32([[z, 0, W / 2 * (1 - z)], [0, z, 800 * (1 - z) + sk]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).copy(); Y, X = np.mgrid[:H, :W].astype(f)
    if t > DROP - .55:
        fall = min(max((t - DROP + .55) / .55, 0), 1) ** 2; hop = 34 * abs(math.sin(math.pi * min(e / .42, 1))) * (1 - min(e / .42, 1)) if e > 0 else 0; rgb, al = banana(); bh, bw = al.shape[:2]; s = 640 / bw * z; base = 925 + sk; x, y = W / 2 + 130, base - (1 - fall) * 1150 - hop; r = -4 + 9 * (1 - fall) + (3 * math.exp(-e * 5) * math.sin(e * 22) if e > 0 else 0)
        hgt = min((base - y) / 700, 1); p *= 1 - (np.exp(-((X - x - 18) / (320 - 90 * hgt)) ** 4 - ((Y - base + 18) / (32 + 24 * hgt)) ** 2) * .62 * (1 - hgt))[..., None]
        T_ = cv2.getRotationMatrix2D((bw / 2, bh * .9), r, s); T_[:, 2] += (x - bw / 2, y - bh * .9); k = cv2.warpAffine(al, T_, (W, H), flags=cv2.INTER_AREA)[..., None]; c = cv2.warpAffine(rgb, T_, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        if e > -.02: edge = base + 4 * np.sin(X[0] * .028) + 3 * np.sin(X[0] * .07 + 1) - 10 - 24 * np.clip(np.abs(X[0] - x) / 320, 0, 1) ** 2; k = k * np.clip((edge[None] - Y) / 5 + .5, 0, 1)[..., None]      # it settles a little way into the sand
        p = p * (1 - k) + c * A(1.0, .97, .92) * k
        if 0 < e < 1.6:                                      # sand thrown up
            r_ = np.random.default_rng(5); d = np.zeros((H, W), f)
            for i in range(46): vx, vy, o, w_ = r_.normal(0, 320), r_.uniform(40, 230), r_.uniform(-300, 300), r_.uniform(20, 52); px, py = x + o + vx * (1 - math.exp(-e * 2.6)) / 2.6, base - 8 - vy * (1 - math.exp(-e * 3)) / 3; cv2.circle(d, (int(px), int(py)), int(w_ * (1 + e)), float(.24 * (1 - ez(e, .1, 1.6))), -1, cv2.LINE_AA)
            d = np.clip(cv2.GaussianBlur(d, (0, 0), 18) * 1.5, 0, .8)[..., None]; p = p * (1 - d) + A(232, 200, 152) * d
    m = (np.clip((SEAM - Y) / 44 + .5, 0, 1) * a)[..., None]
    if off > .5: S_ = np.float32([[1, 0, 0], [0, 1, -off]]); p, m = cv2.warpAffine(p, S_, (W, H), borderMode=cv2.BORDER_REPLICATE), cv2.warpAffine(m, S_, (W, H))[..., None]
    im = im * (1 - m) + p * m; g = np.exp(-((Y - SEAM + off) / 5) ** 2)[..., None] * a; im = im * (1 - .8 * g) + A(*GOLD) * .8 * g
    n = ez(t, DROP - .1, DROP + .08); o = 1 - ez(t, M["beach"] - .22, M["beach"] - .02); scrim(im, 290, 170, .30 * a * o); title(im, (("The pyramids have", PAPER), ("a new neighbour.", PAPER)), a * o * (1 - n), 256, 92, 94); title(im, (("Australia\u2019s", PAPER), ("Big Banana.", GOLD)), n * o, 252, 102, 100)
    return im
def neighbours(im, cam, t):
    """The bottom half: where both of them are on the map."""
    a = win(t, M["pyr"] + .25, M["beach"] + .15, .3, .25); n = a * ez(t, DROP - .02, DROP + .14)
    if a <= .01: return
    x, y, _ = cam.project(29.98, 31.13); X, Y, _ = cam.project(-AU["Banana"][0], AU["Banana"][1] + SL); strokes(im, [([(x, y), (X, Y)], [.8, .8], 4, PAPER)], 6, n); pin(im, (x, y), "Pyramids", "r", COLD, a); pin(im, (X, Y), "Big Banana", "l", GOLD, n); boom(im, X, Y, t - DROP, a, 190); text(im, (W / 2, 1500), "80 km (50 miles) apart", 46, PAPER, a * ez(t, DROP + .25, DROP + .5), sh=1.)
def wet(im, t, w, a):
    """The sea comes up the front of the card."""
    q = a * ez(t, w + .05, w + .25)
    if q <= .01: return
    x0, x1, y1 = int(W / 2 - 450), int(W / 2 + 450), int(CY + 255); X = np.arange(x0, x1, dtype=f); lv = y1 - 240 * (1 - math.exp(-(t - w) * 2.2)) + 13 * np.sin(X * .016 + t * 4.2) + 7 * np.sin(X * .037 - t * 5.5); Y = np.arange(CY - 255, y1, dtype=f)[:, None]; m = round_mask(900, 510) * q; d = Y - lv; k = (np.clip(d / 3 + .5, 0, 1) * m)[..., None]; r = im[CY - 255:y1, x0:x1]; r[:] = r * (1 - .66 * k) + A(26, 88, 190) * .66 * k; r += (np.exp(-(d / 5) ** 2) * 120 * m)[..., None] * A(.8, .95, 1)
def egypt_title(im, t):
    ti = lambda L, b, e, y, z: title(im, L, win(t, b, e, .14, .14), y, z, z + 2); ti((("And all those", PAPER), ("famous beaches?", GOLD)), M["beach"] + .12, M["nile"] - .04, 270, 114); ti((("They follow", PAPER), ("the Nile.", COLD)), M["nile"] - .02, M["reef"] - .05, 270, 126)
def world(t):
    """One unbroken shot: Australia turns over, lands, and every place is pinned to the map."""
    th, s = theta(t), shift(t); k = camkeys(t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); G.SUN = SUN_N; im = G.earth(t, cam); im = ground(im, cam, k[2]); parallel(im, cam, 0, 1 - ez(t, LAND - .8, LAND), -20, 179, 2.2, (196, 204, 255)); continent(im, cam, th, s, 1 - .97 * win(t, M["pyr"] + .1, M["reef"] + .75, .35, .5), outline_glow(t)); egypt(im, cam, t); neighbours(im, cam, t)
    reef(im, cam, t, win(t, M["reef"] + .1, M["same"] + .2, .2, .4)); on = max(win(t, S[0] - .1, S[10], .3, .24) for S in STOPS); on = max(on, win(t, M["canb"], M["ski"], .3, .3), win(t, M["odd"], M["big"], .3, .3)); scrim(im, 300, 270, .34 + .32 * on)
    # the hook
    e = M["odd"] - .04; z = win(t, GO - .1, LAND + .3, .4, .5)
    if z > .01: L = seg(cam, 0, 0, .01, 2); q = [cam.project(la, 0.) for la in np.linspace(-30, 80, 90)]; strokes(im, [([p[:2] for p in q], [float(p[2]) for p in q], 4.5, COLD)], 8, z); x, y, v = cam.project(18, 0.); text(im, (min(max(x, 150), 930), y), "Meridian", 42, COLD, z * v * (1 - ez(t, LAND - .5, LAND - .1)), sh=1.)
    title(im, (("Athens has a twin.", PAPER), ("It\u2019s upside down.", GOLD)), 1 - ez(t, M["hook"] - .24, M["hook"] - .04), y=285, size=114, step=118); title(im, (("Flip Australia over...", PAPER),), win(t, M["hook"] - .04, M["slide"] - .08, .2, .2), y=325, size=104)
    title(im, (("...slide it towards", PAPER), ("the meridian...", COLD)), win(t, M["slide"] - .05, M["land"] - .05, .22, .2), y=285, size=106, step=114); title(im, (("Melbourne lands", GOLD), ("on Athens.", COLD)), win(t, M["land"] - .02, e, .2, .22), y=285, size=118, step=120)
    q = 1 - ez(t, M["odd"], M["odd"] + .4); la, up = -37.81 * math.cos(th), .42 * math.radians(37.81) * math.sin(th); x, y, v = cam.project(la, 144.96 + s, up); X, Y, V = cam.project(*REAL["Athens"]); nz = ez(t, LAND - .12, LAND + .15); nm = ez(t, M["land"] + .2, M["land"] + .45)
    dot(im, X, Y, 10, COLD, q * V * nz); text(im, (X + 28, Y - 30), "Athens", 50, COLD, q * V * nz, "l", sh=1.); dot(im, x, y, 13, GOLD, q * v); text(im, (x - 30, y + 26 * nz), "Melbourne", 54, GOLD, q * v * nm, "r", sh=1.)
    if t < LAND: p = (t * .8) % 1; ring(im, x, y, 0, v * (1 - p) * .9, 20 + 60 * p)
    if LAND <= t < LAND + 1.2: g = t - LAND; r = 30 + 380 * g ** .6; Yg, Xg = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(Xg - X, (Yg - Y) / .92) - r) / (20 + 44 * g)) ** 2) * 90 * (1 - ez(g, 0, 1.15)))[..., None] * A(1, .80, .56)
    olympics(im, cam, t); egypt_title(im, t)
    # how big it is
    a = win(t, M["big"] + .9, M["canb"] + .25, .35, .3); title(im, (("Look how big", PAPER), ("Australia is.", GOLD)), win(t, M["big"] + .1, M["canb"] - .05, .25, .2), 280, 116, 118)
    z = a * ez(t, M["perth"] - .1, M["perth"] + .2); x, y, _ = cam.project(*at("Perth")); place(im, cam, *at("Perth"), "Perth", "l", GOLD, z, None, 64, 36, -32, 11); text(im, (x + 36, y + 32), "in Morocco", 50, COLD, z, "l", sh=1.); boom(im, x, y, t - M["perth"], a, 90)
    # Canberra, erm, in the sea
    a = win(t, M["canb"] + .1, M["ski"] + .05, .3, .28); w = M["cansea"]
    if a > .01:
        c0 = cam.project(*at("Canberra"))[:2]; k_ = a * ez(c0[1], 1050, 1110) * (1 - ez(c0[1], 1400, 1470))
        for n, la, lo, sd in (("Rhodes", 36.2, 27.95, "l"), ("Cyprus", 35.0, 33.0, "m")): X, Y, _ = cam.project(la, lo); text(im, (X + (34 if n == "Rhodes" else 0), Y - 12), n, 38, PAPER, k_ * .9 if 60 < X < 1000 and Y > 1040 else 0, sd, sh=1.)
        card(im, ("canb", 640, 560, 1240), W / 2, CY, 900, 510, GOLD, "Parliament House, Canberra", a, c0, (t - M["canb"]) / 6); boom(im, *c0, t - w, k_, 210); wet(im, t, w, a); pin(im, c0, "Canberra", "r", GOLD, k_, 8); er = M["erm"]
        title(im, (("And Canberra?", PAPER),), a * (1 - ez(t, er - .15, er)), 320, 118); title(im, (("Erm...", PAPER),), a * ez(t, er - .04, er + .1) * (1 - ez(t, w - .12, w)), 320, 128); title(im, (("A bit wet.", COLD),), a * ez(t, w + .1, w + .3), 320, 136)
    # the pairs
    for a0, au, nm, pa, ta, b0, ot, on_, pb, tb, e in STOPS:
        a = win(t, a0, e, .3, .24); b = win(t, b0, e, .3, .24)
        if a <= .01 and b <= .01: continue
        (x0, y0, _), (x1, y1, _) = cam.project(*at(au)), cam.project(*REAL[ot]); u = (t - a0) / (e - a0)
        card(im, pa, CX[0], CY, CW, CHH, GOLD, ta, a, (x0, y0), u); card(im, pb, CX[1], CY, CW, CHH, COLD, tb, b, (x1, y1), u)
        a, b = a * ez(y0, 1050, 1110), b * ez(y1, 1050, 1110); a *= 1 - ez(y0, 1400, 1470)
        if au == "Reef": text(im, (x0 + 34, y0 + 4), nm, 48, REEF, a, "l", sh=1.); text(im, (x1 - 60, y1 - 6), on_, 50, COLD, b, "r", sh=1.); dot(im, x1, y1, 11, COLD, b)
        else: pin(im, (x0, y0), nm, "r", GOLD, a, 34); pin(im, (x1, y1), on_, "l", COLD, b, -14)
    w = word("kosciuszko"); n = ez(t, w - .04, w + .18); n0 = ez(t, w - .3, w - .06); a = win(t, M["kos"] - .1, M["pyr"] - .15, .25, .24); title(im, (("Skiing, by the beach.", PAPER),), a * (1 - n0), 320, 100); ft = font("Gloock-Regular", 116); x = W / 2 - ft.getlength("Kosciuszko.") / 2; text(im, (x + ft.getlength("Kos"), 278), "ciuszko.", 116, GOLD, a * n, "l", "Gloock-Regular", .9); text(im, (x, 278), "Kos", 116, COLD, a * n, "l", "Gloock-Regular", .9); title(im, (("By Kos.", COLD),), a * ez(t, M["fair"] - .1, M["fair"] + .15), 394, 116)
    title(im, (("Drier than usual.", PAPER),), win(t, M["dry"] + .1, M["sahara"] - .02, .25, .2), 320, 108); title(im, (("A coral reef,", PAPER), ("in the Sahara.", REEF)), win(t, M["sahara"] - .1, M["same"] - .05, .25, .24), 278, 112, 114)
    return pyramids(im, t)
SUN_N, SUN_S = G.SUN, G.SUN * np.array([1, 1, 1.])
# ---------- why: one globe. First what lies beyond Athens, then, spreading out from the city, what really lies beyond Melbourne
@lru_cache(None)
def mean(): z = np.load(f"{HERE}/data/mean.npz"); return {k: z[k].astype(f) for k in z.files}
@lru_cache(None)
def dayf(): z = np.load(f"{HERE}/data/day.npz"); return {k: z[k].astype(f) for k in z.files}
HX = [-30, -8, 2, 8, 13, 17, 21, 25, 30, 36, 46]; HC = [(34, 30, 92), (40, 58, 142), (46, 92, 178), (76, 134, 206), (136, 178, 222), (196, 196, 206), (236, 190, 152), (240, 156, 98), (228, 104, 62), (186, 50, 48), (112, 16, 42)]
def heat(c, day=0): return np.stack([np.interp(c, HX, [q[i] for q in HC]) for i in range(3)], -1).astype(f)
@lru_cache(8)
def wrapped(b, s): z = np.frombuffer(b, f).reshape(s); return np.concatenate([z, z[:, :2]], 1)
def samp(z, box, q, la, lo):
    if box[0] == -180: z = wrapped(z.tobytes(), z.shape); lo = (lo + 180) % 360 - 180
    return cv2.remap(z, ((lo - box[0]) * q).astype(f), ((box[1] - la) * q).astype(f), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
def cover_air(im, cam, z, a, day=None, w=0.):
    """The temperature of the air laid over the globe; the ground's own light and dark still show through. day: one hour's map, taking over by w where it has data."""
    if a <= .01: return im
    la, lo, h = grid(cam); v = samp(z, (-180, float(BOX[z is mean()["jan_t2m"]])), 2, la, lo); k = (h * a * .84).astype(f)[..., None]; lum = im.mean(-1, keepdims=True)
    if w > 0: m = w * G.S(lo, 95.5, 103) * (1 - G.S(lo, 171.5, 179)) * G.S(la, -77, -70) * (1 - G.S(la, -22, -16)); v = v * (1 - m) + samp(day, (95, -15), 4, la, lo) * m
    return im * (1 - k) + heat(v) * (.60 + .55 * np.clip(lum / 110, 0, 1.25)) * k
BOX = (90, 0)
@lru_cache(None)
def lanes(s):
    """Lines that follow the month's average wind. Direction is the data; the pace is evened out so weak winds can be seen."""
    z = mean(); b = z[s + "_box"]; r = np.random.default_rng(4); n = 420; sg = 1 if s == "jul" else -1; la = sg * np.degrees(np.arcsin(r.uniform(.42, .985, n))).astype(f); lo = (r.uniform(-45, 90, n) if s == "jul" else r.uniform(78, 178, n)).astype(f); P = []
    for _ in range(44): u, v = (samp(z[f"{s}_{k}"], b, 2, la[None], lo[None])[0] for k in ("u10", "v10")); w = np.hypot(u, v) + 1e-3; P.append(np.stack([la, lo, np.clip(w / 1.3, 0, 1)], 1)); st = .40 + .5 * np.clip(w / 6, 0, 1); la = np.clip(la + v / w * st, -84, 84); lo = lo + u / w * st / np.cos(np.radians(la))
    return np.stack(P, 1), r.random((n, 3))
def winds(im, cam, t, s, a, col):
    if a <= .01: return
    P, R = lanes(s); L = []; m = P.shape[1]
    for p, r in zip(P, R):
        h = ((r[0] + t * (.24 + .12 * r[1])) % 1) * (m + 14); i0, i1 = max(0, int(h) - 14), min(m, int(h) + 1)
        if i1 - i0 < 3: continue
        q = [cam.project(float(x[0]), float(x[1]), .004) for x in p[i0:i1]]; L.append(([z[:2] for z in q], [((i0 + j - h + 15) / 15) ** 1.4 * z[2] * x[2] * (.4 + .4 * r[2]) for j, (z, x) in enumerate(zip(q, p[i0:i1]))], 2.4 + 1.4 * r[2], col))
    strokes(im, L, 5, a)
@lru_cache(None)
def upwind(s, la, lo, n):
    """The month's average wind followed back from a city: where its air usually comes from."""
    z = mean(); o = [(la, lo)]
    for _ in range(n): u, v = (float(samp(z[f"{s}_{k}"], z[s + "_box"], 2, np.float32([[la]]), np.float32([[lo]]))[0, 0]) for k in ("u10", "v10")); w = math.hypot(u, v) + 1e-3; la -= v / w * .3; lo -= u / w * .3 / math.cos(math.radians(la)); o.append((la, lo))
    return o[::-1]
def stream(im, cam, t, s, la, lo, n, t0, d, col, a):
    if a <= .01 or t < t0: return
    o = upwind(s, la, lo, n); m = len(o); g = ez(t, t0, t0 + d); q = [cam.project(*p, .004) for p in o]; pts = [p[:2] for p in q]; al = [p[2] * float(np.clip((g * 1.06 - i / m) / .05, 0, 1)) * min(1, i / m * 5) for i, p in enumerate(q)]; pk = [x * ((i / m * 2.2 - t * .9) % 1) ** 4 for i, x in enumerate(al)]; strokes(im, [(pts, al, 11, col), (pts, [x * .8 for x in al], 4, (255, 255, 255)), (pts, pk, 13, (255, 255, 255))], 13, a)
WHY0 = M["same"] + 1.2; SW = M["swap"] + .25; SW1 = M["none"] - .05; NU = 60
def aumask(cam, th=math.pi, s=SL):
    m = np.zeros((H, W), np.uint8)
    for p in outline():
        la, up = turn(p[:, 0], th); x, y, v = projv(cam, la, p[:, 1] + s, up)
        if v.sum() > 3: cv2.fillPoly(m, [np.round(np.stack([x, y], 1)[v] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(m, (0, 0), 1.2).astype(f)[..., None] / 255
def north(t, k):
    """July's air over Europe. Australia lies on top as itself, not coloured in, so it can always be seen."""
    cam = G.Cam(k[0], k[1], k[2], 42, k[3], 0); G.SUN = SUN_N; base = G.earth(t, cam); im = cover_air(base, cam, mean()["jul_t2m"], ez(t, M["notc"] - .1, M["athn"] + .5)); m = aumask(cam) * .92; im = im * (1 - m) + (base * .82 + A(40, 26, 6)) * m; winds(im, cam, t, "jul", .45 * ez(t, M["cont"] - .3, M["cont"] + .6), (255, 226, 190)); return im
def south(t, k):
    """The southern hemisphere from the mirrored place, turned over: Melbourne sits exactly where Athens did."""
    c = G.Cam(-k[0], k[1] - SL, k[2], 42, H - k[3], 0); im = G.earth(t, c); im = cover_air(im, c, mean()["jan_t2m"], 1.); winds(im, c, t, "jan", .9, (206, 228, 255)); return im
def big_label(im, xy, s, size, col, a): text(im, xy, s, size, col, a, face="Gloock-Regular", sh=1.)
def why(t):
    k = camkeys(t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], 0); X, Y, _ = cam.project(37.9, 23.73); g = ez(t, SW, SW1)
    if g < .999: a = north(t, k)
    if g > .001:
        b = south(t, k)[::-1]
        if g < .999: yy, xx = np.mgrid[:H, :W].astype(f); r = np.hypot(xx - X, yy - Y); R = g * 1560; m = np.clip((R - r) / 46 + .5, 0, 1)[..., None]; im = a * (1 - m) + b * m; im += (np.exp(-((r - R) / 16) ** 2) * 150 * min(1, g * 6) * (1 - g))[..., None] * A(.8, .92, 1)
        else: im = b.copy()
    else: im = a.copy()
    continent(im, cam, math.pi, SL, 1., .14); scrim(im, 330, 330, .62); scrim(im, 1470, 90, .30); n, sw, no, oc, e = M["notc"], M["swap"], M["none"], M["ocean"], CUTS[1] + .02
    # the two cities, one place; their summers up in the dark, clear of the map
    p = ez(t, WHY0, WHY0 + .3); fa = 1 - g; dot(im, X, Y, 13, PAPER, p); text(im, (X + 30, Y - 6 + 52 * ez(t, M["lat"] - .1, M["lat"] + .15)), "Athens", 50, COLD, p * fa, "l", sh=1.); text(im, (X - 30, Y - 6 + 52 * ez(t, M["lat"] - .1, M["lat"] + .15)), "Melbourne", 50, GOLD, p, "r", sh=1.)
    for x, w0, s, n_, m_, c in ((300, word("twenty-eight"), "28\u00b0C", "Athens", "in July", WARM), (780, word("twenty.", M["meln"]), "20\u00b0C", "Melbourne", "in January", COLD)):
        q = win(t, w0 - .1, M["why"] - .05, .16, .2); text(im, (x, 296), n_, 52, PAPER, q, sh=1.); text(im, (x, 416 - 14 * math.exp(-max(t - w0, 0) * 7)), s, 170, c, q, sh=1.); text(im, (x, 530), m_, 42, PAPER, q, sh=1.)
    q = win(t, M["lat"] - .05, M["why"] - .05, .2, .2); parallel(im, cam, 37.9, q, -25, 60, 4.5, PAPER); text(im, (W / 2, 640), "Same latitude", 72, PAPER, q, face="Gloock-Regular", sh=1.)
    title(im, (("Same summer?", PAPER),), win(t, M["same"] + .5, M["athn"] + .15, .25, .2), 280, 124); title(im, (("Not even close.", GOLD),), win(t, n - .05, M["athn"] + .15, .2, .2), 402, 112)
    title(im, (("Well, why?", PAPER),), win(t, M["why"] - .05, M["cont"] - .05, .2, .2), 330, 140); title(im, (("Next to Athens:", PAPER), ("a warm continent.", WARM)), win(t, M["cont"] - .02, sw - .05, .22, .2), 280, 108, 116); title(im, (("Next to", PAPER), ("Melbourne?", GOLD)), win(t, sw - .02, no - .06, .2, .15), 280, 124, 124); title(im, (("Nothing.", PAPER),), win(t, no - .05, e, .12, .2), 290, 150); title(im, (("Just cold ocean.", COLD),), win(t, oc - .02, e, .25, .2), 425, 106)
    q = win(t, M["cont"] + .4, SW + .4, .4, .3); x, y, _ = cam.project(50, 20.); big_label(im, (x, y), "Europe", 92, PAPER, q); q = win(t, oc + .1, e, .35, .2); x, y, _ = cam.project(52, 20.); big_label(im, (x, y), "Southern Ocean", 72, PAPER, q); q = win(t, word("antarctica") - .25, e, .3, .2); x, y, _ = cam.project(74, 20.); big_label(im, (x, y), "Antarctica", 68, PAPER, q); return im
# ---------- one summer's day: 25 January 2019, real ERA5 hour by hour, Australia the right way up again
CUTS = [WHY0, M["back"] - .1]; END = M["nobody"] + .3; TURN = .95; HIT = M["nine"] + .1; NINE = M["t31"] + .25
def hour(t): return float(np.interp(t, [CUTS[1], M["blow"], M["flip"], M["off"] + .6, M["nine"], NINE, END + .5], [4., 5., 8.2, 10.4, 11.0, 12.4, 13.4]))     # hours after 5am
def field(h, k): z = dayf()[k]; i = min(max(int(h), 0), len(z) - 2); w = h - i; return z[i] * (1 - w) + z[i + 1] * w
def streaks(im, c, t, h, wide=0, a=.95):
    """The model's own wind: short trails of air that move the way it blew."""
    r = np.random.default_rng(12); n = 620 if wide else 560; st = .034 if wide else .013; la0, lo0, ph, sp = (-64 + 50 * r.random(n), 104 + 66 * r.random(n)) + (r.random(n), .5 + .5 * r.random(n)) if wide else (-46 + 15 * r.random(n), 136 + 18 * r.random(n)) + (r.random(n), .5 + .5 * r.random(n)); u, v = field(h, "u"), field(h, "v"); S = lambda z, la, lo: samp(z, (95, -15), 4, la.reshape(-1, 1), lo.reshape(-1, 1))[:, 0]
    age = (ph + t * .42) % 1; cyc = np.floor(ph + t * .42); la, lo = la0 + 2 * np.sin(cyc * 7.1 + lo0), lo0 + 2 * np.cos(cyc * 5.3 + la0); P_ = []; T = S(field(h, "day"), la, lo)
    for _ in range(26): P_.append((la.copy(), lo.copy())); au, bv = S(u, la, lo), S(v, la, lo); la = la + bv * st; lo = lo + au * st / np.cos(np.radians(la))
    L = []; e = 10 + age * 15
    for i in range(n): j = int(e[i]); Q = [c.project(P_[k][0][i], P_[k][1][i], .003) for k in range(max(0, j - 11), j + 1)]; q = [z[:2] for z in Q]; w = min(max((T[i] - 22) / 10, 0), 1); L.append((q, [(k + 1) / 12 * math.sin(math.pi * age[i]) * .85 * sp[i] * Q[k][2] for k in range(len(q))], 3., tuple(p * w + z * (1 - w) for p, z in zip((255, 222, 170), (210, 234, 255)))))
    strokes(im, L, 4, a); return im
def front(im, c, h, a):
    """The leading edge of the cold air: where the model's temperature falls fastest."""
    z = cv2.GaussianBlur(field(h, "day"), (0, 0), 1.2); gy, gx = np.gradient(z); g = np.hypot(gx, gy); la, lo, _ = grid(c); v, s = samp(z, (95, -15), 4, la, lo), samp(g.astype(f), (95, -15), 4, la, lo); k = np.exp(-((v - 32.5) / .7) ** 2) * G.S(s, .7, 1.8); k = k.astype(f); im += (k * 150 + cv2.GaussianBlur(k, (0, 0), 14) * 130)[..., None] * a * A(.86, .95, 1); return im
def wind_arrow(im, x, y, ang, L, col, a, t, grow=1.):
    """One broad arrow for the wind, its tail far off and its head at the city. ang: where it blows from, degrees clockwise from the top."""
    if a <= .01: return
    r = math.radians(ang); u = np.array([math.sin(r), -math.cos(r)]); n = np.array([-u[1], u[0]]); c = np.array([x, y]); n0, n1 = 74, 74 + (L - 74) * grow; S_ = 4; pt = lambda d, w: (c + u * d + n * w) * 16
    lay = np.zeros((H, W), np.uint8); hd = 120; ds = np.linspace(n0 + hd, max(n1, n0 + hd + 4), 26); w = 40 + 20 * (ds - n0) / L; P = np.array([pt(n0, 0), pt(n0 + hd, 104)] + [pt(d, q) for d, q in zip(ds, w)] + [pt(d, -q) for d, q in zip(ds[::-1], w[::-1])] + [pt(n0 + hd, -104)]); cv2.fillPoly(lay, [np.round(P).astype(np.int32)], 255, cv2.LINE_AA, 4); m = lay.astype(f) / 255
    Y, X = np.mgrid[:H, :W].astype(f); d = (X - x) * u[0] + (Y - y) * u[1]; o = np.abs((X - x) * n[0] + (Y - y) * n[1]); ph = ((d + o * .6) / 150 + t * 1.7) % 1; chev = np.exp(-((ph - .5) / .16) ** 2); fade = np.clip((n1 - d) / (L * .55), 0, 1); k = m * fade * a; glow = cv2.GaussianBlur(k, (0, 0), 30); sh = cv2.GaussianBlur(k, (0, 0), 12); im *= 1 - (sh * .35)[..., None]
    im[:] = im * (1 - (k * .74)[..., None]) + (k * .74)[..., None] * A(*col); im += (k * chev * 70)[..., None] * A(1, 1, 1) + (glow * 60)[..., None] * A(*col) / 255
def change(t):
    k = hold([(CUTS[1], -37.5, 137.2, 1.10, H - 1030, 0), (CUTS[1] + TURN, -36., 139., .92, 960, 0), (M["blow"] + .3, -35.2, 143.2, .56, 985, 0), (M["flip"], -36.2, 144.0, .50, 985, 0), (END + .4, -37.4, 144.5, .42, 985, 0)], t); c = G.Cam(k[0], k[1], k[2], 42, k[3], 0); im = G.earth(t, c); h = hour(t)
    w = ez(t, CUTS[1] + .3, CUTS[1] + 1.4); im = cover_air(im, c, mean()["jan_t2m"], 1., field(h, "day"), w); im = coast(im, c, (-60, -10, 110, 180), 3); im = streaks(im, c, t, h, 1, .5 * ez(w)) if w > .05 else im; im = front(im, c, h, win(t, M["off"] - .2, END + 1, .6, .3))
    x, y, _ = c.project(*AU["Melbourne"]); up = CUTS[1] + TURN
    # the wind: off the desert, then the whole arrow swings round and it is off the ocean
    fl = M["flip"]; sw = glide(t, word("flips.", fl) - .1, M["off"] + .25); ws = ez(sw); col = tuple(p * (1 - ws) + r * ws for p, r in zip((255, 146, 74), (120, 190, 255))); aa = win(t, M["blow"] - .1, END + 1, .3, .3); wind_arrow(im, x, y, -8 - 172 * sw, 620 - 130 * math.sin(math.pi * sw), col, aa, t, ez(t, M["blow"] - .1, M["blow"] + 1.1))
    if t < up:                                               # Australia goes back the right way up, like a card turning
        q = math.cos(math.pi * glide(t, CUTS[1], up)); s = max(abs(q), .02); src = im[::-1] if q > 0 else im; cy = H / 2; mt = np.float32([[1, 0, 0], [0, s, cy * (1 - s)]]); im = cv2.warpAffine(src.copy(), mt, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE); y = (H - y if q > 0 else y) * s + cy * (1 - s)
    scrim(im, 340, 330, .62); dot(im, x, y, 14, PAPER, 1); ring(im, x, y, t, 1.); text(im, (x + 46, y - 6), "Melbourne", 58, PAPER, 1, "l", sh=1.); place(im, c, -35.28, 149.13, "Canberra", "l", PAPER, ez(t, M["blow"], M["blow"] + .4), None, 40, 24, -4, 8)
    q = win(t, M["blow"] + .3, word("flips.", fl) + .1, .3, .25); big_label(im, (285, 800), "Hot desert", 74, PAPER, q); q = win(t, M["off"] - .1, END + 1, .3, .3); X, Y, _ = c.project(-42.3, 139.5); big_label(im, (262, Y), "Cold ocean", 74, PAPER, q)
    ho = word("forty-two", M["hot"]); title(im, (("One day in", PAPER), ("January 2019.", GOLD)), win(t, M["back"] + .5, M["blow"] - .02, .25, .2), 280, 116, 118); title(im, (("Wind off", PAPER), ("the desert.", WARM)), win(t, M["blow"], ho - .12, .22, .15), 280, 120, 122)
    a = ez(t, ho - .1, ho + .1); u = ez(t, HIT, NINE); v = 42.3 - 11.5 * u; s = ez(u); col = tuple(p * (1 - s) + r * s for p, r in zip(WARM, COLD)); text(im, (W / 2, 330), f"{v:.1f}\u00b0C", 208, col, a, sh=1.); text(im, (W / 2, 480), f"2.{int(round(9 * u)):02d}pm", 84, PAPER, a, sh=1.); text(im, (W / 2, 556), "Melbourne city, 25 January 2019", 38, PAPER, a, sh=1.); text(im, (W / 2, 690), "11.5\u00b0C colder, in nine minutes", 58, COLD, win(t, NINE - .05, END + 1, .2, .3), sh=1.); return im
def scene(t): return world(t) if t < CUTS[0] else why(t) if t < CUTS[1] else change(t)
def cover():
    G.SUN = SUN_N; cam = G.Cam(22.5, 14., .98, 42, 1130, 0); im = G.earth(4., cam); continent(im, cam, math.pi, SL, 1., .30); scrim(im, 420, 300, .5); title(im, (("Athens has a twin.", PAPER), ("It\u2019s upside down.", GOLD)), 1, 385, 114, 122); X, Y, _ = cam.project(37.9, 23.73)
    dot(im, X, Y, 17, GOLD, 1); ring(im, X, Y, 0, 1.2, 46); ring(im, X, Y, 0, .7, 78); text(im, (X + 40, Y - 34), "Athens", 58, COLD, 1, "l", sh=1.); text(im, (X - 40, Y - 14), "Melbourne", 58, GOLD, 1, "r", sh=1.); brand(im); return im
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
