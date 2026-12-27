"""film.py: New Zealand turned over the equator and laid on Italy: what matches, what really does not, and why.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8"))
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
        if re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",")  or len(cur) >= 4 and w.lower() not in ("as", "a", "the", "from", "an", "in", "of", "to", "and", "half", "behind", "than", "three", "one", "those,", "times", "is", "runs") and left(b) >= (2 if len(" ".join(x[2] for x in cur)) > 24 else 3) and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(0, 99)]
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
            if j > st: cv2.polylines(lay, [k[st:j + 1]], False, 255, 5, cv2.LINE_AA, 4)
            st = j + 1
        if lift > .02:
            x, y, v = projv(cam, la, p[:, 1] + s, np.zeros(len(la))); q = np.round(np.stack([x, y], 1)[v] * 8).astype(np.int32)
            if len(q) > 3: cv2.fillPoly(shd, [q], 255, cv2.LINE_AA, 4)
    if lift > .02: im *= 1 - cv2.resize(cv2.GaussianBlur(shd, (0, 0), 4 + 9 * lift), (W, H)).astype(f)[..., None] / 255 * .42 * min(1, lift * 3) * a
    l = lay.astype(f) / 255; m = msk.astype(f)[..., None] / 255; g = cv2.GaussianBlur(l, (0, 0), 10); d = cv2.GaussianBlur(l, (0, 0), 5)
    im *= 1 - np.clip(d * 1.0, 0, .5)[..., None] * a; im *= 1 - m * fill * .5 * a; im += (m * A(255, 190, 100) * fill * (1 + .6 * lift) + g[..., None] * A(255, 168, 78) * 1.25) * a; k = l[..., None] * a; im *= 1 - k; im += k * A(255, 234, 184)
def glide(t, a, b): x = min(max((t - a) / (b - a), 0), 1); return x * x * (3 - 2 * x) * .6 + ez(x) * .4
def hold(keys, t):
    for a, b in zip(keys, keys[1:]):
        if t < b[0]: k = max(0, ez(t, a[0], b[0]) * .82 + (t - a[0]) / (b[0] - a[0]) * .18); return tuple(p + (q - p) * k for p, q in zip(a[1:], b[1:]))
    return keys[-1][1:]
def title(im, L, a, y=300, size=118, step=114, sh=.9):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=sh)
def scrim(im, y, s, k): im *= 1 - (np.exp(-((np.arange(H, dtype=f) - y) / s) ** 2) * k)[:, None, None]
@lru_cache(None)
def photo(n): return cv2.imread(f"{HERE}/data/{n}.jpg")[..., ::-1].astype(f)
def pic(n, cx, cy, w, ow=W, oh=H):
    """A window w source pixels wide around (cx, cy), at ow x oh, sampled finely enough not to shimmer."""
    p = photo(n); k = w / ow; b = max(1, k); X = np.float32([[k, 0, cx - k * (ow - 1) / 2], [0, k, cy - k * (oh - 1) / 2]]); return cv2.warpAffine(cv2.GaussianBlur(p, (0, 0), .42 * b) if b > 1.15 else p, X, (ow, oh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
@lru_cache(None)
def round_mask(w, h, r=26): m = Image.new("L", (w * 4, h * 4), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), r * 4, fill=255); return np.asarray(m.resize((w, h), Image.LANCZOS)).astype(f) / 255
def flow(cam, t, pts, spread, n, speed, col, i0=0, w=2.4, cross=1.):
    from scipy.interpolate import PchipInterpolator
    C = [PchipInterpolator(np.linspace(0, 1, len(pts)), [p[k] for p in pts]) for k in (0, 1)]; L = []
    for g in gusts()[i0:i0 + n]:
        u = (g[1] + t * speed * (.7 + .6 * g[2])) % 1; o = (g[0] - .5) * 2 * spread; q = np.linspace(max(0, u - .2), u, 16); P_ = [cam.project(float(C[0](v)) + o * (1 - cross), float(C[1](v)) + o * cross, .004) for v in q]; L.append(([p[:2] for p in P_], [(v - u + .2) / .2 * math.sin(math.pi * u) ** .5 * p[2] * (.55 + .45 * g[2]) for v, p in zip(q, P_)], w + 1.4 * g[4], col))
    return L
def halo(im, x, y, t, q, r=32):
    Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - r - 8 * math.sin(t * 6)) / 3.6) ** 2) * 150 * q)[..., None].astype(f) * A(1, .86, .56)
def parallel(im, cam, la, a, a0=-150, a1=60, w=2.2, c=(244, 190, 112)):
    if a > .01: strokes(im, [(q, [.95] * len(q), w, c) for q in seg(cam, la, a0, a1, 260)], 5, a)
# ---------- New Zealand on Italy
SH = -159.3; END = M["alps_end"] + .35; G.SUN = np.array([.35, .10, .60]); ICEB = (150, 205, 255)
Z = dict(Aoraki=(-43.595, 170.142), Haast=(-43.95, 168.62), Taranaki=(-39.297, 174.064), Cropp=(-43.07, 170.96), Milford=(-44.671, 167.926))
I = dict(Pisa=(43.723, 10.397), Riviera=(44.135, 9.684), Marsili=(39.284, 14.398), Siena=(43.318, 11.331))
def nz(n): return -Z[n][0], Z[n][1] + SH                                                 # where a New Zealand place lands
FL0, FL1 = .12, M["hook_end"] + .80; SL0, SL1 = word("across") - .25, word("exactly") + .10; LAND = SL1
def theta(t): return math.pi * glide(t, FL0, FL1)
def slide(t): return SH * glide(t, SL0, SL1)
def follow(t):
    """The camera stays on New Zealand all the way over the equator and all the way round to Europe."""
    u, v = glide(t, FL0, FL1), glide(t, SL0, SL1); a, b = math.sin(math.pi * u), math.sin(math.pi * v); e = ez(t, FL1 - .5, FL1 + .7)
    return G.Cam(-41 * math.cos(math.pi * u) - 5 * b + .4 * v, 172.5 + 4 * e * (1 - v) - 159.9 * v, .56 + .15 * e * (1 - v) - .10 * v + 1.05 * a + .62 * b, 42, 1030 - 20 * e + 60 * a)
CAM = [(LAND + .12, 41.4, 12.6, .46, 1010, 0), (M["what_end"] - .45, 41.4, 12.6, .44, 1010, 0),
       (M["peak"] + 1.35, 43.60, 10.65, .082, 1290, 0), (M["tower_end"] + .35, 43.60, 10.65, .074, 1290, 0), (M["peng"] + .8, 44.05, 9.50, .082, 1290, 0), (M["peng_end"] + .10, 44.05, 9.50, .074, 1290, 0), (M["volc"] + 1.45, 39.29, 14.58, .088, 1290, 0), (M["under_end"] + .05, 39.29, 14.58, .074, 1290, 0),
       (M["diff"] + 1.2, 43.19, 11.50, .090, 1430, 0), (M["cropp_end"] + .6, 43.19, 11.50, .084, 1430, 0)]
ITA = [(M["alps"] - .3, 43.4, 11.0, .34, 1060, 0), (END + .5, 44.8, 10.7, .27, 1060, 0)]
NZL = [(M["wind"] - .4, -42.4, 161, .72, 1030, 0), (word("slam") - .3, -42.6, 164.5, .56, 1030, 0), (M["wind_end"] + .5, -43.5, 169.0, .27, 1060, 0)]
def hold(keys, t):
    """Between two keys: an even zoom (same rate all the way), rising a little when there is far to go."""
    for a, b in zip(keys, keys[1:]):
        if t < b[0]:
            k = max(0, ez(t, a[0], b[0]) * .55 + glide(t, a[0], b[0]) * .35 + min(max((t - a[0]) / (b[0] - a[0]), 0), 1) * .10); far = math.hypot(b[1] - a[1], (b[2] - a[2]) * .72) if max(a[3], b[3]) < .2 else 0
            o = [p + (q - p) * k for p, q in zip(a[1:], b[1:])]; z = a[3] * (b[3] / a[3]) ** k; g = (z - a[3]) / (b[3] - a[3]) if a[3] / b[3] > 1.6 else k; o[0], o[1] = a[1] + (b[1] - a[1]) * g, a[2] + (b[2] - a[2]) * g; o[2] = z + .022 * far * math.sin(math.pi * k); return tuple(o)
    return keys[-1][1:]
def cam_at(K, t): k = hold(K, t); return G.Cam(k[0], k[1], k[2], 42, k[3], k[4])
def mark(im, xy, n, side, col, a, size=54, dx=40, dy=0, r=17):
    if a > .01: x, y = xy[:2]; dot(im, x, y, r, col, a); text(im, (x + (dx if side == "l" else -dx), y + dy), n, size, col, a, side, sh=1.)
def pop(im, x, y, t, t0, col, a, r=23):
    """A strong dot: a white core, a clean bright ring, and one pulse going out each second and a half."""
    q = ez(t, t0 - .1, t0 + .15) * a
    if q <= .01: return
    r *= 1 + .55 * math.exp(-max(t - t0, 0) / .16); Y, X = np.ogrid[:H, :W]; d = np.hypot(X + .5 - x, Y + .5 - y); u = max(t - t0, 0) / 1.5 % 1; dot(im, x, y, r, col, q)
    for R, w, g in ((r + 13, 3.4, 1.), (r + 16 + 90 * u, 4 + 4 * u, .85 * (1 - u) ** 1.4)): k = (np.exp(-((d - R) / w) ** 2) * g * q)[..., None].astype(f); im *= 1 - k; im += k * A(*col)
def pair(im, p, q, t, tp, tq, a, near, km):
    """Two places tied by a line, with the distance between them."""
    (x0, y0), (x1, y1) = p[:2], q[:2]; g = ez(t, tq - .1, tq + .35); xe, ye = x0 + (x1 - x0) * g, y0 + (y1 - y0) * g
    if t > tq - .1: strokes(im, [([(x0, y0), (xe, ye)], [1.], 9, PAPER)], 4, a * .95)
    pop(im, x0, y0, t, tp, GOLD, a); pop(im, x1, y1, t, tq, COLD, a); k = ez(t, tq + .3, tq + .6) * a; text(im, (near[0], near[1]), km, 44, PAPER, k, sh=1.)
def loop(im, cam, lines, col, a, fill=.10, w=3, tf=None):
    """A country's outline, drawn wherever tf puts its points."""
    if a <= .01: return
    lay, msk = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    for p in lines:
        la, lo = tf(p) if tf else (p[:, 0], p[:, 1]); x, y, v = projv(cam, la, lo, np.zeros(len(la))); k = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
        if v.all(): cv2.fillPoly(msk, [k], 255, cv2.LINE_AA, 4); cv2.polylines(lay, [k], True, 255, w, cv2.LINE_AA, 4)
    l = lay.astype(f) / 255; m = msk.astype(f)[..., None] / 255; g = cv2.GaussianBlur(l, (0, 0), 10); d = cv2.GaussianBlur(l, (0, 0), 5); c = A(*col); im *= 1 - np.clip(d, 0, .5)[..., None] * a; im += (m * c * fill + g[..., None] * c * 1.1) * a; k = l[..., None] * a; im *= 1 - k; im += k * (c * .55 + 255 * .45)
@lru_cache(None)
def italy():
    a = G.data()["uk_italy"].astype(float); b = np.flatnonzero(np.isnan(a[:, 0])); return [p[~np.isnan(p[:, 0])] for p in np.split(a, b) if len(p) > 4]
def peaks(im, cam, n, a, col, mir=False, lo_m=1300, sweep=1.):
    """The real high ground, lit up: Italy's Alps, or New Zealand's, at home or mirrored on to Italy."""
    if a <= .01: return
    X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / cam.f, (cam.cy - np.arange(H) - .5) / cam.f); _, p, hit, _, _, _ = G.sphere(cam, X, Y, 1.); la, lo = G.ll(p)
    if mir: la, lo = -la, lo - SH
    v = G.close(n, "high", la, lo) / 255 * 3000 * G.inside(n, la, lo) * hit; k = np.clip((v - lo_m) / 900, 0, 1) * (G.S(la, 43.9, 44.6) * G.S(-lo, -14.8, -14.2) * G.S(lo, 5.2, 6.0) if n == "it" else G.S(-la, 41.2, 42.0)); k = k * (G.S(5. + sweep * 12 - lo, 0, 1.5) if n == "it" and sweep < 1 else 1); k = k.astype(f); im += (k[..., None] * A(*col) * .62 + cv2.GaussianBlur(k, (0, 0), 14)[..., None] * A(*col) * .55) * a
def card(im, src, cx, cy, w, h, col, tag, a, xy=None, live=0.):
    """A photograph beside the map, tied to its own dot by a fine line."""
    if a <= .01: return
    cy = cy + 26 * (1 - a); top, lft = int(round(cy - h / 2)), int(round(cx - w / 2))
    if xy is not None: x, y = xy[:2]; strokes(im, [([(cx, top + h), (cx, top + h + 18), (x + (cx - x) * .10, y - 40)], [a, a], 5, col)], 4, 1.)
    m = round_mask(w, h); sh = np.zeros((H, W), f); sh[top:top + h, lft:lft + w] = m; im *= 1 - cv2.GaussianBlur(sh, (0, 0), 20)[..., None] * .55 * a
    e = round_mask(w + 8, h + 8, 30)[..., None] * a; r = im[top - 4:top + h + 4, lft - 4:lft + w + 4]; r *= 1 - e; r += e * A(*col); p = pic(src[0], src[1], src[2], src[3] * (1 - .06 * min(live, 1.3)), w, h); g = np.linspace(0, 1, h, dtype=f)[:, None, None]; p = np.clip(p * (1 - .6 * np.clip((g - .72) / .28, 0, 1)), 0, 255); k = m[..., None] * a; r = im[top:top + h, lft:lft + w]; r *= 1 - k; r += k * p; text(im, (cx, top + h - 36), tag, 38, col, a, sh=1.)
def ripple(im, x, y, g):
    if -.02 <= g < 1.05: Y, X = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(X - x, (Y - y) / .92) - 24 - 300 * max(g, 0) ** .6) / (14 + 44 * g)) ** 2) * 105 * (1 - ez(g, 0, 1.05)))[..., None] * A(1, .80, .56)
def rainfall(im, cam, t, a):
    """Rain on the west side of New Zealand's Alps: a bank of cloud against the range, rain under it."""
    if a <= .01: return
    lay = np.zeros((H, W), f); L = []; at = lambda u, o: (-45.6 + 3.5 * u + o * .30, 166.7 + 4.9 * u - o * .42)
    for g in np.random.default_rng(13).random((130, 4)): la, lo = at(g[0], 1.3 * (g[1] - .62)); x, y, _ = cam.project(la, lo); cv2.circle(lay, (int(x + 12 * math.sin(t * .7 + 9 * g[2])), int(y - 84 + 26 * (g[3] - .5))), int(18 + 34 * g[2]), .40 + .4 * g[3], -1, cv2.LINE_AA)
    for g in np.random.default_rng(12).random((380, 4)):
        la, lo = at(g[0], 1.4 * (g[1] - .62)); x, y, _ = cam.project(la, lo); u = (g[2] + t * 1.6) % 1; y0 = y - 78 + 100 * u; L.append(([(x + 4 - 14 * u, y0 - 24), (x - 14 * u, y0)], [math.sin(math.pi * u) * .8], 1.6 + .9 * g[3], (186, 216, 255)))
    k = cv2.GaussianBlur(lay, (0, 0), 24)[..., None] * a * .72; im *= 1 - k; im += k * A(214, 220, 244); strokes(im, L, 1.5, a)
ITC = (41.9, 12.35)
def beside(im, cam, a):
    """Italy's own outline, set down at the same size next to the turned-over New Zealand."""
    loop(im, cam, italy(), (150, 205, 255), a, .16, 4, lambda p: (p[:, 0] - .9, p[:, 1] + 172.8)); x, y, _ = cam.project(45.9, 188.6); return x, y
def column(im, x, y0, m, t, t0, t1, col, a, px):
    """Rain gathered in a glass: m metres deep, to scale."""
    if a <= .01: return
    h = max(m * px * ez(t, t0, t1), 0); w = 74; top = y0 - m * px
    Y, X = np.mgrid[:H, :W].astype(f); wave = 3.2 * np.sin(X * .11 + t * 6); s = y0 - h + wave; bx = np.clip(w - np.abs(X + .5 - x) + .5, 0, 1); k = bx * np.clip(Y - s + .5, 0, 1) * np.clip(y0 - Y, 0, 1) * a * (h > 2)
    sheen = .80 + .28 * np.exp(-(((X - x) / w + .45) / .22) ** 2) + .10 * np.sin(Y * .02 + t * 3); c = A(*col); im *= 1 - k[..., None] * .86; im += (k * .86 * sheen)[..., None] * c * .92; e = np.exp(-((Y - s) / 4) ** 2) * bx * a * (h > 2); im += e[..., None] * 150
    g = ez(t, t0 - .2, t0 + .2) * a; strokes(im, [([(x - w, top - 26), (x - w, y0), (x + w, y0), (x + w, top - 26)], [1, 1, 1], 4, (226, 236, 255))], 3, g * .9)
    if t0 < t < t1 + .4:
        r = np.random.default_rng(4).random((60, 3)); L = []
        for q in r: u = (q[1] + t * 1.9) % 1; yy = 400 + (y0 - h - 400) * u; xx = x + (q[0] - .5) * 2 * (w - 8); L.append(([(xx, yy - 46), (xx, yy)], [.85 * math.sin(math.pi * u)], 2.6, (190, 220, 255)))
        strokes(im, L, 2, a)
def figure(im, x, y0, px, a):
    """A person, 1.7 m."""
    h = 1.7 * px; m = np.zeros((H, W), np.uint8); q = lambda v: int(round(v * 16)); cv2.circle(m, (q(x), q(y0 - h * .925)), q(h * .072), 255, -1, cv2.LINE_AA, 4)
    for p, w in (([(0, .80), (0, .48)], .17), ([(-.045, .48), (-.06, .03)], .085), ([(.045, .48), (.06, .03)], .085), ([(-.10, .79), (-.15, .47)], .055), ([(.10, .79), (.15, .47)], .055)): cv2.line(m, *[(q(x + a_ * h), q(y0 - b_ * h)) for a_, b_ in p], 255, max(1, int(w * h)), cv2.LINE_AA, 4)
    k = m.astype(f)[..., None] / 255 * a; im *= 1 - k; im += k * A(*PAPER)
def house(im, x, y0, px, a):
    """A two-storey house, 8 m to the ridge."""
    u = px; P = [(-2.4, 0), (-2.4, 5.3), (0, 8), (2.4, 5.3), (2.4, 0)]; p = [(x + a_ * u, y0 - b_ * u) for a_, b_ in P]; m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.array(p) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); k = m.astype(f)[..., None] / 255 * a * .62; im *= 1 - k; im += k * A(46, 44, 84); strokes(im, [(p + [p[0]], [1] * 5, 4, (236, 214, 190))], 3, a * .9)
    for wx, wy in ((-1.6, 3.4), (.85, 3.4), (-1.6, .9)): b = [(x + (wx + d) * u, y0 - (wy + e) * u) for d, e in ((0, 0), (0, 1.1), (.75, 1.1), (.75, 0))]; m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.array(b) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); k = m.astype(f)[..., None] / 255 * a; im *= 1 - k; im += k * A(255, 206, 128)
    b = [(x + d * u, y0 - e * u) for d, e in ((.75, 0), (.75, 2.1), (1.7, 2.1), (1.7, 0))]; strokes(im, [(b, [1] * 3, 4, (236, 214, 190))], 2, a * .8)
def on_italy(t):
    cam = follow(t) if t < LAND + .05 else cam_at(CAM, t); im = G.earth(t, cam); th, s = theta(t), slide(t); a = win(t, FL0 - .2, SL0 + 1.2, .3, .5)
    if a > .01:
        parallel(im, cam, 0, a, 60, 285, 4.2, (255, 214, 140)); x, y, v = cam.project(0, 150 + s); b = win(t, FL0 - .1, M["looks"] + .1, .25, .3)
        ye = cam.project(0, 160)[1]; text(im, (150, ye - 40), "Equator", 50, GOLD, b * v * ez(ye, 500, 580) * (1 - ez(ye, 1420, 1500)), sh=1.)
    near = 1 - ez(t, M["peak"], M["peak"] + 1.) * .45; continent(im, cam, th, s, near, .16 if t < LAND else .10); loop(im, cam, italy(), (150, 205, 255), win(t, LAND - .5, M["peak"] + .7, .5, .6) * .9, .05, 4)
    title(im, (("Flip New Zealand", PAPER), ("over the equator...", GOLD)), 1 - ez(t, M["looks"] - .30, M["looks"] - .06), 262, 104, 112)
    b = win(t, word("italy,") - .55, SL0 + .15, .4, .35); x, y = beside(im, cam, b); title(im, (("Kind of looks like", PAPER), ("Italy?", COLD)), win(t, M["looks"], M["slide"] + .02, .22, .2), 262, 104, 118)
    if b > .01: text(im, (x, 1420), "Italy", 58, COLD, b, sh=1.); text(im, (cam.project(41, 170.4)[0], 1420), "New Zealand", 58, GOLD, b, sh=1.)
    title(im, (("Slide it across", PAPER), ("to Europe...", GOLD)), win(t, M["slide"], LAND - .02, .22, .18), 262, 110, 114); title(im, (("Right on", PAPER), ("the boot!", GOLD)), win(t, word("right") - .08, M["what"] - .02, .18, .2), 262, 128, 124); ripple(im, *cam.project(41.2, 12.8)[:2], t - LAND)
    title(im, (("So what lands", PAPER), ("where?", GOLD)), win(t, M["what"], M["peak"] - .02, .22, .2), 262, 118, 120)
    dim = win(t, M["peak"] + .3, M["wind"] - .1, .8, .3) * .42; im *= 1 - dim; im += A(12, 10, 30) * dim * .5
    # the mountain and the tower
    T = M["tower"]; w = word("leaning"); a = win(t, M["peak"] + .85, M["peng"] + .15, .35, .3); p, q = cam.project(*nz("Aoraki")), cam.project(*I["Pisa"]); tq = word("pisa") - .35
    if a > .01:
        pair(im, p, q, t, M["peak"] + 1.1, tq, a, ((p[0] + q[0]) / 2, max(p[1], q[1]) + 118), "39 km  ·  24 miles"); b = ez(t, M["peak"] + .95, M["peak"] + 1.3) * a; c = ez(t, w - .15, w + .2) * a; card(im, ("pisa", 640, 1130, 1130), 224, 770, 370, 620, COLD, "Leaning by 1178" if t > T + .9 else "Pisa", c, q, (t - w) / 7); card(im, ("aoraki", 420, 400, 760), 734, 770, 590, 620, GOLD, "People arrive after about 1250" if t > word("settled") - .1 else "Aoraki / Mount Cook", b, p, (t - M["peak"]) / 8)
        text(im, (q[0] - 38, q[1] + 6), "Pisa", 56, COLD, ez(t, tq, tq + .3) * a, "rm", sh=1.); text(im, (p[0] + 40, p[1] + 40), "Aoraki", 56, GOLD, b, "lm", sh=1.)
    title(im, (("New Zealand's", PAPER), ("highest mountain...", GOLD)), win(t, M["peak"], w - .08, .22, .18), 252, 104, 110); title(im, (("...down the road", PAPER), ("from Pisa.", COLD)), win(t, w - .08, T - .02, .18, .2), 252, 108, 114); k = word("before", T); title(im, (("That tower was", PAPER), ("already leaning...", COLD)), win(t, T, k - .02, .22, .18), 252, 108, 112); title(im, (("...before anyone settled", PAPER), ("in New Zealand.", GOLD)), win(t, k, M["peng"] - .02, .18, .2), 252, 90, 112)
    # penguins on the Riviera
    P = M["peng"]; r = word("riviera") - .4; a = win(t, P + .3, M["volc"] + .15, .35, .3); p, q = cam.project(*nz("Haast")), cam.project(*I["Riviera"])
    if a > .01:
        pair(im, p, q, t, P + .6, r, a, ((p[0] + q[0]) / 2, max(p[1], q[1]) + 118), "37 km  ·  23 miles"); card(im, ("tawaki", 640, 660, 1000), 282, 750, 470, 560, GOLD, "Tawaki penguin", a, p, (t - P) / 5); card(im, ("vernazza", 560, 398, 650), 798, 750, 470, 560, COLD, "Cinque Terre", ez(t, r - .1, r + .25) * a, q, (t - r) / 4); text(im, (p[0] - 40, p[1] + 34), "Penguins", 56, GOLD, ez(t, P + .6, P + .9) * a, "rm", sh=1.); text(im, (q[0] + 40, q[1] - 6), "Riviera", 56, COLD, ez(t, r, r + .3) * a, "lm", sh=1.)
    title(im, (("Penguins...", GOLD), ("on the Riviera!", COLD)), win(t, P, M["volc"] - .02, .22, .2), 252, 116, 118)
    # two volcanoes, one under the sea
    V, U = M["volc"], M["under"]; n = word("another"); a = win(t, V + .95, M["diff"] + .15, .35, .3); p, q = cam.project(*nz("Taranaki")), cam.project(*I["Marsili"])
    if a > .01:
        x, y = q[:2]; g = ez(t, n - .1, n + .8) * a; Y, X = np.ogrid[:H, :W]; im += (np.exp(-(((X - x) * .94 + (Y - y) * .34) / 62) ** 2 - (((Y - y) * .94 - (X - x) * .34) / 150) ** 2) * g * (.8 + .2 * math.sin(t * 5)))[..., None].astype(f) * A(255, 104, 52) * .8
        pair(im, p, q, t, V + 1.15, n, a, ((p[0] + q[0]) / 2, max(p[1], q[1]) + 118), "31 km  ·  19 miles"); card(im, ("taranaki", 930, 420, 680), 798, 750, 470, 560, GOLD, "Mount Taranaki", a, p, (t - V) / 8); card(im, ("marsili", 520, 460, 740), 282, 750, 470, 560, WARM, "Marsili, underwater", ez(t, U - .1, U + .25) * a, q, (t - U) / 5); text(im, (p[0] + 40, p[1] + 40), "Taranaki", 56, GOLD, a, "lm", sh=1.); text(im, (q[0] - 40, q[1] + 40), "Marsili", 56, WARM, ez(t, n, n + .3) * a, "rm", sh=1.)
    title(im, (("This volcano lands", GOLD), ("beside another one.", PAPER)), win(t, V, U - .02, .22, .2), 252, 102, 112); k = word("because"); title(im, (("One of Europe's", PAPER), ("biggest volcanoes...", WARM)), win(t, U, k - .1, .22, .18), 252, 108, 112); title(im, (("...hidden", PAPER), ("under the sea.", COLD)), win(t, k - .1, M["diff"] - .02, .18, .2), 252, 116, 116)
    # the rain, to scale
    D, S_, C = M["diff"], M["siena"], M["cropp"]; e = word("eleven"); a = win(t, D + .7, M["wind"] + .2, .4, .3); px = 78
    if a > .01:
        p, q = cam.project(*nz("Cropp")), cam.project(*I["Siena"]); c = ez(t, C, C + .3) * a; g = ez(t, S_, S_ + .3) * a; B = 1285; x0, x1 = 196, 850
        for d, x, k, col in ((q, x0, g, COLD), (p, x1, c, GOLD)): strokes(im, [([(x, B + 4), (x, B + 30), (d[0], d[1] - 38)], [k, k], 5, col)], 4, 1.)
        house(im, 584, B, px, c); figure(im, x0 + 150, B, px, g); column(im, x0, B, .825, t, S_ + .3, word("centimetres"), (112, 172, 255), g, px); column(im, x1, B, 11.364, t, C + .5, M["cropp_end"] + .05, (112, 172, 255), c, px); pop(im, q[0], q[1], t, S_, COLD, a); pop(im, p[0], p[1], t, C + .1, GOLD, a)
        text(im, (q[0] - 48, q[1] + 6), "Siena", 56, COLD, g, "rm", sh=1.); text(im, (p[0] + 48, p[1] + 18), "Cropp River", 52, GOLD, c, "lm", sh=1.); k = ez(t, word("eighty") - .1, word("eighty") + .2) * a; text(im, (x0 + 24, B - 262), "80 cm", 88, PAPER, k, sh=1.); text(im, (x0 + 24, B - 188), "32 inches", 44, PAPER, k, sh=1.)
        v = 11.4 * ez(t, C + .5, M["cropp_end"] + .05); text(im, (x1 - 105, 470), f"{v:.1f} m", 104, PAPER, c, "rm", sh=1.); text(im, (x1 - 105, 556), "447 inches", 48, PAPER, ez(t, e, e + .3) * a, "rm", sh=1.)
    title(im, (("The big", PAPER), ("difference? Rain.", ICEB)), win(t, D, S_ - .05, .22, .2), 262, 116, 118); title(im, (("A year of rain", PAPER),), win(t, S_ - .05, M["wind"] - .02, .22, .2), 290, 116)
    return im
def wall(t):
    cam = cam_at(ITA, t); im = G.earth(t, cam); w = M["alps"]; loop(im, cam, italy(), (150, 205, 255), .9, .08, 4); a = ez(t, w, w + .4); peaks(im, cam, "it", a, ICEB, False, 1200, ez(t, w, w + 1.2)); C = flow(cam, t, [(52.5, 9), (50, 9.6), (48.2, 10.2), (47.2, 10.6)], 6.5, 110, .42, (176, 208, 255), 0, 3., 1.); k = im.copy(); strokes(k, C, 4, a * .95); y0 = cam.project(47.3, 10.4)[1]; k -= im; im += k * np.clip((y0 + 20 - np.arange(H, dtype=f)) / 90, 0, 1)[:, None, None]
    title(im, (("Italy hides", PAPER), ("behind the Alps.", ICEB)), ez(t, w - .05, w + .2), 262, 116, 118); x, y, _ = cam.project(46.6, 10.4); text(im, (x, y), "The Alps", 58, PAPER, ez(t, w + .3, w + .7), sh=1.); return im
def gale(t):
    cam = cam_at(NZL, t); im = G.earth(t, cam); loop(im, cam, outline(), (255, 196, 112), .85, .08, 4); s = word("slam"); w = M["wind"]; r = ez(t, s - .3, s + .3); peaks(im, cam, "nz", ez(t, w + .2, w + .8), ICEB)
    strokes(im, flow(cam, t, [(-42.6, 143), (-41.7, 151), (-42.6, 160), (-43.9, 169.4)], 4.6, 170, .34, (196, 216, 255), 0, 3., .1), 4, ez(t, w - .1, w + .4) * (1 - .45 * r)); rainfall(im, cam, t, r); q = word("thousand"); k = win(t, q - .1, s + .1, .3, .25)
    if k > .01: p0, p1 = cam.project(-46.6, 148.2), cam.project(-46.6, 166.0); y = (p0[1] + p1[1]) / 2; x0, x1 = max(p0[0], 60), p1[0]; strokes(im, [([(x0, y), (x1, y)], [.95], 5, PAPER), ([(x1 - 20, y - 16), (x1, y), (x1 - 20, y + 16)], [1, 1], 5, PAPER)], 4, k); text(im, ((x0 + x1) / 2, y + 52), "1,000 miles of ocean", 50, PAPER, k, sh=1.)
    title(im, (("Wet winds cross", PAPER), ("a whole ocean...", ICEB)), win(t, w, s - .02, .22, .2), 262, 112, 116); title(im, (("...and hit", PAPER), ("a wall of mountains.", ICEB)), win(t, s - .02, M["alps"] - .1, .2, .2), 262, 100, 114); return im
SC = [(-9, M["wind"] - .1, on_italy), (M["wind"] - .1, M["alps"] - .2, gale), (M["alps"] - .2, 99, wall)]
def scene(t):
    for i, (a, b, q) in enumerate(SC):
        if a <= t < b:
            im = q(t)
            if i and t < a + .35: k = ez(t, a, a + .35); im = SC[i - 1][2](t) * (1 - k) + im * k
            return im
def cover():
    cam = G.Cam(41.2, 12.6, .43, 42, 1080, 0); im = G.earth(0, cam); continent(im, cam, math.pi, SH, 1., .55); loop(im, cam, italy(), (150, 205, 255), 1., .05, 4); scrim(im, 400, 250, .55); title(im, (("Flip New Zealand", PAPER), ("and it's Italy", GOLD)), 1, 340, 112, 126); text(im, (W / 2, 1600), "warmsector.com", 31, PAPER, .92, sh=.7); return np.clip(im, 0, 255).astype(np.uint8)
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
