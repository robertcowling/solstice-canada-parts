"""film.py: Norway turned over the equator and laid on Antarctica: what matches, what does not, and why.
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
def turn(la, th): return la * math.cos(th), np.abs(np.radians(la)) * math.sin(th) * .20      # a page turning about the equator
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
# ---------- Norway on Antarctica
END = M["back"] + .1; G.SUN = np.array([.45, .15, .10]); ICEB = (170, 214, 255); SH = 0.
P = dict(Oslo=(59.913, 10.752), Tromso=(69.649, 18.956), Trondheim=(63.430, 10.395)); TROLL = (-72.012, 2.535); EMP = (-69.6, 15.1)
def fl(n): return -P[n][0], P[n][1]                                                       # where a Norwegian place lands
FL0, FL1 = word("over") - .25, word("antarctica") - .02
def theta(t): return math.pi * glide(t, FL0, FL1)
CAM = [(FL0 - .15, 64.5, 15, .50, 1010, 0), ((FL0 + FL1) / 2, 0, 15, 1.95, 1130, 0), (FL1 + .35, -65, 15, .56, 1010, 0), (M["oslo_end"], -65, 15, .52, 1010, 0), (M["tromso"] + 1.0, -68.4, 17, .38, 1260, 0), (M["tromso_end"] + .1, -68.4, 17, .35, 1260, 0), (M["claim"] + 1.2, -74, 13, .92, 1050, 0), (M["troll"], -74, 13, .88, 1050, 0), (M["troll"] + 1.1, -70.6, 8, .44, 1290, 0), (M["alike"] + .4, -70.6, 8, .42, 1290, 0)]
NOR = [(M["warm"] - .3, 60, 4, .86, 1030, 0), (M["warm_end"], 63, 7, .74, 1030, 0), (M["open"] + 1.4, 69, 15, .36, 1080, 0), (M["round"] + .3, 69.2, 16, .33, 1080, 0)]
RND = [(M["round"] - .3, -83, 15, 2.15, 1040, 0), (M["ice"] + .3, -80, 15, 1.95, 1040, 0)]
FRZ = [(M["ice"] - .3, -66, 15, .74, 1060, 0), (M["minus"] + .3, -63.5, 14, .62, 1060, 0)]
def cam_at(K, t): k = hold(K, t); return G.Cam(k[0], k[1], k[2], 42, k[3], k[4])
def mark(im, xy, n, side, col, a, size=46, dx=26, dy=0, r=10):
    if a > .01: x, y = xy[:2]; dot(im, x, y, r, col, a); text(im, (x + (dx if side == "l" else -dx), y + dy), n, size, col, a, side, sh=1.)
def loop(im, cam, lines, col, a, fill=.10, w=3, tf=None):
    """A country's outline, drawn wherever tf puts its points."""
    if a <= .01: return
    lay, msk = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    for p in lines:
        la, lo = tf(p) if tf else (p[:, 0], p[:, 1]); x, y, v = projv(cam, la, lo, np.zeros(len(la))); k = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
        if v.all(): cv2.fillPoly(msk, [k], 255, cv2.LINE_AA, 4); cv2.polylines(lay, [k], True, 255, w, cv2.LINE_AA, 4)
    l = lay.astype(f) / 255; m = msk.astype(f)[..., None] / 255; g = cv2.GaussianBlur(l, (0, 0), 10); d = cv2.GaussianBlur(l, (0, 0), 5); c = A(*col); im *= 1 - np.clip(d, 0, .5)[..., None] * a; im += (m * c * fill + g[..., None] * c * 1.1) * a; k = l[..., None] * a; im *= 1 - k; im += k * (c * .55 + 255 * .45)
def card(im, src, cx, cy, w, h, col, tag, a, xy=None, live=0.):
    """A photograph beside the map, tied to its own dot by a fine line."""
    if a <= .01: return
    cy = cy + 22 * (1 - a); top, lft = int(round(cy - h / 2)), int(round(cx - w / 2))
    if xy is not None: x, y = xy[:2]; strokes(im, [([(cx, top + h), (cx, top + h + 22), (x, y - 16)], [a, a], 3, col)], 4, .9)
    m = round_mask(w, h); sh = np.zeros((H, W), f); sh[top:top + h, lft:lft + w] = m; im *= 1 - cv2.GaussianBlur(sh, (0, 0), 20)[..., None] * .55 * a
    e = round_mask(w + 8, h + 8, 30)[..., None] * a; r = im[top - 4:top + h + 4, lft - 4:lft + w + 4]; r *= 1 - e; r += e * A(*col); p = pic(src[0], src[1], src[2], src[3] * (1 - .05 * live), w, h); g = np.linspace(0, 1, h, dtype=f)[:, None, None]; p = np.clip(p * (1 - .6 * np.clip((g - .72) / .28, 0, 1)), 0, 255); k = m[..., None] * a; r = im[top:top + h, lft:lft + w]; r *= 1 - k; r += k * p; text(im, (cx, top + h - 34), tag, 34, col, a, sh=1.)
def ripple(im, x, y, g):
    if -.02 <= g < 1.05: Y, X = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(X - x, (Y - y) / .92) - 24 - 300 * max(g, 0) ** .6) / (14 + 44 * g)) ** 2) * 105 * (1 - ez(g, 0, 1.05)))[..., None] * A(1, .80, .56)
FLIP = lambda p: (-p[:, 0], p[:, 1])
def claim(im, cam, a):
    """Dronning Maud Land: 20 degrees west to 45 degrees east, coast to pole."""
    if a <= .01: return
    X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / cam.f, (cam.cy - np.arange(H) - .5) / cam.f); _, p, hit, _, _, _ = G.sphere(cam, X, Y, 1.); la, lo = G.ll(p); lnd = G.close("an", "land", la, lo) / 255 * (la < -60) if False else np.clip(G.S(-la, 69.2, 70.2), 0, 1); k = ((lo > -20) & (lo < 45) & hit).astype(f) * lnd.astype(f); im += k[..., None] * A(255, 190, 100) * .20 * a
    for l in (-20, 45): q = [cam.project(la_, l) for la_ in np.linspace(-89.6, -69.5, 60)]; strokes(im, [([v[:2] for v in q], [.95 * v[2] for v in q], 3.4, GOLD)], 5, a)
def on_ice(t):
    G.MONTH = 1.; cam = cam_at(CAM, t); im = G.earth(t, cam); th = theta(t); a = win(t, FL0 - .1, FL1 + .3, .3, .5)
    parallel(im, cam, 0, a * .9, -70, 100, 2.6, (206, 212, 255))
    if a > .2: x, y, v = cam.project(0, 38); text(im, (min(x, 930), y - 36), "Equator", 36, (206, 212, 255), a * v, sh=1.)
    c = win(t, M["funny"] + .3, M["alike"] + .5, .5, .3); claim(im, cam, c); continent(im, cam, th, 0, 1 - .45 * c, .20)
    o, r = cam.project(*fl("Oslo")), cam.project(*fl("Tromso")); a = win(t, M["oslo"] - .1, M["funny"], .3, .3); mark(im, o, "Oslo", "l", GOLD, a, 54, 30)
    title(im, (("Oslo's in the", PAPER), ("Southern Ocean.", ICEB)), win(t, M["oslo"], M["tromso"] - .02, .25, .2), 262, 112, 112)
    a = win(t, M["tromso"] + .15, M["funny"] + .1, .35, .3); card(im, ("tromso", *VIEW["tromso"]), W / 2, 715, 800, 500, GOLD, "Tromsø, 80,000 people", a, r, (t - M["tromso"]) / 6); mark(im, r, "Tromsø", "l", GOLD, a, 54, 30, 14); w = word("lands", M["tromso"]); title(im, (("Tromsø lands on", GOLD), ("the edge of the ice.", ICEB)), win(t, w - .1, M["funny"] - .02, .25, .2), 252, 104, 108); title(im, (("Tromsø: a city, a", GOLD), ("university, a football team.", PAPER)), win(t, M["tromso"], w - .12, .25, .2), 262, 82, 96)
    title(im, (("Norway already claims", GOLD), ("this bit of Antarctica.", PAPER)), win(t, M["claim"] - .5, M["troll"] - .02, .25, .2), 262, 90, 106); x, y, v = cam.project(-79.5, 13); text(im, (x, y), "Claimed by Norway", 46, GOLD, win(t, M["claim"] + .7, M["troll"] + .2, .3, .3) * v, sh=1.)
    a = win(t, M["troll"] + .5, M["alike"] + .4, .35, .3); q = cam.project(*TROLL); w = word("called"); card(im, ("troll", *VIEW["troll"]), W / 2, 715, 800, 500, GOLD, "Norway's Antarctic base", a, q, (t - M["troll"]) / 3); mark(im, q, "Troll", "l", GOLD, ez(t, w, w + .3) * a, 58, 30, 14); title(im, (("It's even got", PAPER), ("a base there.", PAPER)), win(t, M["troll"], w - .1, .25, .2), 262, 108, 110); title(im, (("It's called", PAPER), ("Troll.", GOLD)), win(t, w - .1, M["alike"] + .1, .25, .2), 262, 112, 122); return im
VIEW = dict(tromso=(600, 470, 1130), troll=(640, 480, 1100), garden=(640, 420, 760), emperor=(640, 420, 800), aurora_n=(640, 420, 760), aurora_s=(640, 420, 760))
def twin(t):
    """Norway and its flipped self, side by side at the same scale."""
    global W; o = []; G.MONTH = 1. if t < M["minus"] - .5 else 7.; late = t > M["minus"] - .5; z = .50 - .05 * ((t - M["alike"]) / 18 if not late else (t - M["minus"]) / 6); s = win(t, M["sun"] - .1, M["dark"] + .05, .35, .4); d = win(t, M["dark"], M["garden"] + .1, .5, .5) if not late else .55
    sites = []
    for i in (0, 1):
        try:
            W = G.W = 540; cam = G.Cam(*((65.5, 16) if i == 0 else (-66.2, 16)), z, 42 * .62, 1190, 0); im = G.earth(t, cam); im = im * (1 - .06 * s - .52 * d) + A(150, 92, 22) * .36 * s; loop(im, cam, outline(), (176, 208, 255) if i == 0 else (255, 196, 112), .75, .10, 3, None if i == 0 else FLIP); sites.append([cam.project(*P["Tromso"]), cam.project(*(EMP if not late else (-70.767, 11.82)))]); o.append(im)
        finally: W = G.W = 1080
    im = np.hstack(o); x = np.abs(np.arange(1080, dtype=f) + .5 - 540); im *= 1 - (np.clip(2.2 - x, 0, 1) * .8)[None, :, None]; im += (np.clip(2.0 - x, 0, 1))[None, :, None] * A(206, 200, 214) * .7
    for i, (n, c) in enumerate((("Norway", COLD), ("Antarctica", GOLD))): text(im, (270 + 540 * i, 1450), n, 54, c, 1., sh=1.)
    if late:
        title(im, (("In midwinter", PAPER),), ez(t, M["minus"] - .1, M["minus"] + .2), 262, 116)
        for x, w, c, e, k, n in ((270, word("minus", M["minus"]), "\u22123°C", "27°F", WARM, "Tromsø"), (810, word("minus", M["down"]), "\u221217°C", "1°F", ICEB, "Nearest station")): a = ez(t, w - .1, w + .2); q = 1 + .08 * math.exp(-((t - w - .15) / .3) ** 2); text(im, (x, 450), c, int(118 * q), k, a, sh=1.); text(im, (x, 552), e, 56, k, a, sh=1.); xy = sites[int(x > 540)][int(x > 540)]; X_ = xy[0] + (540 if x > 540 else 0); dot(im, X_, xy[1], 10, PAPER, a); text(im, (X_ + (20 if x < 540 else 0), xy[1] - (0 if x < 540 else 40)), n, 38, PAPER, a, "l" if x < 540 else "m", sh=1.)
        return im
    title(im, (("They've got plenty", PAPER), ("in common.", GOLD)), win(t, M["alike"], M["sun"] - .02, .25, .2), 262, 104, 110); title(im, (("Midnight sun", (255, 214, 120)), ("in summer.", PAPER)), win(t, M["sun"], M["dark"] - .02, .25, .2), 262, 116, 114); title(im, (("No sun at all", ICEB), ("in midwinter.", PAPER)), win(t, M["dark"], M["lights"] - .02, .25, .2), 262, 116, 114); title(im, (("And the lights", (150, 240, 190)), ("dance over both.", PAPER)), win(t, M["lights"], M["garden"] - .02, .25, .2), 252, 112, 112)
    a = win(t, M["lights"] - .05, M["garden"] + .1, .35, .3); card(im, ("aurora_n", *VIEW["aurora_n"]), 276, 650, 480, 410, (150, 240, 190), "Near Tromsø", a, None, (t - M["lights"]) / 2); card(im, ("aurora_s", *VIEW["aurora_s"]), 804, 650, 480, 410, (150, 240, 190), "South Pole", a, None, (t - M["lights"]) / 2)
    b = win(t, M["garden"] + .1, M["same"] + .1, .35, .3); c = win(t, M["peng"] + .1, M["same"] + .1, .35, .3); q = sites[0][0]; r = (sites[1][1][0] + 540, sites[1][1][1]); card(im, ("garden", *VIEW["garden"]), 276, 650, 480, 410, COLD, "Botanic garden", b, q, (t - M["garden"]) / 6); card(im, ("emperor", *VIEW["emperor"]), 804, 650, 480, 410, GOLD, "Emperor penguins", c, r, (t - M["peng"]) / 3); mark(im, q, "Tromsø", "r", COLD, b, 40, 20, 14); mark(im, r, "", "l", GOLD, c, 40, 20)
    title(im, (("Tromsø's got", COLD), ("a botanic garden.", PAPER)), win(t, M["garden"], M["peng"] - .02, .25, .2), 252, 112, 112); title(im, (("Down here?", PAPER), ("Emperor penguins.", GOLD)), win(t, M["peng"], M["same"] - .02, .25, .2), 252, 104, 110); title(im, (("Same distance from", PAPER), ("the equator.", PAPER)), win(t, M["same"], M["why"] - .02, .25, .2), 262, 104, 110); title(im, (("So what's", PAPER), ("going on?", GOLD)), win(t, M["why"], M["warm"] + .2, .25, .2), 262, 122, 122); return im
def gulf(t):
    G.MONTH = 1.; cam = cam_at(NOR, t); im = G.earth(t, cam); loop(im, cam, outline(), (176, 208, 255), .75, .08); pts = [(44, -34), (51, -22), (58, -9), (64, 2), (69, 13), (72.5, 24), (72, 36)]; a = ez(t, M["warm"] - .1, M["warm"] + .5); strokes(im, flow(cam, t, pts, 2.3, 170, .30, (255, 118, 40), 0, 4.0, .5), 6, a); w = M["open"]
    title(im, (("Warm Atlantic water", WARM), ("runs up Norway's coast.", PAPER)), win(t, M["warm"] + .1, w - .02, .25, .2), 262, 90, 106); title(im, (("Even in midwinter,", PAPER), ("this sea stays open.", WARM)), win(t, w, M["round"] + .05, .25, .2), 262, 104, 110); mark(im, cam.project(*P["Tromso"]), "Tromsø", "l", PAPER, ez(t, word("troms", w) - .3, word("troms", w)), 54, 30, 40); return im
def round_(t):
    G.MONTH = 1.; cam = cam_at(RND, t); im = G.earth(t, cam); r = M["round"]; w = word("helps"); a = ez(t, r, r + .6); L = []
    for k in range(6): L += flow(cam, t + k * .7, [(-55 + 2 * math.sin(k * 2 + j), -180 + 60 * k + 40 * j) for j in range(5)], 3.6, 60, .20, ICEB, 20 * k, 3.4, 0.)
    strokes(im, L, 5, a); q = ez(t, w - .4, w + .4); X = []
    for k, l in enumerate((-35, 25, 85, 145, 205, 265)): X += flow(cam, t + k * .4, [(-30, l), (-40, l + 4), (-47, l + 16), (-47, l + 36)], 5, 26, .26, (255, 118, 40), 25 * k, 3.4, 1.)
    strokes(im, X, 5, q); title(im, (("Antarctica's sea just goes", PAPER), ("round and round.", ICEB)), win(t, r, word("with", r) - .05, .25, .2), 262, 84, 110); title(im, (("No land", PAPER), ("to stop it.", ICEB)), win(t, word("with", r), w - .35, .25, .2), 262, 118, 116); title(im, (("It helps keep", PAPER), ("warm water out.", WARM)), win(t, w - .3, M["ice"] + .05, .25, .2), 262, 112, 112); return im
MN = "January February March April May June July August September".split()
def freeze(t):
    u = M["past"]; to, tt, tr = word("tromsø", u), word("trondheim"), word("oslo", u); m = float(np.interp(t, [M["ice"] - .2, to + .1, tt + .2, tr + .35], [1., 4.6, 7., 9.])); G.MONTH = m; cam = cam_at(FRZ, t); im = G.earth(t, cam); continent(im, cam, math.pi, 0, 1., .12)
    for n, s, w in (("Tromso", "Tromsø", to), ("Trondheim", "Trondheim", tt), ("Oslo", "Oslo", tr)): mark(im, cam.project(*fl(n)), s, "l", PAPER, ez(t, w - .2, w + .1), 52, 30)
    title(im, (("Every winter,", PAPER), ("the sea freezes.", ICEB)), win(t, M["ice"], to - .15, .25, .2), 262, 112, 112)
    for s, w, e in (("Past Tromsø.", to, tt), ("Past Trondheim.", tt, tr), ("Past Oslo.", tr, 98)): title(im, ((s, ICEB),), win(t, w - .12, e - .14, .22, .18), 290, 124)
    text(im, (W / 2, 1450), MN[min(int(round(m)) - 1, 8)], 58, PAPER, ez(t, M["ice"], M["ice"] + .3), sh=1.); return im
SC = [(-9, M["alike"] - .1, on_ice), (M["alike"] - .1, M["warm"] - .15, twin), (M["warm"] - .15, M["round"] - .15, gulf), (M["round"] - .15, M["ice"] - .15, round_), (M["ice"] - .15, M["minus"] - .2, freeze), (M["minus"] - .2, 99, twin)]
def scene(t):
    for i, (a, b, q) in enumerate(SC):
        if a <= t < b:
            im = q(t)
            if i == 0 and t < M["oslo"]: h = 1 - ez(t, FL1 - .75, FL1 - .5); scrim(im, 320, 240, .4); title(im, (("Flip Norway", PAPER), ("over the equator...", GOLD)), h, 270, 106, 114); title(im, (("...and it lands on", PAPER), ("Antarctica.", ICEB)), win(t, FL1 - .5, M["oslo"] - .02, .25, .2), 270, 112, 122)
            if i and t < a + .35: k = ez(t, a, a + .35); im = SC[i - 1][2](t) * (1 - k) + im * k
            return im
def cover():
    G.MONTH = 1.; cam = G.Cam(-66.5, 14, .62, 42, 1130, 0); im = G.earth(0, cam); continent(im, cam, math.pi, 0, 1., .24); scrim(im, 400, 260, .5); title(im, (("Flip Norway, and it", PAPER), ("lands on Antarctica.", GOLD)), 1, 330, 98, 120); mark(im, cam.project(*fl("Oslo")), "Oslo", "l", GOLD, 1, 50, 28); mark(im, cam.project(*fl("Tromso")), "Tromsø", "l", GOLD, 1, 50, 28); text(im, (W / 2, 1600), "warmsector.com", 31, PAPER, .92, sh=.7); return np.clip(im, 0, 255).astype(np.uint8)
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
