"""film.py: "South of India, GPS can put this ship a hundred metres underwater." Starts true to scale on a real photo, then shows why: the sea has hills and valleys. They are only stretched after we say so.
py film.py --stills OUT.jpg t t .. | --one OUT.jpg t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
cv2.setNumThreads(int(os.environ.get("CVT", 3))); HERE, W, H, FPS, f, A, S = G.HERE, G.W, G.H, 30, np.float32, G.A, G.S
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); END = M["nobody"] + .30
GOLD, PAPER, ICE, ROSE, HOT = (255, 216, 146), (250, 247, 240), (160, 204, 255), (255, 178, 140), (255, 190, 104); LA, LO = G.HOLE; X10 = 10000.; DEEP = -106.9
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after - .01)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.35, o=.35): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
def text(im, xy, s, size, col=PAPER, a=1., anchor="mm", face="Inter-Bold", sh=.85):
    if a <= .01 or not s: return
    ft = font(face, size); w, h = int(ft.getlength(s)) + 120, int(size * 1.6) + 90; x, y = xy; ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]; m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m")
    fx, fy = x - ax, y - h / 2; ix, iy = math.floor(fx), math.floor(fy); m = cv2.warpAffine(np.asarray(m), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f) / 255
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.6) * 1.6 + cv2.GaussianBlur(m, (0, 0), 14) * 1.5, 0, 1) * sh; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; k = s1[q][..., None] * a; r *= 1 - k; r += k * A(9, 7, 22) * .8; m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
def title(im, L, a, y=286, size=104, step=112):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=.9)
def lay(): return np.zeros((H * 2, W * 2, 3), np.uint8)
def add(im, l, blur=0., gain=1.):
    l = cv2.resize(l, (W, H), interpolation=cv2.INTER_AREA).astype(f) * gain; im += (l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.4 if blur else 0)) * (1 - im / 330).clip(.12, 1)
def seg(l, x, y, k, col, w):
    for i in range(len(x) - 1):
        c = (k[i] + k[i + 1]) / 2
        if c > .015 and -200 < x[i] < W + 200 and -200 < y[i] < H + 200 and -200 < x[i + 1] < W + 200 and -200 < y[i + 1] < H + 200: cv2.line(l, (int(x[i] * 32), int(y[i] * 32)), (int(x[i + 1] * 32), int(y[i + 1] * 32)), tuple(int(min(v * c, 255)) for v in col), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
def glow(im, x, y, r, col, a, big=2.6):
    k = int(r * big * 2.4) + 2; x0, x1, y0, y1 = max(0, int(x - k)), min(W, int(x + k)), max(0, int(y - k)), min(H, int(y + k))
    if x1 <= x0 or y1 <= y0 or a <= .01: return
    Yy, Xx = np.ogrid[y0:y1, x0:x1]; d = np.hypot(Xx + .5 - x, Yy + .5 - y); s = im[y0:y1, x0:x1]; s += (np.exp(-(d / (r * big)) ** 2) * .55 * a)[..., None] * A(*col); c = (np.clip(r - d + .5, 0, 1) * a)[..., None]; s *= 1 - c; s += c * A(255, 248, 232)
def phrases():
    """captions from the voice itself: break at every stop, and long runs in two"""
    o, g = [], []
    for i, (a, b, w) in enumerate(WORDS):
        g.append((a, b, w)); s = " ".join(x[2] for x in g); nx = WORDS[i + 1] if i + 1 < len(WORDS) else None
        if w[-1] in ".?!" or (w[-1] == "," and len(s) > 9) or nx is None or (len(s) + 1 + len(nx[2]) > 27): o.append([g[0][0], g[-1][1], s]); g = []
    i = 1
    while i < len(o):                                                # no word left alone on a line
        p, s = o[i - 1][2], o[i][2]
        if len(s) < 8 and p[-1] not in ".?!," and len(p) + len(s) < 34: o[i - 1] = [o[i - 1][0], o[i][1], p + " " + s]; o.pop(i)
        else: i += 1
    return [(a, o[i + 1][0] if i + 1 < len(o) else 999, b, s) for i, (a, b, s) in enumerate(o)]
def tag(im, cam, X, la, lo, s, size, col, a, dx=0, dy=0, anchor="m", face="Gloock-Regular"):
    x, y, v = cam.at(la, lo, float(G.up(la, lo, X)[0]))
    a *= float(S(W - 60 - x - dx - font(face, size).getlength(s) / 2, 0, 70))                     # never cut by the edge
    if v and a > .01: text(im, (x + dx, y + dy), s, size, col, a, anchor, face=face, sh=1.)
def cutface(im, cam, an, r, s, size, col, a, anchor="m"):
    """a label on the cut: an is the angle east of the dip, r how far from the centre"""
    p = (G.PU * math.cos(an) + G.PE * math.sin(an)) * r; x, y, _, _ = cam.project(p[None]); text(im, (float(x[0]), float(y[0])), s, size, col, a, anchor, sh=1.)
def finish(im, t):
    im = np.clip(im, 0, None); hi = np.clip(im - 205, 0, None); im = im + cv2.GaussianBlur(hi, (0, 0), 8) * .28; im = 255 * (1 - np.exp(-im / 255 * 1.45)) / (1 - math.exp(-1.45)); n = np.random.default_rng(int(t * 30) % 7).normal(0, .9, (H, W, 1)); return np.clip(im + n, 0, 255).astype(np.uint8)
PH = phrases(); T_IS, T_SM, T_HI, T_GE, T_ST, T_VA, T_IN, T_GU, T_SA, T_NE, T_HO, T_GR, T_SR, T_WK, T_WE, T_WHY, T_ID, T_NO = (M[k] for k in ("isnt", "smooth", "hills", "gentle", "stretch", "valley", "india", "guinea", "sail", "never", "how", "grav", "strong", "weak", "weigh", "why", "idea", "nobody")); T_FL = M["flat"]; T_LI, T_GO, T_SK2 = M["light"], M["gone"], M["sinks"]; T_DR = word("drawn", T_GO); T_SI = word("sinks", T_SK2); BED = .80; T_BK = T_FL - .55; T_DV = T_FL + .95
T_OUT = T_HI - .15; T_BT = word("bottom", T_FL); SH = json.load(open(f"{HERE}/data/ship.json")); WL, LINE = SH["waterline"], SH["line"]; ANCH = (540., 1060.); HZ = SH["horizon"]; WHITE = (255, 255, 255)
# ---------- the ship, a real photo and to scale: the pale water is where GPS would put the sea
@lru_cache(None)
def plate(): return cv2.cvtColor(cv2.imread(f"{HERE}/data/sea.jpg"), cv2.COLOR_BGR2RGB).astype(f)
@lru_cache(None)
def hull(): o = cv2.imread(f"{HERE}/data/ship.png", -1).astype(f); al = o[..., 3:] / 255; return np.dstack([o[..., 2::-1] * al, al]).astype(f)
def zoom(t): return 1.045 - .04 * ez(t, 0, T_HI + 1.5)
def level_at(t): return LINE + (WL + 60 - LINE) * ez(t, T_IS + .05, T_IS + 1.75)
def ship_scene(t):
    z = zoom(t); Yo, Xo = np.mgrid[0:H, 0:W].astype(f); x = (Xo - ANCH[0]) / z + ANCH[0]; y = (Yo - ANCH[1]) / z + ANCH[1]; ax = x[0]
    lev = level_at(t); wet = 1 - ez(t, T_IS + 1.2, T_IS + 1.8); amp = 1 + 2.2 * win(t, T_IS, T_IS + 1.8, .3, .6); surf = lev + amp * (3.2 * np.sin(ax / 61 + t * 1.7) + 2.1 * np.sin(ax / 27 - t * 2.3) + 1.2 * np.sin(ax / 13 + t * 3.1)); d = y - surf[None]; inw = np.clip(d + .5, 0, 1) * wet
    # the real sea moves: waves that grow towards us
    s = np.clip(y - HZ - 3, 0, None); pz = 900. / (s + 26); X_ = (x - 540) * pz / 60; am = np.clip(s / 60, 0, 1) * (1. + s * .0125); w1 = np.sin(pz * 5.2 + X_ * .55 + t * 2.1) + .6 * np.sin(pz * 9.1 - X_ * 1.3 + t * 2.9); w2 = np.sin(X_ * 1.7 + pz * 2.3 - t * 1.6) + .5 * np.sin(X_ * 3.1 - pz * 4.7 + t * 2.4)
    mx = x + am * w2 * .9; my = y + am * w1 * .8
    wx = inw * (2.6 * np.sin(y / 31 + t * 2.4) + 1.5 * np.sin(y / 13 - t * 3.3 + x / 90)) * np.clip(d / 60, 0, 1); mx = mx + wx; my = np.where(s > 0, np.maximum(my, HZ + 3), my)
    im = cv2.remap(plate(), mx * 2 + .5, my * 2 + .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); im = cv2.GaussianBlur(im, (0, 0), .55); im *= (1 + .05 * np.clip(s / 80, 0, 1) * w1)[..., None]
    # the ship: its shadow and shimmer on the water, then the cut-out itself, riding the swell
    bob, an = 2.0 * math.sin(t * 1.25) + .8 * math.sin(t * 2.1 + 1), math.radians(.75 * math.sin(t * .95 + .6)); q0, q1 = x + wx - 540, y - WL - bob; c0, s0 = math.cos(an), math.sin(an); u0, v0 = q0 * c0 + q1 * s0, -q0 * s0 + q1 * c0; hu = hull()
    get = lambda a, b: cv2.remap(hu, (a * 2 + SH["sx"]).astype(f), (b * 2 + SH["sy"]).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rf = cv2.GaussianBlur(get(u0 + 3.5 * np.sin(y / 3.1 + t * 3) * np.clip((y - WL) / 30, 0, 1), -v0 * 1.25), (0, 0), 1.6); k = (rf[..., 3:] * .34 * np.clip(1 - (y - WL) / 120, 0, 1)[..., None]) * (y > WL + bob - 3)[..., None]; im = im * (1 - k) + (rf[..., :3] * .8) * k / np.maximum(rf[..., 3:], .05)
    sh_ = np.exp(-(np.abs(x - 527) / 118) ** 6 - ((y - WL - 5) / 7) ** 2)[..., None]; im *= 1 - .55 * sh_
    p = get(u0, v0); im = im * (1 - p[..., 3:]) + p[..., :3]
    fo_ = np.exp(-((y - WL - 1.5 - 1.2 * np.sin(x / 9 + t * 4)) / 2.1) ** 2) * np.exp(-(np.abs(x - 527) / 112) ** 8) * (.45 + .3 * np.sin(x / 5.3 - t * 5)); im = im * (1 - fo_[..., None] * .7) + 235 * fo_[..., None] * .7
    if wet > .01:
        dd = np.clip(d, 0, None)[..., None]; q = im * np.exp(-dd * A(.0019, .0006, .00025)); fo = .24 + .36 * (1 - np.exp(-dd / 620)); deep = A(18, 128, 168) * np.exp(-dd / 900) + A(2, 26, 66) * (1 - np.exp(-dd / 900)); q = q * (1 - fo) + deep * fo
        u = x + .42 * dd[..., 0]; sh = np.clip(np.sin(u / 83 + t * .35) + .7 * np.sin(u / 37 - t * .5) + .5 * np.sin(u / 149 + 1.3 + t * .2) - .35, 0, None) * np.exp(-dd[..., 0] / 560) * np.clip(dd[..., 0] / 30, 0, 1); q += sh[..., None] * A(34, 62, 62)
        ca = np.abs(np.sin(x / 34 + 1.7 * np.sin(y / 11 + t * 1.3) + t) + np.sin(x / 21 - 1.4 * np.sin(y / 8 - t * 1.1) - t * 1.4)); q += (np.clip(.32 - ca, 0, 1) * np.exp(-dd[..., 0] / 70))[..., None] * A(170, 210, 205) * .9
        q += (np.exp(-dd / 11) * 74 + np.exp(-(dd / 2.4) ** 2) * 120) * A(.85, 1., 1.); r = np.random.default_rng(4); B = r.random((70, 4))
        im = im * (1 - inw[..., None]) + q * inw[..., None]; ov = np.zeros((H, W), f)
        for a, b, c, e in B:
            py = 1500 - ((b * 900 + t * (16 + 30 * c)) % 900); px = a * W + 9 * math.sin(t * 1.3 + e * 9)
            if py > lev + 14: cv2.circle(ov, (int(px * 16), int(py * 16)), int((1.2 + 2.4 * c) * 16), .55 + .4 * e, -1, cv2.LINE_AA, 4)
        im += cv2.GaussianBlur(ov, (0, 0), 1.)[..., None] * 105 * wet
    return im
def sp(x, y, z): return (x - ANCH[0]) * z + ANCH[0], (y - ANCH[1]) * z + ANCH[1]
def dark(im, x0, y0, x1, y1, w, a):
    m = np.zeros((H, W), f); cv2.line(m, (int(x0 * 16), int(y0 * 16)), (int(x1 * 16), int(y1 * 16)), 1., w, cv2.LINE_AA, 4); im *= 1 - cv2.GaussianBlur(m, (0, 0), 5)[..., None] * .55 * a
def rule(im, t):
    """the dashed line where GPS puts zero, and the true drop from it to the real sea"""
    z = zoom(t); a = ez(t, T_IS + .5, T_IS + 1.2)
    if a <= .01: return
    _, y = sp(0, LINE, z); dark(im, 0, y, W, y, 8, a); l = lay()
    for k in range(-1, 28): x0 = k * 44 + 10; cv2.line(l, (int(x0 * 2), int(y * 2)), (int((x0 + 27) * 2), int(y * 2)), (255, 222, 150), 8, cv2.LINE_AA)
    g = ez(t, T_SM + .2, T_SM + 1.3); x, y1 = sp(800, WL, z); ye = y + (y1 - y) * g
    if g > .01:
        dark(im, x, y, x, ye, 8, g); cv2.line(l, (int(x * 2), int(y * 2)), (int(x * 2), int(ye * 2)), (255, 222, 150), 8, cv2.LINE_AA)
        for e in ((y, ye) if g > .98 else (y,)): cv2.line(l, (int((x - 20) * 2), int(e * 2)), (int((x + 20) * 2), int(e * 2)), (255, 222, 150), 8, cv2.LINE_AA)
    add_solid(im, l, a); text(im, (W / 2, y - 46), "where GPS puts zero", 48, GOLD, a, sh=1.); text(im, (x - 40, (y + y1) / 2 - 60), f"{107 * g:.0f} m", 128, WHITE, ez(t, T_SM + .3, T_SM + .7), "r", sh=1.)
def add_solid(im, l, a): l = cv2.resize(l, (W, H), interpolation=cv2.INTER_AREA).astype(f); k = l.max(-1, keepdims=True) / 255 * a; im *= 1 - k; im += l * a
# ---------- the globe: seconds -> lat, lon, distance, height on screen, tilt, bearing
LOW = (LA, LO, 1.55, 960, 84, 0)
KEY = [(T_OUT - .4, 5, 82, 1.75, 980, 24, 0), (T_GE + .3, 4.6, 81, 1.95, 980, 27, 0), (T_GE + 2.9, *LOW), (T_VA + .1, LA, LO, 1.22, 930, 83, 0), (T_IN - .5, LA, LO, 1.02, 900, 80, 0), (T_IN + 1.3, 5.5, 78.5, .98, 880, 38, 2), (T_GU - .1, 5.0, 80, 1.0, 880, 40, 0),
       (T_GU + 1.7, -5.5, 145, 1.12, 930, 50, 0), (T_SA + .2, -5.0, 141, 1.25, 930, 48, 0), (T_SA + 1.7, -3, 113, 2.35, 980, 42, 0), (T_NE + .9, -3.2, 117, 2.25, 970, 43, 0), (T_GR, -3, 121, 2.1, 960, 43, 0), (T_SR + .8, -4.5, 144, 1.2, 930, 48, 0), (T_WK - .5, -4.4, 143, 1.16, 930, 50, 0), (T_WK + 1.3, LA, LO, 1.0, 900, 70, 0),
       (T_WHY - .3, LA, LO, .86, 890, 73, 0), (T_ID - .1, LA, LO, 1.0, 860, 73, 0), (T_ID + 2.4, LA, LO, 1.22, 850, 82, 0), (T_LI, LA, LO, 1.18, 850, 82, 0), (T_DR + 1.2, LA, LO, 1.02, 830, 82, 0), (T_BK - .1, LA, LO, .98, 830, 82, 0), (T_BK + 1.5, *LOW), (END + .6, *LOW)]
@lru_cache(None)
def spline():
    from scipy.interpolate import PchipInterpolator
    k = np.array(KEY, float); assert (np.diff(k[:, 0]) > .2).all(), np.diff(k[:, 0]); k[:, 3] = np.log(k[:, 3]); return PchipInterpolator(k[:, 0], k[:, 1:]), k[0, 0], k[-1, 0]
def flight(t):
    p, a, b = spline(); g = np.linspace(-.6, .6, 13); w = np.exp(-(g / .34) ** 2); v = (np.stack([p(np.clip(t + x, a, b)) for x in g]) * w[:, None]).sum(0) / w.sum(); v[2] = math.exp(v[2]); return v
def sunk(t): return ez(t, T_DR, T_SI + .55)                           # the sea in the last scene: level until the light rock arrives, then drawn away
def stretch(t): return X10 * ez(t, T_ST + .5, T_ST + 3.6) * (1 - ez(t, T_ID - .1, T_ID + 1.5) + sunk(t)) * (1 - ez(t, T_BK, T_BK + 1.5))
def cutoff(t): k = ez(t, T_GE + .7, T_GE + 2.7) * (1 - ez(t, T_IN - .5, T_IN + .7)) + ez(t, T_ID - .1, T_ID + 2.3); return 9. if k < .002 else 1.16 * (1 - k)
def sliced(t): return ez(t, T_GE + .7, T_GE + 1.5) * (1 - ez(t, T_IN, T_IN + .6)) + ez(t, T_BK, T_BK + .9)
@lru_cache(None)
def route():
    P = np.array([(LA, LO), (1.5, 88), (-5.5, 97), (-9.8, 107), (-11.0, 118), (-11.2, 129), (-10.3, 141.9), (-11.6, 148), (-11.4, 153.5), (-8.2, 154.0), (-5.42, 150.6)], float); from scipy.interpolate import PchipInterpolator
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; s = PchipInterpolator(d, P)(np.linspace(0, d[-1], 700)); return s[:, 0], s[:, 1]
def sail(im, cam, t, X, a, dep):
    """a gold track over the sea, its head the ship; returns how far it has climbed from the bottom of the valley"""
    la, lo = route(); n = 699 * min(max((t - T_SA - .3) / (T_NE - T_SA - 1.3), 0.), 1.); i = max(int(n), 1); j = np.arange(0, i + 1); y0, x0 = np.interp(n, np.arange(700), la), np.interp(n, np.arange(700), lo); h = float(G.geoid(y0, x0)[0])
    if a > .01:
        a1, o1 = np.r_[la[j[:-1]], y0], np.r_[lo[j[:-1]], x0]; x, y, d, v = cam.project(G.vec(a1, o1, G.up(a1, o1, X, 1.6))); ix, iy = np.clip(x, 0, W - 1).astype(int), np.clip(y, 0, H - 1).astype(int); v = v & (d < dep[iy, ix] + .03); l = lay(); seg(l, x, y, v.astype(f), (255, 206, 128), 5.); add(im, l, 7, a); v[-1] and mark(im, x[-1], y[-1], a, 96)
    return h - float(G.geoid(LA, LO)[0])
def mark(im, x, y, a, h=118, bob=0.):
    """our ship, standing on the sea (not to scale)"""
    if a <= .01: return
    o = hull(); k = h / 940.; g = cv2.resize(o, None, fx=k * 940 / o.shape[0], fy=k * 940 / o.shape[0], interpolation=cv2.INTER_AREA); sx, sy = SH["sx"] * h / o.shape[0], SH["sy"] * h / o.shape[0]; Mx = np.float32([[1, 0, x - sx], [0, 1, y - sy + bob]]); p = cv2.warpAffine(g, Mx, (W, H), flags=cv2.INTER_LINEAR)
    sh = cv2.GaussianBlur(p[..., 3:], (0, 0), 7)[..., None] * .55 * a; im *= 1 - sh; glow(im, x, y, 9, GOLD, a * .8, 4.); im *= 1 - p[..., 3:] * a; im += np.minimum(p[..., :3] * 1.12, 255) * a
def level(im, cam, X, a, b):
    """the sea cut through, seen from the side: below it goes dark, its edge is bright, and the dashed line is where GPS puts zero. a: the slice; b: the measure"""
    if a <= .01: return
    an = np.linspace(-.62, .62, 221); P0 = G.PU * np.cos(an)[:, None] + G.PE * np.sin(an)[:, None]; la, lo = np.degrees(np.arcsin(P0[:, 2])), np.degrees(np.arctan2(P0[:, 1], P0[:, 0])); x, y, _, _ = cam.project(P0 * (1 + G.up(la, lo, X))[:, None]); x0, y0, _, _ = cam.project(P0)
    Y = np.arange(H, dtype=f)[:, None]; ys = np.interp(np.arange(W), x, y).astype(f)[None]; yz = np.interp(np.arange(W), x0, y0).astype(f)[None]; d = Y - ys; k = np.clip(d + .5, 0, 1) * a; deep = A(16, 40, 104) * np.exp(-np.clip(d, 0, None) / 210)[..., None] + A(9, 9, 32); im *= 1 - k[..., None] * .96; im += deep * k[..., None] * .96
    gap = np.clip(ys - yz, 0, None); q = X / X10; band = np.clip(Y - yz + .5, 0, 1) * np.clip(ys - Y + .5, 0, 1) * np.clip(gap / 30, 0, 1) * a; im += band[..., None] * A(255, 206, 128) * .13
    l = lay(); seg(l, x, y, np.ones(221), (170, 214, 255), 6.); add(im, l, 9, a); l = lay(); seg(l, x0, y0, (np.arange(221) % 6 < 4).astype(f) * np.cos(an / .62 * 1.4), (255, 216, 146), 4.); m = float(ys[0, 540]), float(yz[0, 540])
    if b > .01: seg(l, np.full(2, x0[110]), np.array([y0[110], y0[110] + (y[110] - y0[110]) * .999]), np.ones(2) * b, (255, 216, 146), 4.)
    add(im, l, 4, a); text(im, (x0[110], y0[110] - 44), "where GPS puts zero", 44, GOLD, a * ez(q, .06, .3), sh=1.); text(im, (x0[110] - 92, (y0[110] + y[110]) / 2 + 2), f"{107 * q:.0f} m", 88, WHITE, a * b, "r", sh=1.)
def brim(im, cam, X, t, a):
    """the cut sea: its bright surface, the level it had, how far it has dropped, and arrows of light where the water runs"""
    if a <= .01: return
    an = np.linspace(-.62, .62, 221); P0 = G.PU * np.cos(an)[:, None] + G.PE * np.sin(an)[:, None]; la, lo = np.degrees(np.arcsin(P0[:, 2])), np.degrees(np.arctan2(P0[:, 1], P0[:, 0])); u = G.up(la, lo, X); x, y, _, _ = cam.project(P0 * (1 + u)[:, None]); x0, y0, _, _ = cam.project(P0); q = X / X10; n = ez(t, T_LI - .4, T_LI + .3) * a
    l = lay(); seg(l, x, y, np.ones(221), (170, 214, 255), 6.); add(im, l, 9, a); l = lay(); seg(l, x0, y0, (np.arange(221) % 6 < 4).astype(f), (255, 216, 146), 4.); k = ez(q, .05, .4); seg(l, np.full(2, x0[110]), np.array([y0[110], y0[110] + (y[110] - y0[110]) * .999]), np.ones(2) * k, (255, 216, 146), 4.); add(im, l, 4, n * ez(q, 0, .06))
    text(im, (x0[110], y0[110] - 46), "level sea", 46, GOLD, n * ez(q, .04, .25), sh=1.); text(im, (x0[110] - 92, (y0[110] + y[110]) / 2 - 8), f"{107 * q:.0f} m", 88, WHITE, a * ez(q, .42, .6), "r", sh=1.)
    fl_ = win(t, T_DR - .1, T_SI + .9, .4, .6) * a                    # arrows
    if fl_ > .01:
        l = lay(); ph = (t - T_DR) * .42
        for s in (-1, 1):
            for j in range(3):
                p = (ph + j / 3) % 1.; b = .075 + .21 * p; k = math.sin(math.pi * p) ** .6 * fl_; un = float(np.interp(s * b, an, u)); mid = lambda c: (1 + float(np.interp(s * c, an, u)) + BED) / 2 + .012; Q_ = np.stack([(G.PU * math.cos(s * c) + G.PE * math.sin(s * c)) * mid(c) for c in np.linspace(b - .055, b, 9)]); X_, Y_, _, _ = cam.project(Q_); seg(l, X_, Y_, np.linspace(.1, 1, 9) * k, (226, 246, 255), 9.)
                d = np.array([X_[-1] - X_[-2], Y_[-1] - Y_[-2]]); d /= np.hypot(*d); m = np.array([-d[1], d[0]]); e = np.array([X_[-1], Y_[-1]])
                for w_ in (1, -1): h = e - d * 24 + m * w_ * 20; seg(l, np.array([h[0], e[0]]), np.array([h[1], e[1]]), np.ones(2) * k, (226, 246, 255), 9.)
        add(im, l, 8, 1.)
    k = win(t, word("where", T_GO) - .1, T_BK + .1, .4, .3) * a
    for s, anc in ((-1, "l"), (1, "r")): text(im, (64 if s < 0 else W - 64, float(np.interp(330 if s < 0 else W - 330, x0, y0)) - 50), "stronger pull", 44, PAPER, k, anc, sh=1.)
def shade(im, lo=.62): Y = np.linspace(0, 1, H, dtype=f)[:, None, None]; im *= 1 - (.42 * np.clip((.30 - Y) / .30, 0, 1) + lo * np.clip((Y - .68) / .22, 0, 1))
def caption(im, t, y=1484):
    for a, n, e, s in PH:
        if a < T_IS - .1 or a >= M["nobody"] - .1: continue           # the title says the first line
        b = min(n, e + .55)
        if a - .06 <= t < b - .06: k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, 54, PAPER, k, sh=1.)
def globe(t):
    la, lo, dist, cy, tilt, head = flight(t); cam = G.Cam(la, lo, dist, cy, tilt, head, 36.); X = stretch(t); q = X / X10; T_SK, T_PL = word("sank", T_ID), word("stirred", T_ID)
    rim = win(t, T_IN + .2, T_GU + .5, .8, .6); im, dep = G.earth(cam, X=X, off=cutoff(t), tm=t, rings=S(q, .02, .5), rim=rim, tint=float(q), slab=ez(t, T_SK - .9, T_SK + 2.0), plume=max(0., min(1., (t - T_PL + .2) / 2.4)), bed=BED if t > T_ID - .2 else 1., flow=max(t - T_DR, 0.) * .5, fa=win(t, T_DR - .1, T_SI + .9, .4, .6)); return im, dep, cam, X, T_SK, T_PL
def scene(t):
    if t > T_DV + 1.5: return home(t)
    if t < T_OUT: im = ship_scene(t); shade(im, .5); rule(im, t); words(im, t, 0.); return im
    im, dep, cam, X, T_SK, T_PL = globe(t); s = 1 - ez(t, T_OUT, T_OUT + 1.75); x, y, _ = cam.at(LA, LO, float(G.up(LA, LO, X)[0]))
    if s > .002:                                                     # the photo shrinks to a dot on the globe, on its own spot
        p = ship_scene(t); shade(p, .5 * s); rule(p, t); z = .006 ** (1 - s); k = 1 - ez(t, T_OUT + .1, T_OUT + 1.3); cx, cy_ = x + (W / 2 - x) * k, y + (1000 - y) * k; Mx = np.float32([[z, 0, cx - 540 * z], [0, z, cy_ - 1000 * z]]); p = cv2.warpAffine(p.astype(f), Mx, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
        r = (1130 - 590 * ez(1 - z, 0, .16)) * z + 1; Yy, Xx = np.ogrid[:H, :W]; d = np.hypot(Xx - cx, Yy - cy_); a = np.clip((r - d) / 2 + .5, 0, 1)[..., None].astype(f); ed = np.exp(-((d - r) / 4.5) ** 2)[..., None] * ez(1 - s, .02, .2); im = im * (1 - a) + p * a; im += ed * A(*GOLD)
    level(im, cam, X, sliced(t), win(t, T_ST + 1.2, T_IN - .1, .5, .4)); dot = ez(t, T_OUT + 1.0, T_OUT + 1.5) * (1 - ez(t, T_GU - .1, T_GU + .3)) + ez(t, T_WK + 1.0, T_WK + 1.4); mark(im, x, y, dot, 118 + 34 * sliced(t), 1.5 * math.sin(t * 1.8)); text(im, (x + 84, y - 26), "our ship", 48, GOLD, win(t, T_OUT + 1.3, T_GE + 1.2, .4, .4), "l", sh=1.)
    brim(im, cam, X, t, win(t, T_ID + 1.2, T_BK + .3, .7, .4))
    v = win(t, T_SA + .1, T_SR + .6, .3, .6); h = sail(im, cam, t, X, v, dep); un = im.copy(); shade(im); im = im * (1 - s) + un * s; words(im, t, h)
    # names on the globe
    I = lambda a, sz=74: tag(im, cam, X, 17.5, 77.5, "India", sz, PAPER, a); I(win(t, T_OUT + 1.2, T_GE + 1.2), 70); I(win(t, T_IN + .4, T_GU + .3), 84); tag(im, cam, X, -1.5, 78.5, "the valley", 62, GOLD, win(t, T_IN + .9, T_GU + .1))
    tag(im, cam, X, -4.6, 140.5, "New Guinea", 68, PAPER, win(t, T_GU + 1.1, T_SA + .6), dy=-56); hl = win(t, T_GU + 1.5, T_SA + .5); tag(im, cam, X, -8.6, 150.1, "82 m up", 70, GOLD, hl); hx, hy, _ = cam.at(-5.42, 150.12, float(G.up(-5.42, 150.12, X)[0])); glow(im, hx, hy, 10, GOLD, hl, 4.); tag(im, cam, X, 19, 77.5, "India", 56, PAPER, win(t, T_SA + 1.4, T_GR + .2)); tag(im, cam, X, -4.6, 140.5, "New Guinea", 50, PAPER, win(t, T_SA + 1.4, T_GR + .2), dy=-50)
    s1, s2 = word("stronger", T_SR), word("weaker", T_WK); tag(im, cam, X, 2.5, 141, "Stronger pull", 78, PAPER, win(t, s1 - .1, T_WK + .3)); tag(im, cam, X, LA - 9, LO, "Weaker pull", 78, PAPER, win(t, s2 - .1, T_WE + .2))
    c = win(t, T_ID + 2.2, T_BK + .3, .6, .4); lb = 1 - ez(t, T_GO - .1, T_GO + .4); cutface(im, cam, .262, .672, "old sea floor", 44, ICE, c * lb * ez(t, T_SK + .5, T_SK + 1.1), "r"); cutface(im, cam, -.24, .655, "hot rock", 48, HOT, c * lb * ez(t, T_PL + .7, T_PL + 1.2), "r")
    Q = lambda s, a: text(im, (W / 2, 1404), s, 30, PAPER, a, sh=1.); Q("True shape: nothing stretched", .95 * win(t, T_OUT + 1.6, T_ST + .4)); Q("Height stretched 10,000 times. Ship not to scale.", .9 * win(t, T_ST + 1.4, T_ID + .3)); Q("Simplified, with height stretched 10,000 times. The cause is still debated.", .9 * c)
    if t > T_DV:                                                     # back down to the real sea: the ship grows out of its own spot on the globe
        k = ez(t, T_DV, T_DV + 1.5); p = calm(t); z = .02 ** (1 - k); r = 1130 * z + 1; cx, cy_ = x + (W / 2 - x) * k, y + (1000 - y) * k; Mx = np.float32([[z, 0, cx - 540 * z], [0, z, cy_ - 1000 * z]]); p = cv2.warpAffine(p.astype(f), Mx, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT); Yy, Xx = np.ogrid[:H, :W]; d = np.hypot(Xx - cx, Yy - cy_); a = (np.clip((r - d) / 2 + .5, 0, 1) * ez(k, 0, .04))[..., None].astype(f); im = im * (1 - a) + p * a; im += np.exp(-((d - r) / 4.5) ** 2)[..., None] * ez(k, .02, .1) * (1 - ez(k, .8, 1)) * A(*GOLD); words(im, t, h)
    return im
def calm(t):
    """the same real sea, lying flat, and the line high above it"""
    im = ship_scene(t); shade(im, .5); a = ez(t, T_BT - .2, T_BT + .5); z = zoom(t); _, y = sp(0, LINE, z)
    if a > .01:
        dark(im, 0, y, W, y, 8, a); l = lay(); [cv2.line(l, (int((q * 44 + 10) * 2), int(y * 2)), (int((q * 44 + 37) * 2), int(y * 2)), (255, 222, 150), 8, cv2.LINE_AA) for q in range(-1, 28)]; x, y1 = sp(800, WL, z); ye = y1 + (y - y1) * ez(t, T_BT, T_BT + .9); cv2.line(l, (int(x * 2), int(y1 * 2)), (int(x * 2), int(ye * 2)), (255, 222, 150), 8, cv2.LINE_AA); dark(im, x, y1, x, ye, 8, a); add_solid(im, l, a); text(im, (x - 40, (y + y1) / 2 - 60), "107 m", 128, WHITE, ez(t, T_BT + .3, T_BT + .7), "r", sh=1.)
    return im
def home(t): im = calm(t); words(im, t, 0.); return im
def words(im, t, h):
    Tt = lambda L, a, b, y=286, s=112, st=120, i=.35: title(im, L, win(t, a, b, i, .3), y, s, st)
    title(im, (("South of India,", PAPER), ("GPS puts this ship", PAPER), ("100 m underwater", GOLD)), 1 - ez(t, T_IS - .25, T_IS + .08), 270, 108, 122)
    Tt((("It isn't.", PAPER),), T_IS, T_SM - .1, 330, 140); Tt((("GPS measures from", PAPER), ("a smooth Earth", GOLD)), T_SM, T_HI - .05, 286, 104)
    Tt((("But the sea", PAPER), ("isn't smooth", GOLD)), T_HI + .1, T_GE - .05); Tt((("Hills and valleys,", PAPER), ("too gentle to see", GOLD)), T_GE + .02, T_ST - .05, 286, 106); Tt((("So we'll stretch it", PAPER), ("10,000 times", GOLD)), T_ST + .02, T_VA - .05, 286, 106)
    Tt((("The deepest", PAPER), ("valley of all", GOLD)), T_VA + .02, T_IN - .05); Tt((("Almost as big", PAPER), ("as India", GOLD)), T_IN + .02, T_GU - .05); Tt((("And a hill", PAPER),), T_GU + .1, T_SA - .05, 330, 128)
    k = win(t, T_SA + .02, T_NE - .05); text(im, (W / 2, 280), "You've risen", 84, PAPER, k, face="Gloock-Regular", sh=.9); text(im, (W / 2, 402), f"{max(h, 0):.0f} metres", 128, GOLD, k, face="Gloock-Regular", sh=.9)
    Tt((("Without ever", PAPER), ("going uphill", GOLD)), T_NE + .02, T_HO - .05); Tt((("How?", PAPER),), T_HO + .02, T_GR - .02, 330, 150, 120, .25); Tt((("Gravity isn't", PAPER), ("the same everywhere", GOLD)), T_GR, T_WE - .05, 286, 94, 108)
    k = win(t, T_WE + .02, T_WHY - .05); title(im, (("You'd weigh", PAPER), ("a penny less", GOLD)), k, 286, 116, 120); n = 70 - .0034 * ez(t, T_WE + .5, T_WE + 2.2); text(im, (W / 2, 540), f"{n:.3f} kg", 74, WHITE, k * ez(t, T_WE + .3, T_WE + .6), sh=1.)
    Tt((("Why weaker", PAPER), ("here?", GOLD)), T_WHY + .02, T_ID - .05); T_PL = word("stirred", T_ID); Tt((("One idea:", PAPER), ("a lost ocean", ICE)), T_ID + .02, T_PL - .05); Tt((("Hot, light rock", HOT), ("pulls less", PAPER)), T_PL, T_GO - .05); Tt((("So the water", PAPER), ("is drawn away", ICE)), T_GO, T_SK2 - .05); Tt((("And the sea", PAPER), ("sinks", GOLD)), T_SK2, T_BK + .1); Tt((("Looks flat.", PAPER),), word("looks", T_FL) - .05, T_BT - .1, 330, 140); Tt((("The bottom", PAPER), ("of a valley", GOLD)), T_BT, END + 9, 286, 112)
CRED = "Sea height above the smooth WGS84 Earth: EGM2008, NGA. A ship's own GPS corrects for this."
def frame(t): im = scene(t); caption(im, t); text(im, (W / 2, 1566), "warmsector.com", 31, PAPER, .92, sh=.8); text(im, (W / 2, 1610), CRED, 21, PAPER, .72, sh=.9); return finish(im, t)
def cover(): im = ship_scene(1.); shade(im, .3); [text(im, (W / 2, 270 + i * 126), s, 112, c, 1., face="Gloock-Regular") for i, (s, c) in enumerate((("South of India,", PAPER), ("GPS puts this ship", PAPER), ("100 m underwater", GOLD)))]; text(im, (W / 2, 1480), "warmsector.com", 46, PAPER, 1.); return finish(im, 1.)
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills":
        L = [cv2.resize(frame(float(s)), (540, 960), interpolation=cv2.INTER_AREA) for s in sys.argv[3:]]; n = 6; L += [L[0] * 0] * (-len(L) % n if len(L) > n else 0); cv2.imwrite(sys.argv[2], np.vstack([np.hstack(L[i:i + n]) for i in range(0, len(L), n)])[..., ::-1], [1, 90])
    if k == "--one": cv2.imwrite(sys.argv[2], frame(float(sys.argv[3]))[..., ::-1], [1, 94])
    if k == "--cover": cv2.imwrite(sys.argv[2], cover()[..., ::-1], [1, 94])
    if k == "--part":
        import imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n; p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", o], stdin=subprocess.PIPE)
        for j in range(a, b): p.stdin.write(frame(j / FPS).tobytes())
        p.stdin.close(); assert p.wait() == 0; print("part", i, a, b)
