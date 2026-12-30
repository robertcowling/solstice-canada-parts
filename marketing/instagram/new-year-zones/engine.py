"""engine.py: "one region, several midnights" New Year films (from ../new-year-oz/film.py). A film is a folder with conf.py, zones.npz and voice/.
    py engine.py canada --stills OUT t t t   half size   |   py engine.py canada --render plates.mp4 [workers]"""
import importlib, json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.join(HERE, "..")
sys.path[:0] = [HERE, os.path.join(UP, "moon"), os.path.join(UP, "new-year-oz"), os.path.join(UP, "moon", "india")]
import moonsky as S, silk                                                                             # noqa: E402
cv2.setNumThreads(1)
NAME = os.environ.get("FILM") or (sys.argv[1] if len(sys.argv) > 1 else "canada"); os.environ["FILM"] = NAME
C_ = importlib.import_module(NAME + ".conf"); DIR = os.path.join(HERE, NAME)
if C_.TEX: S.BOX[C_.TEX[0]] = C_.TEX[1]
FPS, W, H, f32, sm = 30, 1080, 1920, np.float32, S.sm
MARKS = json.load(open(os.path.join(DIR, "voice", "marks.json")))                                       # {name: [start, end]} of each spoken line, film seconds
AT = {k: max(v[0] - .12, 0) for k, v in MARKS["lines"].items()}; END = MARKS["end"]; N = int(END * FPS)
HIT = {z: AT[line] for z, line in C_.HIT.items()}; ASK, PRINT = AT["ask"], AT["step"] - .15; SHOWN = C_.SHOWN
COL = {z: c for z, c in C_.COL.items()}; HOME = C_.HOME
_Z = np.load(os.path.join(DIR, "zones.npz"))["w"].astype(f32) / 255; X0, X1, Y0, Y1, Q = C_.GRID      # (zones, rows, cols) weights 0..1
def C(*c): return np.array(c, f32)
# ---- the Earth at nightfall
def earth(cam, h, T, SS=1.25, scale=1., tint=None, opening=0.):
    c, R, U, F, f, cy = cam; w, hh = int(W * scale * SS), int(H * scale * SS); q = 1 / (scale * SS); sun = S.sun(h).astype(f32)
    X, Y = np.meshgrid(((np.arange(w) + .5) * q - W / 2) / f, (cy - (np.arange(hh) + .5) * q) / f); d = [F[i] + X * R[i] + Y * U[i] for i in range(3)]; nr = np.sqrt(1 + X * X + Y * Y); d = [a / nr for a in d]
    b = sum(d[i] * c[i] for i in range(3)); cc = float(c @ c); disc = b * b - (cc - 1); hit = (disc > 0) & (b < 0); per = np.sqrt(np.maximum(cc - b * b, 1e-9)); t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), -b)
    P = [((c[i] + t * d[i]) / np.where(hit, 1, per)).astype(f32) for i in range(3)]; lat = np.degrees(np.arcsin(np.clip(P[2], -1, 1))).astype(f32); lon = np.degrees(np.arctan2(P[1], P[0])).astype(f32)
    alt = np.degrees(np.arcsin(np.clip(sum(P[i] * sun[i] for i in range(3)), -1, 1))).astype(f32)
    day = sm(alt, -5.5, 7)[..., None]; bell = lambda m, s: np.exp(-((alt - m) / s) ** 2)[..., None]
    dusk = C(1.00, .60, .20) * bell(2.4, 3.2) * .60 + C(1.00, .28, .26) * bell(-1.8, 3.0) * .62 + C(.86, .16, .46) * bell(-4.8, 2.8) * .40 + C(.30, .18, .66) * bell(-8.8, 3.6) * .42
    lim = np.where(b < 0, per - 1, math.sqrt(cc) - 1 + b * .6); yy = np.linspace(0, 1, hh, dtype=f32)[:, None, None]; sky = (C(.003, .014, .034) * (1 - yy) + C(.006, .040, .064) * yy) * np.ones((hh, w, 1), f32)
    e1, e2 = np.exp(-np.maximum(lim, 0) / .010)[..., None], np.exp(-np.maximum(lim, 0) / .05)[..., None]; air = C(.08, .36, .58) * (.16 + .84 * day) + dusk * .75; sky = sky + e1 * air * .85 + e2 * air * .16
    if not hit.all():
        V, mag = S.stars(); z = V @ F; k = z > .2; sx, sy = (W / 2 + f * (V[k] @ R) / z[k]) / q, (cy - f * (V[k] @ U) / z[k]) / q; m2 = mag[k] * (.8 + .2 * np.sin(T * 3 + np.arange(k.sum())))
        ok = (sx > 2) & (sx < w - 3) & (sy > 2) & (sy < hh - 3); st = np.zeros((hh, w), f32); np.add.at(st, (sy[ok].astype(int), sx[ok].astype(int)), np.minimum(m2[ok], 1.4) * SS * SS * 1.7); sky = sky + (cv2.GaussianBlur(st, (0, 0), .62 * SS) * (lim > .012))[..., None] * C(.92, .95, 1.08)
    out = sky
    if hit.any():
        cv = np.clip(-sum(d[i] * P[i] for i in range(3)), .02, 1).astype(f32); fp = (np.degrees(t * nr / f * q) / np.maximum(cv, .15) ** .6).astype(f32); dy, lt, e, _ = S.tex("world").get(lon, lat, fp)
        if C_.TEX:
            x0, x1, y0, y1, _q = C_.TEX[1]; inb = hit & (lon > x0) & (lon < x1) & (lat > y0) & (lat < y1)
            a_, b_, h_, m = S.tex(C_.TEX[0]).get(lon, lat, fp); m = (m * inb).astype(f32); dy = dy * (1 - m[..., None]) + a_ * m[..., None]; lt = lt * (1 - m) + b_ * m; e = e * (1 - m) + h_ * m
        land = cv2.GaussianBlur(np.clip(e / 14 + .25, 0, 1).astype(f32), (0, 0), .5 * SS)[..., None]; px = np.maximum(fp, 1e-5) * 111000
        def lit(a, k): gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=.125); return (gx * .88 + gy * .42) / px * k
        up = np.maximum(e, 0); fine, wide = lit(up, 15), lit(cv2.GaussianBlur(up, (0, 0), 4 * SS), 26); sh = fine + wide * .8; sh = (sh / np.sqrt(1 + (sh / .95) ** 2))[..., None] * land; sea = lit(np.minimum(e, 0), 5); sea = (sea / np.sqrt(1 + (sea / .5) ** 2))[..., None] * (1 - land)
        lum = dy.mean(-1, keepdims=True); g = np.clip(lum + (dy - lum) * 1.75, 0, 1) ** .80; dry = np.clip((g[..., :1] - g[..., 1:2]) * 7 - .15, 0, 1); g = g * (1 - dry) * C(.74, .86, .62) + g ** 1.45 * dry * C(1.16, .73, .56); hi = sm(e, 1800, 4600)[..., None]
        snow = sm(lum[..., 0], .50, .80)[..., None] * np.maximum(hi, sm(np.abs(lat), 46, 62)[..., None] * C_.SNOW)
        dl = g * C(1.12, 1.03, .92) * .90 * (1 + .95 * sh) + .012; dl = dl * (1 - snow) + C(1.0, .98, .96) * (1.02 + .55 * sh) * snow
        nl = (C(.012, .034, .078) + g * C(.150, .150, .230) * .85) * (1 + 1.0 * sh); nl = nl * (1 - snow) + C(.22, .34, .56) * (.80 + .85 * sh) * snow
        depth = np.exp(-np.clip(-e, 0, None) / 240)[..., None]; deep = np.exp(-np.clip(-e, 0, None) / 2300)[..., None]
        ds = (C(.004, .058, .120) + C(.004, .070, .085) * deep + C(.040, .270, .235) * depth) * (1 + .55 * sea); ns = (C(.003, .028, .054) + C(.003, .032, .044) * deep + C(.006, .075, .078) * depth) * (1 + .7 * sea)
        gnd = (nl * land + ns * (1 - land)) * (1 - day) + (dl * land + ds * (1 - land)) * day
        catch = np.clip(.55 + 1.25 * sh, 0, 1.9); gnd = gnd * (1 - land * .34 * bell(-1.5, 5.) - (1 - land) * .30 * bell(0, 6)); gnd = gnd + dusk * land * (.12 + .95 * g + .45 * snow) * catch
        n1, n2 = S.nz(S.noise(4., 21), lon * 22 + T * 3.0, lat * 34 - T * 2.0), S.nz(S.noise(9., 22), lon * 14 - T * 2.2, lat * 26 + T * 1.6); shim = np.clip(1 + .045 * n1 + .075 * n2, .7, 1.4)[..., None]; gnd = gnd + (1 - land) * dusk * C(.92, .62, .74) * (.40 + .10 * depth) * shim
        co = cv2.GaussianBlur(land, (0, 0), 1.1 * SS); edge = (4 * co * (1 - co))[..., None]
        wash, front, boost, got = tint(lon, lat, hit, SS); lg = g.mean(-1, keepdims=True)
        gnd = gnd * (1 - .85 * got * land) + land * (wash * (.16 + 1.25 * np.minimum(lg, .5)) * (1 + 1.0 * sh) + front * (.30 + .8 * np.minimum(lg, .5))) + edge * (C(.30, .62, .80) * .42 + wash * 1.5) + (cv2.GaussianBlur(edge, (0, 0), 1.6 * SS)[..., None] * C(1.9, 2.1, 2.2) * opening * got)
        tw = 1 + .16 * S.nz(S.noise(2.2, 21), lon * 40 + T * 5, lat * 40 - T * 4)[..., None]; on = (1 - sm(alt, -13.5, -6.5))[..., None]; l2 = lt ** 1.15; b1, b2, b3 = (cv2.GaussianBlur(l2, (0, 0), k * SS)[..., None] for k in (1.3, 5, 17))
        gnd = gnd + (l2[..., None] * C(1.75, 1.36, .78) * tw + b1 * C(.80, .50, .20) + b2 * C(.46, .23, .07) + b3 * C(.34, .15, .04)) * on * .95 * boost
        am = (1 - np.exp(-.030 / np.maximum(cv, .03)))[..., None]; gnd = gnd * (1 - am * .65) + (C(.10, .38, .56) * (.10 + .90 * day) + dusk * .5) * am
        aa = np.clip((1 - per) * f / nr * scale * SS / max(math.sqrt(cc - 1), .05) + .5, 0, 1)[..., None] * (b < 0)[..., None]; out = gnd * aa + sky * (1 - aa)
    im = cv2.resize(out.astype(f32), (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA); br = np.maximum(im - .80, 0); im = im + cv2.GaussianBlur(br, (0, 0), 6 * scale) * .40 + cv2.GaussianBlur(br, (0, 0), 28 * scale) * .22
    im = np.clip(1 - np.exp(-im * 1.75), 0, 1) ** (1 / 1.75); im = np.clip(im - .045 * (1 - im) ** 3, 0, 1); im = im + np.random.default_rng(int(T * 30) + 1).normal(0, .006, im.shape[:2])[..., None].astype(f32); return np.clip(im * 255, 0, 255).astype(np.uint8)
# ---- camera
@lru_cache(None)
def path():
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    k = [(-1, *C_.WIDE_VIEW), (SHOWN, *C_.WIDE_VIEW)] + [(AT[n] + d, *v) for n, d, v in C_.KEYS] + [(END + 1, *C_.KEYS[-1][2])]
    k = np.array(k, float); t = np.arange(-1, END + 1, 1 / FPS); v = PchipInterpolator(k[:, 0], np.c_[k[:, 1:3], np.log(k[:, 3])])(t); return t, gaussian_filter1d(v, .42 * FPS, axis=0, mode="nearest")
def cam(t): T, P = path(); la, lo, d = (np.interp(t, T, P[:, i]) for i in range(3)); return S.orbit(la, lo, 0, C_.TILT, math.exp(d), cy=1085)
@lru_cache(None)
def dist(z):
    la, lo = HOME[z]; y = Y1 - (np.arange(_Z.shape[1]) + .5) / Q; x = X0 + (np.arange(_Z.shape[2]) + .5) / Q
    return (np.hypot((x[None] - lo) * np.cos(np.radians(y))[:, None], y[:, None] - la)).astype(f32)
def tinter(t):
    wash, front, boost, GOT = np.zeros((*_Z.shape[1:], 3), f32), np.zeros((*_Z.shape[1:], 3), f32), np.ones(_Z.shape[1:], f32), np.zeros(_Z.shape[1:], f32)
    if t < SHOWN + .8:                                                              # frame 0: every midnight at once
        e = 1 - float(sm(t, SHOWN, SHOWN + .8)); f0 = 1 + .30 * math.exp(-t / .6)
        for z in COL: m = _Z[z - 1] * e; GOT = np.maximum(GOT, m); wash += (m * .80 * f0)[..., None] * (C(*COL[z]) / 255) ** 1.8; boost += m * .8
    for z, t0 in HIT.items():
        a = t - t0
        if a < 0: continue
        m = _Z[z - 1]; d = dist(z); R = C_.WAVE * (1 - math.exp(-a / .85)) + 3 * a; c = (C(*COL[z]) / 255) ** 1.8; on = (np.clip((R - d) + .5, 0, 1) * m).astype(f32); lift = .62 + .45 * math.exp(-a / 1.6)
        GOT = np.maximum(GOT, on); wash += (on * lift)[..., None] * c; front += (np.exp(-((R - d) / 1.5) ** 2) * m * 1.5 * math.exp(-a / 1.3))[..., None].astype(f32) * (c * .7 + .3); boost += on * (.35 + 1.1 * math.exp(-a / .7))
    def f(lon, lat, hit, SS):
        x, y = ((lon - X0) * Q - .5).astype(f32), ((Y1 - lat) * Q - .5).astype(f32); g = lambda a: cv2.remap(a.astype(f32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        inb = hit & (lon > X0) & (lon < X1) & (lat > Y0) & (lat < Y1); q = inb[..., None].astype(f32)
        return g(wash) * q, g(front) * q, np.where(inb, g(boost), 1)[..., None].astype(f32), (g(GOT) * inb)[..., None].astype(f32)
    return f
# ---- type
@lru_cache(None)
def font(k, s): return ImageFont.truetype(os.path.join(UP, "moon", "fonts", {"g": "Gloock-Regular.ttf", "i": "Inter-Bold.ttf"}[k]), s)
WHITE, SOFT, GOLD = (248, 248, 252), (206, 216, 232), (255, 214, 92)
@lru_cache(None)
def sprite(txt, f, col, shade):
    b_ = f.getbbox(txt, anchor="ls"); m = 26; w, h = int(b_[2] - b_[0]) + 2 * m, int(b_[3] - b_[1]) + 2 * m; o = (m - b_[0], m - b_[1]); l = Image.new("L", (w, h), 0); ImageDraw.Draw(l).text(o, txt, font=f, fill=255, anchor="ls"); a = np.asarray(l, f32) / 255
    k = Image.new("L", (w, h), 0); ImageDraw.Draw(k).text((o[0], o[1] + 2), txt, font=f, fill=255, anchor="ls", stroke_width=3); k = np.clip(cv2.GaussianBlur(np.asarray(k, f32) / 255, (0, 0), 7) * 1.5, 0, .8) * shade; return a, k, o, f.getlength(txt), np.array(col, f32)
class Words:
    def __init__(s, im): s.a = im
    def put(s, x, y, txt, f, col, a=1., anchor="mm", shade=1.):
        if a <= .004: return
        q, k, o, wd, c = sprite(txt, f, tuple(col), shade); asc, desc = f.getmetrics(); X = x - o[0] - {"l": 0, "m": wd / 2, "r": wd}[anchor[0]]; Y = y - o[1] + (asc - desc) / 2; x0, y0 = math.floor(X), math.floor(Y); M = np.array([[1, 0, X - x0], [0, 1, Y - y0]], f32); h, w = q.shape
        q, k = (cv2.warpAffine(z, M, (w + 1, h + 1), flags=cv2.INTER_LINEAR) * a for z in (q, k)); u0, v0, u1, v1 = max(x0, 0), max(y0, 0), min(x0 + w + 1, W), min(y0 + h + 1, H)
        if u1 <= u0 or v1 <= v0: return
        r = (slice(v0 - y0, v1 - y0), slice(u0 - x0, u1 - x0)); d = s.a[v0:v1, u0:u1]; d *= (1 - k[r])[..., None]; d *= (1 - q[r])[..., None]; d += q[r][..., None] * c
    def dot(s, x, y, r, col, a):
        x0, y0 = int(x) - 24, int(y) - 24; g = np.mgrid[0:48, 0:48].astype(f32); m = np.clip(r + .5 - np.hypot(g[1] + x0 - x, g[0] + y0 - y), 0, 1) * a; d = s.a[max(y0, 0):y0 + 48, max(x0, 0):x0 + 48]; m = m[max(-y0, 0):, max(-x0, 0):][:d.shape[0], :d.shape[1], None]; d *= 1 - m; d += m * np.array(col, f32)
def fade(t, a, c, i=.28, o=.28): return float(sm(t, a, a + i) * (1 - sm(t, c - o, c)))
def labels(w, t, c):
    f = font("i", 36)
    for n, la, lo, z, an, dx, dy, a, e, stamp in C_.towns(AT, HIT, END):
        x, y, ok = S.project(c, S.pt(la, lo)); k = fade(t, a, e, .5, .5)
        far = x + dx + (f.getlength(n) if an == "l" else 0); k *= float(sm(x, 0, 60) * (1 - sm(far, 1064, 1080)) * (1 - sm(y, 1560, 1620)) * sm(y + dy, 575, 625))
        if not ok or k <= .01: continue
        g = float(sm(t, HIT[z] - .1, HIT[z] + .5)); col = tuple((np.array(WHITE) * (1 - g) + np.array(COL[z]) * g).astype(int)); w.dot(x, y, 7 + 5 * math.exp(-((t - HIT[z] - .3) / .5) ** 2), col, k); w.put(x + dx, y + dy, n, f, WHITE, k, an + "m")
        if stamp: q, s0, s1 = stamp; w.put(x + dx, y + dy + 40, q, f, COL[z], k * fade(t, s0, s1, .4, .5), an + "m")
def rings(im, t, c):
    o = np.zeros((H, W, 3), f32)
    for z, t0 in HIT.items():
        a = t - t0
        if 0 <= a < 2.4:
            x, y, ok = S.project(c, S.pt(*HOME[z]))
            for j in range(2):
                q = a - j * .22
                if q > 0: L = np.zeros((H, W), np.uint8); cv2.circle(L, (round(x * 16), round(y * 16)), round(16 * (20 + 420 * (1 - math.exp(-q * 1.7)))), 255, 5 - j * 2, cv2.LINE_AA, 4); o += (L.astype(f32) * math.exp(-q * 2.2) * .7)[..., None] * C(*COL[z]) / 255
    return im + (o + cv2.GaussianBlur(o, (0, 0), 9) * 1.3 if o.any() else 0)
FAN = [(.10, 0, 125, 150), (.65, -95, 175, 112), (1.10, 62, 205, 118), (1.70, -28, 215, 138)]
SHELLS = [(z, HIT[z] + a, dx, up, R * C_.BOOM) for z in HIT for a, dx, up, R in FAN] + [(z, ASK + .3 + .30 * n + 1.25 * m, 26 * (-1) ** (m + n), 105 + 25 * m, 92) for m in range(3) for n, z in enumerate(C_.FINALE)]
def fireworks(im, t, c):
    live = []
    for n, (z, t0, dx, up, R) in enumerate(SHELLS):
        if -silk.RISE < t - t0 < silk.LIFE: x, y, ok = S.project(c, S.pt(*HOME[z])); live.append((x + dx, y - up, t - t0, R, np.array(COL[z], f32) / 255, 31 + 7 * n))
    return silk.draw(im.astype(f32), live)
# ---- the ending: the real print hanging in our living room (the room clip is private and stays on this PC)
@lru_cache(None)
def sheet():
    a = cv2.cvtColor(cv2.imread(os.path.join(HERE, "print", C_.PRINT)), cv2.COLOR_BGR2RGB); return cv2.resize(a, (1754, int(a.shape[0] * 1754 / a.shape[1])), interpolation=cv2.INTER_AREA)
def ending(t):
    import room as R
    u = max(t - PRINT, 0); P0 = AT["print"] - PRINT - .1; v = float(sm(u, P0, P0 + 2.4)); fx, fy = C_.FOCUS; z0 = C_.ZOOM + .12 * min(u, 6) / 6
    z = math.exp(math.log(z0) * (1 - v) + math.log(1.12) * v); k = min(max((z - 1) / 1.5, 0), 1.0)
    px, py = R.BX + R.BW * (fx * (1 - v) + .5 * v), R.BY + R.BH * (fy * (1 - v) + .4 * v); cx, cy = W / 2 + (px - W / 2) * k, H / 2 + (py - H / 2) * k
    tx, ty = W / 2 - cx * z, (1060 if v < .5 else 1060 - 100 * (v - .5) * 2) - cy * z if k >= 1 else H / 2 - cy * z
    ty = H / 2 + (1060 - H / 2) * (1 - v) - cy * z
    im = cv2.warpAffine(R.room(min(u * .7, 9.4)), f32([[z, 0, tx], [0, z, ty]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); A = sheet(); s = A.shape[1] / R.BW; r = s / z
    if r > 1.02: A = cv2.resize(A, None, fx=1 / r, fy=1 / r, interpolation=cv2.INTER_AREA); s = A.shape[1] / R.BW
    q = 2; m = f32([[z / s, 0, R.BX * z + tx], [0, A.shape[1] / A.shape[0] * R.BH / R.BW * z / s, R.BY * z + ty]]) * q; dn = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA).astype(f32)
    pr = dn(cv2.warpAffine(A, m, (W * q, H * q), flags=cv2.INTER_LINEAR)); al = dn(cv2.warpAffine(np.full(A.shape[:2], 255, np.uint8), m, (W * q, H * q)))[..., None] / 255; P, G = R.light(); n = f32([[z, 0, R.BX * z + tx], [0, z, R.BY * z + ty]]); P, G = (cv2.warpAffine(a, n, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for a in (P, G))
    g = P.mean(-1, keepdims=True); P = P * .4 + g * .6; im = np.clip(im * (1 - al) + (pr * (P * .65 + .42) + G + 3) * al, 0, 255).astype(f32)
    y = np.linspace(0, 1, H, dtype=f32)[:, None, None]; im *= 1 - .55 * np.clip((.34 - y) / .34, 0, 1) - .34 * np.clip((y - .70) / .3, 0, 1)
    w = Words(im); e = AT["print"] - PRINT
    for j, (txt, size, col) in enumerate(C_.END_A): w.put(540, 290 + 110 * j, txt, font("g", size), col, fade(u, .15 + .7 * j, e + .1))
    q_ = float(sm(u, e + .35, e + .8)); w.put(540, 270, "Every hour of your year", font("g", 82), WHITE, q_); w.put(540, 370, "as the colour of its sky", font("g", 82), GOLD, q_); w.put(540, 1560, "warmsector.com", font("i", 62), WHITE, q_)
    return im
def frame(t, SS=1.25, scale=1.):
    x = float(sm(t, PRINT - .25, PRINT + .25)); out = None
    if x < 1:
        c = cam(t); im = earth(c, C_.HOUR + 1.6 * t / END, t, SS=SS, scale=scale, tint=tinter(t), opening=1 - float(sm(t, SHOWN, SHOWN + .8))); im = cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC) if scale != 1 else im
        im = fireworks(im, t, c); im = rings(im.astype(f32), t, c).astype(f32); w = Words(im); labels(w, t, c)
        for a, b, rows in C_.cards(AT):
            k = fade(t, a, b) if a > 0 else 1 - float(sm(t, b - .5, b))
            for y, txt, fk, size, col in rows: w.put(540, y, txt, font(fk, size), col, k)
        w.put(540, 1660, "warmsector.com", font("i", 36), SOFT, .95); out = im
    if x > 0: e = ending(t); out = e if out is None else out * (1 - x) + e * x
    return np.clip(out + .5, 0, 255).astype(np.uint8)
CUT_AT = int((PRINT - .25) * FPS)            # before this every frame is globe only (runners); after it the ending, on this PC
ENC = ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"]
def encode(out, rng, workers):
    from multiprocessing import Pool
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-", *ENC, out], stdin=subprocess.PIPE)
    with Pool(workers) as P:
        for im in P.imap(job, rng): p.stdin.write(im)
    p.stdin.close(); assert p.wait() == 0; print("done", out, len(rng), flush=True)
def job(i): return frame(i / FPS, 1.0).tobytes()
if __name__ == "__main__":
    a = sys.argv[2:]
    if a[0] == "--stills":
        os.makedirs(a[1], exist_ok=True)
        for t in map(float, a[2:]): Image.fromarray(frame(t, 1.25, .5)).resize((540, 960), Image.LANCZOS).save(f"{a[1]}/t_{t:05.2f}.jpg", quality=92)
    if a[0] == "--part":                                                     # --part i n DIR
        i, n = int(a[1]), int(a[2]); os.makedirs(a[3], exist_ok=True); encode(f"{a[3]}/part_{i:02d}.mp4", range(CUT_AT * i // n, CUT_AT * (i + 1) // n), os.cpu_count())
    if a[0] == "--tail": encode(a[1], range(CUT_AT, N), int(a[2]) if len(a) > 2 else 3)
