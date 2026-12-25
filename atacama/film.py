"""film.py: "This desert touches the Pacific Ocean." One unbroken flight round the Atacama: the trap, the cold sea, the lid, the wall, and the real cloud that proves it.
py film.py --stills OUT.jpg t t .. | --one OUT.jpg t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
cv2.setNumThreads(int(os.environ.get("CVT", 3))); HERE, W, H, FPS, f, A, S = G.HERE, G.W, G.H, 30, np.float32, G.A, G.S
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); END = M["nobody"] + .05
NAVY = (30, 36, 92); GOLD, PAPER, ICE, COPPER, JADE = (255, 216, 146), (250, 247, 240), (164, 218, 255), (255, 178, 122), (150, 232, 204)
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after - .01)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.35, o=.35): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
def text(im, xy, s, size, col=PAPER, a=1., anchor="mm", face="Inter-Bold", sh=.85, space=0):
    if a <= .01 or not s: return
    ft = font(face, size); adv = [ft.getlength(c) + space for c in s] if space else None; tw = sum(adv) - space if space else ft.getlength(s); w, h = int(tw) + 120, int(size * 1.6) + 90; x, y = xy; ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]; m = Image.new("L", (w, h), 0); D = ImageDraw.Draw(m)
    if space:
        q = ax - {"m": tw / 2, "l": 0, "r": tw}[anchor[0]]
        for c, d in zip(s, adv): D.text((q, h / 2), c, font=ft, fill=255, anchor="lm"); q += d
    else: D.text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m")
    fx, fy = x - ax, y - h / 2; ix, iy = math.floor(fx), math.floor(fy); m = cv2.warpAffine(np.asarray(m), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f) / 255
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.6) * 1.6 + cv2.GaussianBlur(m, (0, 0), 14) * 1.5, 0, 1) * sh; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; k = s1[q][..., None] * a; r *= 1 - k; r += k * A(9, 7, 22) * .8; m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
def title(im, L, a, y=292, size=104, step=108):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=.9)
def glow(im, x, y, r, col, a, big=2.6):
    k = int(r * big * 2.4) + 2; x0, x1, y0, y1 = max(0, int(x - k)), min(W, int(x + k)), max(0, int(y - k)), min(H, int(y + k))
    if x1 <= x0 or y1 <= y0 or a <= .01: return
    Yy, Xx = np.ogrid[y0:y1, x0:x1]; d = np.hypot(Xx + .5 - x, Yy + .5 - y); s = im[y0:y1, x0:x1]; s += (np.exp(-(d / (r * big)) ** 2) * .55 * a)[..., None] * A(*col); c = (np.clip(r - d + .5, 0, 1) * a)[..., None]; s *= 1 - c; s += c * A(255, 248, 232)
def lay(): return np.zeros((H * 2, W * 2, 3), np.uint8)
def add(im, l, blur=0., gain=1., cover=0.):
    l = cv2.resize(l, (W, H), interpolation=cv2.INTER_AREA).astype(f) * gain
    if cover: im *= 1 - np.clip(l.max(-1, keepdims=True) / 255, 0, 1) * cover
    im += (l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.4 if blur else 0)) * (1 - im / 330).clip(.12, 1)
def seg(l, x, y, k, col, w):
    """a line whose brightness k runs along it"""
    for i in range(len(x) - 1):
        c = (k[i] + k[i + 1]) / 2
        if c > .015 and -200 < x[i] < W + 200 and -200 < y[i] < H + 200 and -200 < x[i + 1] < W + 200 and -200 < y[i + 1] < H + 200: cv2.line(l, (int(x[i] * 32), int(y[i] * 32)), (int(x[i + 1] * 32), int(y[i + 1] * 32)), tuple(int(min(v * c, 255)) for v in col), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
# ---------- the real day of cloud
@lru_cache(None)
def day(): z = np.load(f"{HERE}/data/clouds.npz"); return z["a"].astype(f) / 255, z["b"].astype(f) / 255, z["h"].astype(f) * 60, [str(x) for x in z["t"]]
@lru_cache(None)
def flows(i):
    a, b, _, _ = day(); p, q = [cv2.resize((np.clip(b[j] * a[j] * 1.2, 0, 1) * 255).astype(np.uint8), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for j in (i, i + 1)]; o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); return tuple(cv2.resize(cv2.GaussianBlur(o.calc(x, y, None), (0, 0), 5), None, fx=2, fy=2) * 2 for x, y in ((p, q), (q, p)))
def cloud(n, tall=1.):
    """the sky at frame n of the day (a fraction is part way between two pictures); tall squeezes the storm tops"""
    a, b, h, _ = day(); n = min(max(n, 0), len(a) - 1.001); i = int(n); u = n - i; F, B = flows(i); hh, ww = a[0].shape; X, Y = np.meshgrid(np.arange(ww, dtype=f), np.arange(hh, dtype=f)); o = []
    for v in (a, b, h): p = cv2.remap(v[i], X - F[..., 0] * u, Y - F[..., 1] * u, 1, borderMode=cv2.BORDER_REPLICATE); q = cv2.remap(v[i + 1], X - B[..., 0] * (1 - u), Y - B[..., 1] * (1 - u), 1, borderMode=cv2.BORDER_REPLICATE); o.append(p * (1 - u) + q * u)
    o[2] = 1000 + (o[2] - 1000) * tall; return tuple(np.ascontiguousarray(x.astype(f)) for x in o)
# ---------- the flight: seconds -> lat, lon, distance, height on screen, tilt, bearing, stretch of the heights, cloud, how far the front has dropped, tallness of storm tops
CUT = -19.3; T_SEA, T_HUM, T_LID, T_AND, T_SP, T_BO = (M[k] for k in ("sea", "humboldt", "lid", "andes", "space", "both"))
KEY = [(0, -20.5, -62.5, 1.92, 1030, 5, 0, 12, 0, 0, .62), (.9, -20.6, -62.9, 1.80, 1030, 7, 0, 12, 0, 0, .62), (M["hook_end"] + .1, -21.6, -69.6, .92, 1090, 32, -4, 14, .55, 0, .62), (word("fourteen"), -19.4, -70.6, .40, 1110, 53, 4, 16, 1, 0, .6), (M["city_end"], -19.2, -70.4, .33, 1110, 56, 7, 16, 1, 0, .6), (M["trap_end"] - .3, -21.6, -70.6, .62, 1110, 47, -3, 16, 1, 0, .6),
       (T_HUM + .4, -27.0, -75.5, .74, 1120, 44, 4, 16, .0, 0, .6), (M["humboldt_end"] - .6, -21.5, -74.0, .58, 1110, 52, 5, 18, .0, 0, .6), (T_LID + 1.5, CUT, -71.7, .172, 1150, 74, 0, 36, .0, .13, .5), (M["cloud_end"], CUT, -71.4, .162, 1150, 75, 0, 36, .0, .15, .5),
       (T_AND + 1.7, CUT, -67.9, .196, 1150, 74, 0, 34, .0, .15, .5), (M["amazon_end"], CUT, -66.9, .205, 1150, 73, 0, 34, .0, .15, .5), (T_SP + .45, -19.7, -67.9, .40, 1150, 57, 0, 24, .35, 0, .55), (T_SP + 1.9, -20.0, -70.0, .92, 1150, 26, 0, 16, 1, 0, .6), (M["both_end"], -20.0, -69.8, .80, 1150, 32, 0, 16, 1, 0, .6), (END + .5, -20, -69, 1.05, 1160, 26, 0, 15, 1, 0, .6)]
@lru_cache(None)
def spline():
    from scipy.interpolate import PchipInterpolator
    k = np.array(KEY, float); k[:, 3] = np.log(k[:, 3]); return PchipInterpolator(k[:, 0], k[:, 1:]), k[0, 0], k[-1, 0]
def flight(t):
    p, a, b = spline(); g = np.linspace(-.5, .5, 11); w = np.exp(-(g / .28) ** 2); v = (np.stack([p(np.clip(t + x, a, b)) for x in g]) * w[:, None]).sum(0) / w.sum(); v[2] = math.exp(v[2]); return v
SKY = [(0, 2.), (M["trap_end"] + 1.2, 22.), (T_SP - .2, 22.01), (T_SP, 3.), (M["both_end"], 44.), (END + 1, 52.)]
def skyn(t): n = len(day()[0]) - 1.01; return float(np.interp(t, [a for a, _ in SKY], [b for _, b in SKY])) * n / 53
# ---------- the current
@lru_cache(None)
def paths(): p = np.load(f"{HERE}/data/flow.npz")["p"]; r = np.random.default_rng(2); return p, r.random((len(p), 4)), np.linspace(0, 1, p.shape[1])
def coastal(im, cam, t, a, ca=None, head=9., slab=0.):
    """ribbons of cold water running north, each with a bright pulse; head (0 to 1) lets them grow up the coast from the far south"""
    if a <= .01: return
    p, r, s = paths(); l, m = lay(), lay(); n = len(p); v = G.vec(p[..., 0].ravel(), p[..., 1].ravel(), .0006); x, y, _, ok = cam.project(v); x, y, ok = (q.reshape(n, -1) for q in (x, y, ok)); lat = p[..., 0]; grow = np.clip((head - (lat + 47) / 45) / .06, 0, 1); off = np.ones_like(lat)
    if ca is not None: off = 1 - .92 * np.clip(cv2.remap(ca, ((p[..., 1] + 98) * 22).astype(f), ((4 - lat) * 22).astype(f), 1), 0, 1)
    off = off * (1 - slab * (lat < CUT + .1))
    for i in range(n):
        q = (s * 1.5 - t * (.20 + .10 * r[i, 0]) + r[i, 1]) % 1; e = np.sin(np.pi * np.clip(s, 0, 1)) ** .4 * ok[i] * grow[i] * off[i]; seg(l, x[i], y[i], e * (.16 + .16 * r[i, 2]), (70, 150, 255), 1.5 + 1.6 * r[i, 3]); seg(m, x[i], y[i], e * q ** 5 * (.5 + .5 * r[i, 2]), (178, 228, 255), 1.7 + 2.0 * r[i, 3])
    add(im, l, 4, a); add(im, m, 6, a)
# ---------- the slice: lid, trapped cloud, sinking air, the wall, the rain
def up(ft_m, ex): return ft_m * ex / G.RE
@lru_cache(None)
def hts(): z = np.load(f"{HERE}/data/real.npz")["h"].astype(f); return cv2.GaussianBlur(np.maximum(z, 0), (0, 0), 2)
def stretch(drop): return 7. + 3. * ez(drop, 0, .1)               # how much the peaks are stretched; the range they stand on takes ex
def ground(la, lo, k=.3):
    """the height the picture is drawn at: the broad range, with its peaks k as tall"""
    q = lambda a: cv2.remap(a, (np.atleast_1d((np.asarray(lo) + 100) * 40 - .5)).astype(f), (np.atleast_1d((14 - np.asarray(la)) * 40 - .5)).astype(f), 1).ravel()
    h, b = q(hts()), q(broad()); return np.maximum(b + (h - b) * k, 0)
@lru_cache(None)
def broad(): return np.load(f"{HERE}/data/real.npz")["hb"].astype(f)
LIDH = 1350.
def lid(im, cam, t, ex, a, dep):
    """warm air resting on cold: a glowing sheet over the sea, and the cloud trapped flat beneath it (drawn)"""
    if a <= .01: return
    lo = np.linspace(-92, -70.15, 260)
    la = np.linspace(CUT, CUT + 9, 14); l = lay()
    for k_, q in enumerate(la):
        z = LIDH + 40 * np.sin(lo * 1.4 + t * .9 + k_ * .5); x, y, _, _ = cam.project(G.vec(np.full_like(lo, q), lo, up(z, ex))); w = (1. if k_ == 0 else .34 * (1 - k_ / 14)); seg(l, x, y, S(-lo, 70.0, 70.6) * w, (255, 178, 112), 3.4 if k_ == 0 else 1.6)
    add(im, l, 9, a)
@lru_cache(None)
def rnd(k, n=420): return np.random.default_rng(k).random((n, 6))
def sinking(im, cam, t, ex, a):
    """air sinking from high up, slowing and spreading as it meets the lid"""
    if a <= .01: return
    l = lay()
    for g in rnd(21, 120):
        lo = -78 + 7.5 * g[0]; la = CUT + 4 * g[1] ** 2; u = (g[2] + t * .16 * (.7 + .6 * g[3])) % 1; q = np.linspace(max(0, u - .22), u, 9); z = 9200 - (9200 - LIDH - 160) * np.sin(q * np.pi / 2); x, y, _, _ = cam.project(G.vec(np.full(9, la), lo - 1.6 * np.clip(q - .7, 0, 1) ** 1.5 * 4, up(z, ex))); seg(l, x, y, np.linspace(0, 1, 9) ** 1.5 * math.sin(math.pi * u) ** .6 * .75, (255, 176, 116), 2.3)
    add(im, l, 5, a * .9)
@lru_cache(None)
def drops():
    """where rain falls, chosen by how much ERA5 says falls there"""
    z = np.load(f"{HERE}/data/real.npz"); R, LA, LO = z["rain"], z["lat"], z["lon"]; r = np.random.default_rng(12); la, lo = r.uniform(CUT, -3, 32000), r.uniform(-79, -52, 32000); la[:12000] = CUT + r.random(12000) ** 1.6 * 3.2; v = cv2.remap(R.astype(f), ((lo + 130) * 4).astype(f)[None], ((20 - la) * 4).astype(f)[None], 1)[0]; k = r.random(32000) < np.clip((v - 300) / 3400, 0, 1) ** 1.1 * .55; return la[k][:5200], lo[k][:5200], r.random((32000, 3))[:5200]
def rain(im, cam, t, ex, a, dep, east=None, size=1.):
    if a <= .01: return
    la, lo, r = drops(); n = min(len(la), len(r)); la, lo, r = la[:n], lo[:n], r[:n]; k = S(lo, east, east + 1.5) if east is not None else np.ones(n); g = ground(la, lo); base = np.maximum(g + 900, 4300); u = (r[:, 0] + t * (.62 + .3 * r[:, 1])) % 1; z1 = base + (g - base) * u; z0 = np.minimum(z1 + 620 * size, base); x0, y0, _, _ = cam.project(G.vec(la, lo, up(z0, ex))); x1, y1, d, v = cam.project(G.vec(la, lo, up(z1, ex))); ix, iy = x1.astype(int), y1.astype(int); ok = v & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H); ok[ok] &= d[ok] < dep[iy[ok], ix[ok]] + .004; l = lay()
    for i in np.flatnonzero(ok): c = (.35 + .65 * r[i, 2]) * k[i]; cv2.line(l, (int(x0[i] * 32), int(y0[i] * 32)), (int(x1[i] * 32), int(y1[i] * 32)), tuple(int(q * c) for q in (92, 178, 186)), 2, cv2.LINE_AA, 4)
    add(im, l, 4, a)
@lru_cache(None)
def soft(): return cv2.GaussianBlur(hts(), (0, 0), 26)
def moist(im, cam, t, ex, a, dep):
    """wet air from the Amazon running west, climbing the far side in smooth curves and stopping there"""
    if a <= .01: return
    l = lay(); K = 44
    for g in rnd(33, 260):
        la = CUT + .05 + 7 * g[0] ** 1.8; u = (g[1] + t * .17 * (.7 + .6 * g[2])) % 1; q = np.linspace(max(0, u - .17), u, K); end = -65.4 - .25 * (la - CUT); lo = -50 + (end + 50) * q
        gr = cv2.remap(soft(), ((lo + 100) * 40 - .5).astype(f), np.full(K, (14 - la) * 40 - .5, f), 1).ravel(); b = 700 + 1500 * g[3]; z = 260 * np.logaddexp(b / 260, (gr + 350) / 260) + 2300 * np.clip((q - .66) / .34, 0, 1) ** 1.7 * (1 - g[3] * .45)
        x, y, d, v = cam.project(G.vec(np.full(K, la), lo, up(z, ex))); seg(l, x, y, np.linspace(0, 1, K) ** 1.5 * math.sin(math.pi * min(u * 1.02, 1)) ** .5 * (1 - S(q, .90, 1.)) * v * .8, (128, 226, 196), 2.4)
    add(im, l, 5, a)
# ---------- words
LINES = """Yet one city here|went fourteen years,|without a single drop of rain.|This is the Atacama.|And it's caught in a trap.|On one side, the sea.|It's cold.|The Humboldt Current|drags chilly water up|from the far south,|all along the coast.|That chills the air.|And warm air, sinking from above,|sits on top like a lid.|Cloud forms, but it can't|climb high enough to rain.|On the other side, the Andes.|A wall, more than|six kilometres high.|Wet air from the Amazon|hits the far side, climbs,|and rains itself out.|Now look at it from space.|This is one real day.|Cloud on the left.|Cloud on the right.|And nothing in the middle.""".split("|")
def phrases():
    i = next(k for k, w in enumerate(WORDS) if w[2] == "Yet"); o = []
    for L in LINES: n = len(L.split()); g = WORDS[i:i + n]; assert " ".join(w[2] for w in g) == L, (L, g); o.append([g[0][0], 0, g[-1][1], L]); i += n
    for a, b in zip(o, o[1:]): a[1] = b[0]
    o[-1][1] = 999; return o
PH = phrases()
def caption(im, t, y=1482):
    for a, n, e, s in PH:
        if s in ("This is the Atacama.", "And it's caught in a trap.", "This is one real day."): continue      # the title already says it
        b = min(n, e + .55)
        if a - .06 <= t < b - .06: k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, 54, PAPER, k, sh=1.)
def shade(im): Y = np.linspace(0, 1, H, dtype=f)[:, None, None]; im *= 1 - (.42 * np.clip((.30 - Y) / .30, 0, 1) + .62 * np.clip((Y - .68) / .22, 0, 1))
def tag(im, cam, la, lo, s, a, side="l", dx=22, dy=0, size=40, col=PAPER, r=6, h=0.):
    x, y, v = cam.at(la, lo, h)
    if v and a > .01: glow(im, x, y, r, col, a); text(im, (x + (dx if side == "l" else -dx), y + dy), s, size, col, a, side, face="Gloock-Regular" if size > 60 else "Inter-Bold", sh=1.)
def put(im, cam, la, lo, h, s, size, col, a, **k):
    x, y, v = cam.at(la, lo, h)
    if a > .01: text(im, (min(max(x, 130), W - 130) if k.pop("keep", False) else x, y), s, size, col, a, **k)
def glowline(im, cam, ex, k, g=1.1):
    """the desert strip lit from inside"""
    if k <= .01: return
    ly = np.linspace(-17.4, -27.5, 40); lx = np.interp(-ly, [17.4, 18.4, 21, 24, 27.5], [-71.6, -70.0, -69.7, -69.9, -70.6]); x, y, _, _ = cam.project(G.vec(ly, lx, up(ground(ly, lx), ex))); z = min(.85 / cam.dist, 1.4); l = lay(); seg(l, x, y, np.sin(np.linspace(0, np.pi, 40)) ** .5, (255, 150, 70), 15 * z); im += cv2.GaussianBlur(cv2.resize(l, (W, H)), (0, 0), 20 * z).astype(f) * k * g
def scene(t):
    la, lo, dist, cy, tilt, head, ex, ca, drop, tall = flight(t); cam = G.Cam(la, lo, dist, cy, tilt, head, 36.); ca = float(np.clip(ca, 0, 1)); drop = 0. if drop < .0015 else float(drop); C = cloud(skyn(t), tall) if ca > .01 else None
    sl = ez(drop, .02, .09) * (1 - ez(t, T_SP - .4, T_SP + .3)); w_l = word("warm", T_LID)
    im, dep = G.earth(cam, wet=sl * ez(t, M['amazon'] + .2, M['amazon'] + 2.2), low=sl * ez(t, w_l + .1, w_l + 1.7), tm=t, ex=ex, cloud=C, amt=ca * ca, cut=CUT if drop else -99., drop=drop, cex=min(ex * .72, 12.), fine=stretch(drop), haze=.35 + .9 * ez(drop, 0, .1))
    glowline(im, cam, ex, ez(t, -.2, 0) * (1 - ez(t, M["city"] - .3, M["city"] + .5)) * (.8 + .2 * math.sin(t * 3)), .8)
    hum = win(t, T_SEA + .2, T_LID + .8, 1.0, 1.1); base = .34 * ca * (1 - ez(t, T_SP - .5, T_SP + .5) * .6); coastal(im, cam, t, max(hum, base), C[0] if C is not None and hum < .6 else None, np.interp(t, [T_SEA + .2, T_HUM + 2.6], [.12, 1.1]) if T_SEA + .2 < t < T_LID + 2 and hum > base else 9., ez(drop, .001, .02))
    # the slice
    a = sl; lidn = a * (1 - .55 * ez(t, T_AND, T_AND + 1.2)); T_FORM = word("cloud", M["cloud"])
    sinking(im, cam, t, ex, a * win(t, w_l - .3, T_AND + .4, .6, .8)); lid(im, cam, t, ex, a * ez(t, w_l + .2, w_l + 1.6), dep)
    T_AM = M["amazon"]; r = a * ez(t, T_AM - .3, T_AM + .7); moist(im, cam, t, ex, r * (1 - .75 * ez(t, word('rains', T_AM) - .8, word('rains', T_AM) + .1)), dep); rain(im, cam, t, ex, a * ez(t, word("rains", T_AM) - .9, word("rains", T_AM) + .2), dep, east=-66.5, size=1.2)
    k = ez(t, word("nothing", T_BO) - .1, word("nothing", T_BO) + .5) * (1 - ez(t, END - .5, END + .3))
    glowline(im, cam, ex, k)
    shade(im)
    # words on the picture
    h = 1 - ez(t, M["city"] - .1, M["city"] + .25); title(im, (("This desert touches", PAPER), ("the Pacific Ocean", GOLD)), h, 278, 106, 116)
    b = win(t, -1, M["hook_end"] + .5, .3, .5); far = 1 - ez(t, 1.5, 2.3); x, y, _ = cam.at(-24.5, -88); text(im, (x, y), "Pacific", 70, PAPER, b * far, "m", face="Gloock-Regular", sh=.6); x, y, _ = cam.at(-9.5, -54.5); text(im, (x, y), "South", 74, PAPER, far, face="Gloock-Regular", sh=.8); text(im, (x, y + 76), "America", 74, PAPER, far, face="Gloock-Regular", sh=.8)
    c = win(t, -1, M["city"] + .1, .3, .5); [tag(im, cam, -23.4, -69.6, "Atacama", c, "l", 48, -4, 76, GOLD, r_, up(1500, ex)) for r_ in (.1, 6)]
    T14 = word("fourteen"); n = ez(t, T14 - .5, T14 + .7); k = win(t, M["city"] + .15, M["trap"] - .05); title(im, ((f"{round(14 * n)} years", GOLD), ("without rain", PAPER)), k, 278, 128, 124); text(im, (W / 2, 492), "October 1903 to January 1918", 38, PAPER, k * ez(t, T14 + .3, T14 + .8)); [tag(im, cam, -18.478, -70.32, "Arica, Chile", win(t, M["city"] + .1, M["trap"] + .2), "r", 28, -4, 64, PAPER, r_, up(150, ex)) for r_ in (.1, 7)]
    title(im, (("The Atacama", GOLD), ("is caught in a trap", PAPER)), win(t, M["trap"], T_SEA - .05), 278, 108, 112)
    title(im, (("Side one:", PAPER), ("a cold sea", ICE)), win(t, T_SEA + .02, T_HUM + .1), 278, 112, 116); k = win(t, T_HUM + .15, T_LID - .05); title(im, (("The Humboldt", ICE), ("Current", ICE)), k, 278, 116, 116); q = win(t, word("humboldt") + .5, M["humboldt_end"] - .35); put(im, cam, -23.6, -78.6, 0, "6\u00b0C colder", 62, PAPER, q); x, y, _ = cam.at(-23.6, -78.6); [text(im, (x, y + 56), "than open ocean, same latitude", 38, PAPER, q, sh=1.) for _ in (0, 1)]
    e = ez(t, w_l + .6, w_l + 1.1) * a * (1 - ez(t, T_AND - .2, T_AND + .3)); [put(im, cam, CUT, -73.0, up(LIDH + 750, ex), "warm air: the lid", 48, (255, 214, 176), e) for _ in (0, 1)]; put(im, cam, CUT, -73.0, up(-1150, ex), "cold sea", 46, ICE, ez(t, T_LID + 1.0, T_LID + 1.5) * a * (1 - ez(t, T_AND - .2, T_AND + .3)))
    title(im, (("Trapped", PAPER), ("under a lid", COPPER)), win(t, T_LID + .5, M["cloud"] - .02), 278, 116, 116); title(im, (("Too low", PAPER), ("to rain", ICE)), win(t, M["cloud"], T_AND - .05), 278, 122, 118)
    title(im, (("Side two:", PAPER), ("a wall", GOLD)), win(t, T_AND + .02, T_AM - .02), 278, 116, 118); title(im, (("The rain falls", PAPER), ("on the far side", JADE)), win(t, T_AM + .05, T_SP - .05), 278, 108, 112)
    k = win(t, word("six") - .25, T_SP - .2) * a; put(im, cam, CUT, -68.4, up(7300, ex), "Andes, over 6 km", 48, GOLD, k); k = win(t, T_AND + .3, T_SP - .2) * a; put(im, cam, CUT, -69.0, up(300, ex), "Atacama", 50, PAPER, k, face="Gloock-Regular"); k = win(t, T_AM + .2, T_SP - .2) * a; put(im, cam, CUT, -64.4, up(-1300, ex), "Amazon side", 46, JADE, k)
    text(im, (W / 2, 1398), "Real ground, cut just south of Arica. Heights stretched. Air and cloud drawn.", 26, PAPER, .85 * a * win(t, T_LID + 1.0, T_SP - .1))
    title(im, (("One real day", PAPER), ("from space", GOLD)), win(t, T_SP + .1, T_BO - .02), 278, 112, 116); m = word("nothing", T_BO); title(im, (("Cloud. Desert. Cloud.", PAPER),), win(t, T_BO, END - .3) * 0, 278, 96)
    for wd, la_, lo_, s, col, sd in (("left", -19.5, -78.0, "Cloud", NAVY, 0), ("right", -18.9, -61.2, "Cloud", NAVY, 0), ("nothing", -23.0, -68.4, "Nothing", GOLD, 0)): tw = word(wd, T_BO); put(im, cam, la_, lo_, up(4000, ex), s, 78 if wd != "nothing" else 88, col, win(t, tw - .15, END - .3), face="Gloock-Regular", sh=1. if wd == "nothing" else 0.); wd == "nothing" and put(im, cam, la_, lo_, up(4000, ex), s, 88, col, win(t, tw - .15, END - .3), face="Gloock-Regular", sh=1.); return im
CRED = "Land: NASA. Cloud: NOAA GOES-19, 2 October 2025. Rain and sea: ERA5. Currents: NOAA, simplified."
def finish(im, t):
    im = np.clip(im, 0, None); hi = np.clip(im - 205, 0, None); im = im + cv2.GaussianBlur(hi, (0, 0), 8) * .28; im = 255 * (1 - np.exp(-im / 255 * 1.45)) / (1 - math.exp(-1.45)); n = np.random.default_rng(int(t * 30) % 7).normal(0, .9, (H, W, 1)); return np.clip(im + n, 0, 255).astype(np.uint8)
def frame(t): im = scene(t); caption(im, t); text(im, (W / 2, 1566), "warmsector.com", 31, PAPER, .92, sh=.8); text(im, (W / 2, 1610), CRED, 20, PAPER, .62, sh=.8); return finish(im, t)
def cover():
    cam = G.Cam(-21.2, -70.6, .62, 1150, 49, 0, 36.); C = cloud(skyn(1.), .62); im, d = G.earth(cam, ex=16, cloud=C, cex=11, haze=.35); coastal(im, cam, 4., .5, C[0]); shade(im); text(im, (W / 2, 372), "Right beside", 128, PAPER, 1., face="Gloock-Regular"); text(im, (W / 2, 506), "the ocean.", 128, PAPER, 1., face="Gloock-Regular"); text(im, (W / 2, 650), "Bone dry.", 150, GOLD, 1., face="Gloock-Regular"); x, y, _ = cam.at(-23.6, -69.4, up(2500, 22)); [text(im, (x + 40, y), "Atacama", 92, PAPER, 1., face="Gloock-Regular", sh=1.) for _ in (0, 1, 2)]; text(im, (W / 2, 1560), "warmsector.com", 44, PAPER, .95); return finish(im, 0)
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills":
        L = [cv2.resize(frame(float(s)), (540, 960), interpolation=cv2.INTER_AREA) for s in sys.argv[3:]]; n = 5; L += [L[0] * 0] * (-len(L) % n if len(L) > n else 0); cv2.imwrite(sys.argv[2], np.vstack([np.hstack(L[i:i + n]) for i in range(0, len(L), n)])[..., ::-1], [1, 90])
    if k == "--one": cv2.imwrite(sys.argv[2], frame(float(sys.argv[3]))[..., ::-1], [1, 94])
    if k == "--cover": cv2.imwrite(sys.argv[2], cover()[..., ::-1], [1, 94])
    if k == "--part":
        import imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n; p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", o], stdin=subprocess.PIPE)
        for j in range(a, b): p.stdin.write(frame(j / FPS).tobytes())
        p.stdin.close(); assert p.wait() == 0; print("part", i, a, b)
    if k == "--draft":                                        # half size, ten frames a second, to judge the movement
        import imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = round(END * 10); a, b = N * i // n, N * (i + 1) // n; p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "540x960", "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", o], stdin=subprocess.PIPE)
        for j in range(a, b): p.stdin.write(cv2.resize(frame(j / 10), (540, 960), interpolation=cv2.INTER_AREA).tobytes())
        p.stdin.close(); assert p.wait() == 0
