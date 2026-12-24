"""film.py: Sahara dust to the Amazon. py film.py --stills OUT.jpg t t .. | --part i n OUT.mp4 | --cover OUT.jpg
Dust: NOAA GEFS-Aerosols (NASA GOCART dust) every 3 h, 8 Feb to 11 Mar 2021. Threads: ERA5 wind paths. Ground: NASA. Clock: hours since 8 Feb 2021."""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
cv2.setNumThreads(int(os.environ.get("CVT", 4))); HERE = os.path.dirname(os.path.abspath(__file__)); W, H, FPS = 1080, 1920, 30; f = np.float32; SS = float(os.environ.get("SS", 1.5)); A = lambda *v: np.array(v, f)
M = json.load(open(f"{HERE}/data/marks.json")); CAP = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); END = M["close"] - .55
PAPER, STONE, CHAMP, COPPER, LEAF, WATER = (249, 244, 234), (205, 200, 192), (250, 220, 168), (232, 158, 104), (176, 222, 158), (156, 206, 226)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def win(t, a, b, i=.35, o=.35): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
def vec(la, lo, up=0.): a, b = np.radians(la), np.radians(lo); return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1) * (1 + np.asarray(up))[..., None]
class Cam:
    """Looks at a place from dist earth radii away, tipped back by tilt degrees, with the place at height cy on screen."""
    def __init__(s, lat, lon, dist, cy, tilt=0., fov=38.):
        u = vec(lat, lon); e = np.cross([0, 0, 1.], u); e /= np.linalg.norm(e); n = np.cross(u, e); q = math.radians(tilt); s.F = -u * math.cos(q) + n * math.sin(q); s.R = e; s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy; s.dist = dist; s.ppd = s.f / dist * math.pi / 180; s.lat, s.lon = lat, lon
    def project(s, p):
        q = p - s.c; z = q @ s.F; zz = np.maximum(z, 1e-4); return W / 2 + s.f * (q @ s.R) / zz, s.cy - s.f * (q @ s.U) / zz, (((s.c - p) * p).sum(-1) > .015) & (z > 1e-3)
    def at(s, la, lo): x, y, v = s.project(vec(la, lo)[None]); return float(x[0]), float(y[0]), bool(v[0])
# ---------------------------------------------------------------- ground
WB, AB, BB, LB = (-130, 90, -80, 80, 20), (-76, -44, -14, 8, 90), (7, 25, 8, 23, 200), (6, 26, 7, 23, 60)          # lon0, lon1, lat0, lat1, pixels a degree
def rd(n): return cv2.imread(f"{HERE}/data/{n}")[..., ::-1].astype(f)
def rgb(c): return A(*c)
@lru_cache(None)
def ground():
    w = rd("world.jpg"); z = np.load(f"{HERE}/data/relief.npz")["h"].astype(f); h = cv2.resize(z, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_CUBIC); land = cv2.GaussianBlur((h > 0).astype(f), (0, 0), .8)[..., None]
    gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(h, cv2.CV_32F, 0, 1) / 8; sh = np.tanh((gx * -.6 + gy * -.55) / 170)[..., None]
    def grade(p):                                            # the desert as dim bronze, the forest as deep green, both under a night-dark sky
        l = p.mean(-1, keepdims=True); g = np.clip((p[..., 1:2] - p[..., 0:1]) / 16 + .15, 0, 1); a = l / 255; return (l + (p - l) * .8) * (1 - g) * A(.42, .335, .275) * (.55 + a) + g * (A(5, 15, 11) + l * A(.24, .50, .30) * .95)
    d = np.clip(-h / 5200, 0, 1)[..., None]; sea = A(15, 24, 36) * (1 - d) + A(6, 9, 16) * d; sea = sea * (1 + .5 * sh); G = grade(w) * (1 + .55 * sh); b = cv2.GaussianBlur(land[..., 0], (0, 0), 1.6)[..., None]; coast = np.clip(b - .08, 0, 1) * (1 - land) * 2 + np.clip(1 - b, 0, 1) * land * .9
    G = np.clip(G * land + sea * (1 - land) + coast * A(92, 82, 70) * .62, 0, 255); az = rd("amazon.jpg"); L = cv2.resize(land[..., 0][round((80 - 8) * 20):round((80 + 14) * 20), round((130 - 76) * 20):round((130 - 44) * 20)], (az.shape[1], az.shape[0]), interpolation=cv2.INTER_CUBIC)[..., None]
    e = az.mean(-1); e = np.tanh((e - cv2.GaussianBlur(e, (0, 0), 14)) / 26)[..., None]; wet = np.clip((az[..., 2:3] - az[..., 1:2] * .62) / 14, 0, 1) * (az.mean(-1, keepdims=True) < 34)
    ag = grade(az) * (1 + .75 * e) * L + A(9, 14, 22) * (1 - L); ag = ag * (1 - wet * L * .5) + A(22, 40, 48) * wet * L * .5
    p = rd("bodele.jpg"); l = p.mean(-1, keepdims=True); hz = cv2.GaussianBlur(p, (0, 0), 60); det = p - hz; x = np.clip((hz * .9 + det * 1.45) / 255, 0, 1); l0 = cv2.GaussianBlur(p.mean(-1), (0, 0), 3)[..., None] / 255; sat = (p.max(-1, keepdims=True) - p.min(-1, keepdims=True)) / 255; pl = S(l0, .70, .86) * (1 - S(sat, .10, .26)); x = x ** 1.75 * (.86 + .62 * pl); l = x.mean(-1, keepdims=True); bg = np.clip(l + (x - l) * .92, 0, 1) * A(238, 206, 176) * .92
    return [np.clip(a, 0, 255).astype(np.uint8) for a in (G, ag, bg)] + [cv2.resize(np.clip(G, 0, 255).astype(np.uint8), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)]
def pic(a, la, lo, B, k=1., interp=cv2.INTER_LINEAR, border=cv2.BORDER_REPLICATE): q = B[4] * k; return cv2.remap(a, ((lo - B[0]) * q - .5).astype(f), ((B[3] - la) * q - .5).astype(f), interp, borderMode=border).astype(f)
def edge(la, lo, B, w): return (S(lo, B[0], B[0] + w) * S(-lo, -B[1], -B[1] + w) * S(la, B[2], B[2] + w) * S(-la, -B[3], -B[3] + w)).astype(f)[..., None]
# ---------------------------------------------------------------- dust
@lru_cache(None)
def dust(): return np.load(f"{HERE}/data/dust.npz")["a"]
UP = 3
@lru_cache(6)
def raw(i): return cv2.resize(cv2.GaussianBlur(dust()[i].astype(f) / 5000, (0, 0), .55), None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
@lru_cache(4)
def move(i):
    n = lambda a: (np.tanh(np.maximum(a, 0) ** .5 * 1.1) * 255).astype(np.uint8); o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); a, b = (cv2.resize(n(raw(j)), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for j in (i, i + 1)); fl = o.calc(a, b, None); return cv2.resize(cv2.GaussianBlur(fl, (0, 0), 3), (raw(i).shape[1], raw(i).shape[0])) * 2
def field(h):
    """dust between two 3-hour steps: each step carried along its own movement, not cross-faded"""
    k = min(max(h / 3, 0), len(dust()) - 1.001); i = int(k); q = k - i; a, b, m = raw(i), raw(i + 1), move(i); Y, X = np.mgrid[:a.shape[0], :a.shape[1]].astype(f); g = lambda s, z: cv2.remap(s, X - m[..., 0] * z, Y - m[..., 1] * z, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.maximum(g(a, q) * (1 - q) + g(b, q - 1) * q, 0)
RAMP = np.array([(0, 74, 34, 24), (.18, 122, 60, 38), (.38, 184, 98, 58), (.58, 226, 146, 90), (.78, 247, 200, 140), (1, 255, 238, 206)], f)
def silk(h, gain):
    """the dust as (colour, cover) on its own map, lit from the north-west so its folds show"""
    d = field(h); v = (1 - np.exp(-np.maximum(d - .008, 0) * 1.5 * gain)) ** .78; s = cv2.GaussianBlur(v, (0, 0), 1.6); gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(s, cv2.CV_32F, 0, 1) / 8; lit = np.tanh((gx + gy) * 26); fine = v - cv2.GaussianBlur(v, (0, 0), 7)
    t = np.clip(v * .92 + .17 * lit * v + fine * 1.2, 0, 1); c = np.stack([np.interp(t, RAMP[:, 0], RAMP[:, j]) for j in (1, 2, 3)], -1).astype(f); a = np.clip(v * 1.12 + fine * .7, 0, .93); Y, X = np.mgrid[:a.shape[0], :a.shape[1]]; n = 18.; a = a * (S(X, 0, n * 3) * S(Y, 0, n * 3) * S(a.shape[0] - Y, 0, n * 3) * S(a.shape[1] - X, 0, n * 5)).astype(f)
    return np.dstack([c * a[..., None], a]).astype(f)
@lru_cache(None)
def stars(): r = np.random.default_rng(3); v = r.normal(size=(5200, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(5200) ** 5
VB = (8, 21, 8.5, 19.5, 200)
@lru_cache(None)
def lakebed(): z = np.load(f"{HERE}/data/lakebed.npz"); return z["h"].astype(f) / 10, z["d"].astype(f) / 100
@lru_cache(None)
def noises():
    r = np.random.default_rng(11); o = []
    for sx, sy in ((2.2, 2.2), (7., 1.7), (26., 26.)): n = cv2.GaussianBlur(np.tile(r.normal(size=(512, 512)).astype(f), (3, 3)), (0, 0), sigmaX=sx, sigmaY=sy)[512:1024, 512:1024]; o.append(n / n.std())
    return o
def nz(i, x, y): return cv2.remap(noises()[i], (x % 512).astype(f), (y % 512).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
@lru_cache(None)
def calm():
    """the satellite picture with that day's white dust plume taken out, for the time when it was all under water or green"""
    b = ground()[2].astype(f); s = cv2.resize(b, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); l = s.mean(-1); sat = (s.max(-1) - s.min(-1)) / np.maximum(l, 1); m = cv2.GaussianBlur((S(l, 80, 116) * (1 - S(sat, .46, .66))).astype(f), (0, 0), 9); m = np.clip(m * 2.8, 0, 1); k = (1 - m)[..., None] + 1e-3; far = cv2.GaussianBlur(s * k, (0, 0), 38) / cv2.GaussianBlur(k, (0, 0), 38)[..., None]
    up = lambda x: cv2.resize(x, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR); det = b - cv2.GaussianBlur(b, (0, 0), 9); m = up(m)[..., None]; return np.clip(b * (1 - m) + (up(far) + det * .6) * m, 0, 255).astype(np.uint8)
def water(q, la, lo, lake):
    """the old lake as it might look from orbit: the real basin filled to a level, light sinking into it with depth, silt in the shallows, wind on the surface, green shores; and the shorelines it leaves as it dries"""
    lv, a, t, grn, dry = lake; hb, ds = lakebed(); hh = pic(hb, la, lo, VB); dist = pic(ds, la, lo, VB, .25); ins = edge(la, lo, VB, .8)[..., 0]; gx, gy = np.gradient(hh, axis=1), np.gradient(hh, axis=0); gr = np.sqrt(gx * gx + gy * gy) + .02; dep = lv - hh; px = dep / np.maximum(gr, .25); wet = np.clip(px + .5, 0, 1) * a * ins; x, y = lo * 30, la * 30
    q = q + (pic(calm(), la, lo, BB) - q) * np.clip(grn * 1.6, 0, 1); lum = q.mean(-1, keepdims=True)
    v = np.exp(-dist / .42) * .95 + .55 * S(-la, -15.6, -12.5) + .16; v = np.clip(v * (1 + .30 * nz(2, x * 2, y * 2) + .16 * nz(0, x * 1.6, y * 1.6)), 0, 1)[..., None] * grn * ins[..., None]; relief = np.clip(1 + .10 * (-gx - gy), .7, 1.3)[..., None]
    q = q * (1 - v * .86) + (lum * A(.36, .60, .30) + A(3, 13, 5)) * relief * v * .86
    if dry > .01:                                             # bare lakebed: dark wet mud at the edge, then pale rings where the water stood
        bare = (np.clip(.5 - px, 0, 1) * S(326 - hh, 0, 6) * dry * ins)[..., None]; mud = np.exp(np.minimum(dep, 0) / 7)[..., None]; hn = hh + 2.6 * nz(2, x * 2, y * 2) + .8 * nz(0, x * 2, y * 2); r = (hn % 24 - 12) / np.maximum(gr * 2.4, 2.6); ring = (np.exp(-r * r) * np.clip(.55 + .5 * nz(2, x * 1.4 + 90, y * 1.4), 0, 1.2))[..., None]
        q = q * (1 - bare * .30 * mud) + bare * (ring * .17 * A(220, 192, 154) + (1 - mud) * A(30, 23, 16) * np.clip(.8 + .3 * nz(2, x * 3, y * 3), .2, 1.5)[..., None])
    dd = np.maximum(dep, 0)[..., None]; warp = 9 * nz(2, x * 1.3, y * 1.3); silt = nz(2, x * 3.2 + warp + t * 1.1, y * 3.2 - warp * .7 - t * .6); dk = S(dd, 2, 62); d2 = S(dd, 50, 150); col = (A(19, 62, 64) * (1 - dk) + A(7, 32, 46) * dk) * (1 - d2) + A(3, 15, 29) * d2
    col = col * (1 + .17 * silt[..., None]) + A(50, 58, 36) * (np.exp(-dd / 8) * np.clip(.45 + .5 * silt[..., None], 0, 1.4)) + A(20, 30, 22) * (np.clip(silt[..., None] - .5, 0, 1.6) * np.exp(-dd / 30)); see = np.exp(-dd / A(2.2, 6.5, 5.)); w = q * .72 * see + col * (1 - see)
    c, s_ = math.cos(.62), math.sin(.62); u, k = x * c + y * s_, -x * s_ + y * c; rip = .55 * nz(1, u * 5 - t * 5, k * 5) + .45 * nz(0, u * 6.4 - t * 8, k * 6.4 + t * 2.1); w = w * (1 + .075 * rip[..., None])
    gl = np.exp(-(((lo - 14.9 - .10 * (t % 28 - 14)) * .8 + (la - 14.6) * .45) / .85) ** 2) * S(dd[..., 0], 0, 10); w = w + (gl * (.42 + .30 * np.clip(.5 + .42 * rip, 0, 1.8) ** 2))[..., None] * A(196, 160, 112) * .40
    rim = np.exp(-((px + 1.5) / 1.5) ** 2) * a * ins; q = q + rim[..., None] * A(206, 180, 140) * .26 * (1 - .4 * dry); return q * (1 - wet[..., None]) + w * wet[..., None]
def earth(cam, h, gain=1., dusty=1., photo=0., lake=None, green=0.):
    G, AG, BG, G2 = ground(); ss = SS; w, hh = int(W * ss), int(H * ss); X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / ss / cam.f, (cam.cy - (np.arange(hh) + .5) / ss) / cam.f); d = cam.F + X[..., None] * cam.R + Y[..., None] * cam.U; d /= np.sqrt((d * d).sum(-1))[..., None]; b = d @ cam.c; cc = cam.c @ cam.c; di = b * b - (cc - 1); p = cam.c + (-b - np.sqrt(np.maximum(di, 0)))[..., None] * d; per = np.sqrt(np.maximum(cc - b * b, 1e-9)); limb = np.where(b < 0, per - 1, .5).astype(f); vis = np.abs((p * d).sum(-1)).astype(f)
    la, lo = np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1))), np.degrees(np.arctan2(p[..., 1], p[..., 0])); yy = np.linspace(0, 1, hh, dtype=f)[:, None, None]
    sky = np.zeros((hh, w, 3), f) + A(7, 8, 13) * (1 - yy) + A(13, 11, 13) * yy; v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * ss, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < hh - 2); st = np.zeros((hh, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 640 + 30; sky += cv2.GaussianBlur(st, (0, 0), .75 * ss)[..., None] * A(1, .96, .9)
    L0 = np.maximum(limb, 0); sky += np.exp(-L0 / .008)[..., None] * A(214, 150, 104) * .62 + np.exp(-L0 / .045)[..., None] * A(96, 62, 48) * .62
    far = cam.ppd * ss < 13; g = pic(G2 if far else G, la, lo, WB, .5 if far else 1)
    if cam.ppd > 16: e = edge(la, lo, AB, 3.) * float(S(cam.ppd, 16, 26)); g = g * (1 - e) + pic(AG, la, lo, AB) * e if e.max() > 0 else g
    if photo > .001:
        cut = S(lo - (8.4 + (23 - la) * .22), 0, 2.2); e = edge(la, lo, BB, 3.6) * cut.astype(f)[..., None] * photo; q = pic(BG, la, lo, BB)
        if lake is not None: q = water(q, la, lo, lake)
        g = g * (1 - e) + q * e
    if green > .001: n = la * 0 + np.exp(-(((la + 3) / 9) ** 2 + ((lo + 62) / 12) ** 2)); g = g * (1 + .30 * green * n[..., None].astype(f))
    if dusty > .001:
        D = silk(h, gain); q = 4 * UP; mx, my = ((lo + 95) * q + UP / 2 - .5).astype(f), ((45 - la) * q + UP / 2 - .5).astype(f); a = cv2.remap(D, mx, my, cv2.INTER_CUBIC if cam.ppd * ss > q * 1.4 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT); sd = cv2.remap(D[..., 3], mx - 5, my - 5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]; g = g * (1 - .34 * sd * dusty); g = g * (1 - np.clip(a[..., 3:], 0, 1) * dusty) + np.maximum(a[..., :3], 0) * dusty
    g *= (.60 + .40 * S(vis, .05, .75))[..., None]; am = (1 - np.exp(-.035 / np.maximum(vis, .04)))[..., None]; g = g * (1 - am * .7) + A(150, 104, 76) * am * .62; aa = np.clip((1 - per) * cam.f * ss / math.sqrt(cc - 1) + .5, 0, 1).astype(f)[..., None] * (b < 0)[..., None]; out = g * aa + sky * (1 - aa)
    return cv2.resize(out.astype(f), (W, H), interpolation=cv2.INTER_AREA)
# ---------------------------------------------------------------- threads: air leaving the lakebed (bright) and the wider Sahara (dim)
@lru_cache(None)
def threads():
    z = np.load(f"{HERE}/data/threads.npz"); la, lo, p = (np.nan_to_num(z[k].astype(f), posinf=0, neginf=0) for k in ("la", "lo", "p")); s = z["src"]; k = np.random.default_rng(5).random(len(s)) < np.array([.46, .62, .34])[s]; return la[:, k], lo[:, k], p[:, k], z["t"][k], z["hit"].astype(f)[k], s[k]
STEP, NT = 2.5, 22
def tr(k, i):
    la, lo, p = threads()[:3]; k = np.clip(k, 0, la.shape[0] - 1.001); j = k.astype(int); q = (k - j).astype(f); n = la.shape[0] - 1
    def c(a): p0, p1, p2, p3 = a[np.maximum(j - 1, 0), i], a[j, i], a[j + 1, i], a[np.minimum(j + 2, n), i]; return .5 * (2 * p1 + (p2 - p0) * q + (2 * p0 - 5 * p1 + 4 * p2 - p3) * q * q + (3 * p1 - p0 - 3 * p2 + p3) * q ** 3)
    return c(la), c(lo), c(p)
def silkthreads(im, cam, h, a, who=(0, 1, 2), wide=1., young=0.):
    if a <= .01: return
    la, lo, p, t0, hit, src = threads(); age = h - t0; fin = np.where(hit >= 0, hit + 66., 330.); i = np.where((age > .5) & (age < fin + 40) & np.isin(src, who))[0]
    if young > .5: i = i[(age[i] < 60) & (i % 3 == 0)]
    if not len(i): return
    ag, fi = age[i], fin[i]; q = 2; l1, l2 = np.zeros((H * q, W * q), np.uint8), np.zeros((H * q, W * q), np.uint8); P = []
    for n in range(NT + 1):
        k = np.clip(np.minimum(ag, fi) - n * STEP, 0, None) / 3; A_, O_, p_ = tr(k, i); P.append((*cam.project(vec(A_, O_, np.clip(1000 - p_, 0, 500) / 1000 * .022)), O_))
    lifeo = np.clip((fi + 30 - ag) / 50, 0, 1) * np.clip(ag / 8, 0, 1) * (np.clip((60 - ag) / 24, 0, 1) if young > .5 else 1); br = np.where(src[i] == 1, .42, np.where(hit[i] >= 0, 1., .62))
    for n in range(NT, 0, -1):
        x0, y0, v0, o0 = P[n]; x1, y1, v1, o1 = P[n - 1]; b = (1 - n / (NT + 1)) ** 1.5 * lifeo * br; ok = v0 & v1 & (b > .02) & (np.abs(o0 - o1) < 20) & (x1 > -80) & (x1 < W + 80) & (y1 > -80) & (y1 < H + 80) & (np.hypot(x1 - x0, y1 - y0) > .02) & (np.hypot(x1 - x0, y1 - y0) < 400); lv = np.ceil(b * 14).astype(int); sg = np.round(np.stack([np.stack([x0, y0], 1), np.stack([x1, y1], 1)], 1) * q * 16).astype(np.int32)
        for s, L in ((1, l2), (0, l1)):
            for c in np.unique(lv[ok]):
                m = ok & (lv == c) & ((src[i] == 1) == bool(s))
                if m.any(): cv2.polylines(L, list(sg[m]), False, int(min(c / 14, 1) * 255), 1 if s else int(round(2 * wide)), cv2.LINE_AA, 4)
    l1, l2 = (cv2.resize(l, (W, H), interpolation=cv2.INTER_AREA).astype(f) / 255 for l in (l1, l2)); g1, g3 = cv2.GaussianBlur(l1, (0, 0), 5), cv2.GaussianBlur(l1, (0, 0), 16); k = 1 / (1 + 3.4 * g3); hot = np.clip(l1 * 1.15 - .25, 0, 1)[..., None]; L = (l1 ** .9 * k)[..., None] * (A(236, 164, 104) * (1 - hot) + A(255, 226, 176) * hot) * .86 + (g1 * k)[..., None] * A(214, 122, 66) * .42 + (l2 / (1 + 2 * cv2.GaussianBlur(l2, (0, 0), 16)))[..., None] * A(206, 128, 84) * .48; im *= 1 - np.clip(l1 * k * .5, 0, .5)[..., None] * a; im += L * a
def motes(im, cam, h, a):
    """where a thread from the lakebed came down over the basin, a small warm light settles into the green"""
    if a <= .01: return
    la, lo, p, t0, hit, src = threads(); i = np.where((hit >= 0) & (src != 1) & (h - t0 > hit + 20))[0]
    if not len(i): return
    ag = h - t0[i] - hit[i] - 20; s = np.minimum(hit[i] + 20 + (i * 37 % 46), hit[i] + 66) / 3; A_, O_, _ = tr(s, i); x, y, v = cam.project(vec(A_, O_)); L = np.zeros((H, W), f); ok = v & (x > 3) & (x < W - 4) & (y > 3) & (y < H - 4); b = np.clip(ag / 20, 0, 1) * (.35 + .65 * np.exp(-ag / 90))
    for X_, Y_, B_ in zip(x[ok], y[ok], b[ok]): ix, iy = int(X_), int(Y_); fx, fy = X_ - ix, Y_ - iy; L[iy, ix] += B_ * (1 - fx) * (1 - fy); L[iy, ix + 1] += B_ * fx * (1 - fy); L[iy + 1, ix] += B_ * (1 - fx) * fy; L[iy + 1, ix + 1] += B_ * fx * fy
    c = cv2.GaussianBlur(L, (0, 0), 1.7); g = cv2.GaussianBlur(L, (0, 0), 11); im += (np.minimum(c * 12, 1.1)[..., None] * A(255, 226, 160) + np.minimum(g * 150, 1)[..., None] * A(110, 150, 70) * .5) * a
# ---------------------------------------------------------------- words
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
@lru_cache(256)
def glyph(s, face, size, col, sh):
    ft = font(face, size); runs = [(x, k % 2) for k, x in enumerate(s.split("*")) if x]; tw = sum(ft.getlength(x) for x, _ in runs); w, h = int(tw) + 160, int(size * 1.6) + 110; m = Image.new("L", (w, h), 0); c = Image.new("RGB", (w, h), tuple(col)); d, e = ImageDraw.Draw(m), ImageDraw.Draw(c); x = 80.
    for r, hi in runs:
        d.text((x, h / 2), r, font=ft, fill=255, anchor="lm")
        if hi: e.rectangle([x - 3, 0, x + ft.getlength(r) + 1, h], fill=CHAMP)
        x += ft.getlength(r)
    m = np.asarray(m).astype(f) / 255; s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 3) * 1.6 + cv2.GaussianBlur(m, (0, 0), 16) * 1.7, 0, 1) * sh; return m, s1, np.asarray(c).astype(f), tw
def text(im, xy, s, size, col=PAPER, a=1., anchor="m", face="Inter-Bold", sh=.86):
    if a <= .01: return
    m, s1, c, tw = glyph(s, face, size, tuple(col), sh); h, w = m.shape; x = xy[0] - {"m": w / 2, "l": 80, "r": 80 + tw}[anchor]; y = xy[1] - h / 2; ix, iy = math.floor(x), math.floor(y); fx, fy = x - ix, y - iy
    if fx > .02 or fy > .02: T = np.float32([[1, 0, fx], [0, 1, fy]]); m, s1 = cv2.warpAffine(m, T, (w, h)), cv2.warpAffine(s1, T, (w, h))
    x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; k = s1[q][..., None] * a; r *= 1 - k; r += k * A(9, 7, 8); k = m[q][..., None] * a; r *= 1 - k; r += k * c[q]
def pin(im, cam, la, lo, s, sub, a, dx=0, dy=-62, size=40, anchor="m", col=PAPER):
    x, y, v = cam.at(la, lo)
    if not v or a <= .01: return
    Yy, Xx = np.ogrid[:H, :W]; r = np.hypot(Xx - x, Yy - y)[..., None]; k = np.clip(7.5 - r, 0, 1) * a; im *= 1 - k; im += k * A(255, 248, 232); im += (np.exp(-((r - 17) / 1.3) ** 2) * .9 + np.exp(-(r / 20) ** 2) * .35) * A(255, 214, 158) * a; text(im, (x + dx, y + dy), s, size, col, a, anchor)
    if sub: text(im, (x + dx, y + dy + size * 1.08), sub, 28, STONE, a, anchor, "Inter-Bold")
# ---------------------------------------------------------------- the camera and the clock
m = lambda k: M[k]
KEYS = [(-1., 8.5, -23.5, 2.06, 1100, 0), (0., 8.7, -23, 2.03, 1100, 0), (m("hook_end") - .5, 10.2, -14, 1.76, 1075, 6), (m("chad") + 2.3, 16.0, 15.6, .36, 980, 20), (m("chad_end") + .1, 16.4, 15.9, .25, 960, 26), (m("lake") + 1.6, 14.7, 16.0, .39, 930, 4), (m("lake_end") - .2, 15.1, 15.5, .36, 930, 10),
        (m("cross") + 1.7, 14, 6, .80, 1000, 24), (m("cross") + (m("cross_end") - m("cross")) * .55, 9.5, -26, .98, 1010, 28), (m("cross_end") - .2, 3.4, -50, .80, 1000, 26), (m("why") + 1.5, .2, -56, .60, 990, 26), (m("rain") + 4, -.6, -58.5, .47, 960, 32), (m("rain_end") + .8, -1.2, -61.5, .36, 950, 38)]
KEY2 = [(m("algae") - 1., 14.7, 16.6, .56, 930, 0), (m("algae") + .2, 14.8, 16.5, .53, 930, 2), (m("algae_end") - .6, 16.1, 16.4, .30, 950, 16), (m("spot") + 1.8, 15.4, 14, .42, 970, 18), (m("spot") + 5.4, 10, -14, 1.7, 1060, 6), (m("spot_end") + .3, 8.6, -22, 1.98, 1085, 0), (m("close") + 2, 8.2, -24.5, 2.08, 1085, 0)]
CUT = m("algae") - .35
def smooth(K, t):
    """monotone cubic through the keys, in log distance: no overshoot, no stops"""
    T = np.array([k[0] for k in K]); V = np.array([[k[1], k[2], math.log(k[3]), k[4], k[5]] for k in K], float); t = min(max(t, T[0]), T[-1]); d = np.diff(V, axis=0) / np.diff(T)[:, None]; g = np.zeros_like(V); g[0], g[-1] = d[0] * 0, d[-1] * 0
    for n in range(1, len(T) - 1): a, b = d[n - 1], d[n]; w1, w2 = 2 * (T[n + 1] - T[n]) + T[n] - T[n - 1], T[n + 1] - T[n] + 2 * (T[n] - T[n - 1]); g[n] = np.where(a * b > 0, (w1 + w2) / (w1 / np.where(a == 0, 1, a) + w2 / np.where(b == 0, 1, b)), 0)
    n = min(int(np.searchsorted(T, t, "right")) - 1, len(T) - 2); s = T[n + 1] - T[n]; u = (t - T[n]) / s; return V[n] * (1 + 2 * u) * (1 - u) ** 2 + V[n + 1] * u * u * (3 - 2 * u) + g[n] * s * u * (1 - u) ** 2 - g[n + 1] * s * u * u * (1 - u)
def cam_at(t, K=None):
    K = K or (KEYS if t < CUT else KEY2); v = sum(smooth(K, t + o) * w for o, w in ((-.36, .12), (-.18, .22), (0, .32), (.18, .22), (.36, .12))); return Cam(v[0], v[1], math.exp(v[2]), v[3], v[4])
def clock(t):
    a, b, c = m("chad") + 1.5, m("cross") + .3, m("cross_end")
    if t < a: return 575 + 23 * t
    if t < b: return 252 + 1.6 * (t - b)                     # the days round the photograph: 18 February 2021
    if t < c: return 252 + (540 - 252) * (t - b) / (c - b)
    if t < CUT: return 540 + (738 - 540) * (t - c) / (CUT - c)
    k = m("spot") + .6; return 252 + 2 * (t - k) if t < k else 380 + (742 - 380) * min((t - k) / (END + .9 - k), 1)
def world(t, K=None):
    c = cam_at(t, K); h = clock(t); on = 1 - win(t, m("chad") + .5, m("cross") + 1.5, 1.1, 1.8) if t < CUT else ez(t, m("spot") + .5, m("spot") + 2.2); ph = float(1 - S(c.dist, .55, .95)) * float(S(c.lon, -2, 8)); lk = None
    if t < CUT: u = win(t, m("lake") + .1, m("dry") + 2.7, 1.0, .3); dr = ez(t, m("dry") - .2, m("dry") + 2.4); lk = (158 + 167 * ez(t, m("lake") + .05, m("lake") + 2.0) - 168 * dr, u, t, ez(t, m("lake") + .1, m("lake") + 1.7) * (1 - ez(t, m("dry") + .1, m("dry") + 2.5)), ez(t, m("dry"), m("dry") + .7)) if u > .001 else None
    else: u = 1 - ez(t, m("algae_end") - .4, m("algae_end") + .5); dr = ez(t, m("algae") + 2.9, m("algae_end") + .2); lk = (325 - 165 * dr, u, t, 1 - ez(t, m("algae") + 3.1, m("algae_end") + .3), ez(t, m("algae") + 3.1, m("algae") + 3.8)) if u > .001 else None
    az = float(S(-c.lon, 34, 54)) * float(1 - S(c.dist, .9, 1.3)); im = earth(c, h, (.62 + .38 * float(S(c.dist, .75, 1.7))) * (1 + 2.6 * az), on * (1 - .12 * az), ph, lk, az)
    dry = 0 if lk is None else lk[1] * float(S(lk[0], 166, 200)); silkthreads(im, c, h, (1 - .22 * float(S(c.dist, 1., 1.8))) * (1 - dry), (0, 1, 2) if on > .5 else (0, 2), 1.0, 1. if t < m('cross') + .3 and t > m('chad') + 1.5 or CUT <= t < m('spot') + .6 else 0.); motes(im, c, h, az); return im, c
def frame(t):
    x = ez(t, CUT - .45, CUT + .45); g = ("K1", "K2")
    if 0 < x < 1:                                             # from the forest back to the lake: one soft dissolve
        im, c = world(min(t, CUT - 1e-3), KEYS); im2, c2 = world(max(t, CUT), KEY2); im = im * (1 - x) + im2 * x; c = c2 if x > .5 else c
    else: im, c = world(t)
    y = np.arange(H, dtype=f)[:, None, None]; im *= 1 - .50 * np.clip((520 - y) / 520, 0, 1) ** 1.2 - .42 * np.clip((y - 1360) / 560, 0, 1); bl = np.clip(im - 205, 0, None); im += cv2.GaussianBlur(bl, (0, 0), 14) * .5
    n = np.random.default_rng(int(t * 1000)).normal(0, 1.5, (H, W, 1)).astype(f); im = 255 * (1 - np.exp(-np.maximum(im, 0) / 255 * 1.42)) ** 1.10 / (1 - math.exp(-1.42)) ** 1.10 + n
    # titles
    a = 1 - ez(t, m("hook_end") - .1, m("hook_end") + .4)
    for j, l in enumerate(("The world's biggest", "rainforest runs on *dust*", "blown across an entire ocean")): text(im, (540, 330 + 90 * j), l, 68, a=a, face="Gloock-Regular")
    if a > .01:
        for la, lo, s in ((21, 6, "Sahara"), (-6, -58, "Amazon")): x1, y1, v = c.at(la, lo); text(im, (min(max(x1, 128), 940), y1), s, 46, PAPER, a * v * (1 - ez(t, m("hook_end") - .9, m("hook_end") - .3)), face="Gloock-Regular")
    b = win(t, m("bodele") - .1, m("lake") + .3); pin(im, c, 16.9, 18.3, "Bodélé Depression", "Chad, central Africa", b, 0, -110, 46)
    text(im, (540, 330), "The dustiest place on Earth", 66, a=win(t, m("dustiest") - .1, m("lake") + .1), face="Gloock-Regular"); text(im, (540, 1392), "NASA satellite picture, 18 February 2021", 28, STONE, win(t, m("chad") + 2.2, m("lake") + .1))
    b = win(t, m("lake") + .6, m("dry") + 1.5); text(im, (540, 330), "Lake Mega-Chad", 80, a=b, face="Gloock-Regular"); text(im, (540, 404), "about 6,000 years ago", 36, WATER, b)
    b = win(t, m("dry") + 1.8, m("cross") + .5); text(im, (540, 330), "Today", 80, a=b, face="Gloock-Regular")
    b = win(t, m("cross") + 1.0, m("why") + .2); d = max(0, int((clock(t) - 252) / 24)) + 1; text(im, (540, 326), f"Day {min(d, 13)}", 96, a=b, face="Gloock-Regular"); text(im, (540, 404), "after leaving the lakebed", 34, STONE, b)
    b = win(t, m("cross") + 2.2, m("cross_end") - .6); x1, y1, v = c.at(-1, -27); text(im, (x1, y1), "Atlantic Ocean", 44, (170, 184, 200), b * v * .9 * ez(x1, 170, 270) * (1 - ez(x1, 660, 790)), face="Gloock-Regular")
    b = win(t, m("cross_end") - 1.3, m("why") + 1.6); x1, y1, v = c.at(-5, -60); text(im, (max(x1, 236), y1 + 40), "The Amazon", 60, LEAF, b * v, face="Gloock-Regular")
    b = win(t, m("same") - .1, m("rain_end") + .5); text(im, (540, 322), "22,000 tonnes", 104, a=b, face="Gloock-Regular"); text(im, (540, 404), "of phosphorus a year, carried in Saharan dust", 34, STONE, b); text(im, (540, 452), "about what the rain washes away", 34, LEAF, b * ez(t, m("same") + .8, m("same") + 1.4))
    b = win(t, m("algae") + .5, m("algae_end") + .3); text(im, (540, 330), "Dust that was once alive", 72, a=b, face="Gloock-Regular")
    b = win(t, m("dead") - .1, END + .2); text(im, (540, 330), "A dead lake in Africa,", 74, a=b, face="Gloock-Regular"); text(im, (540, 420), "a living forest in *Brazil*", 74, a=b * ez(t, m("dead") + 1.6, m("dead") + 2.3), face="Gloock-Regular")
    text(im, (540, 214), "warmsector.com", 27, STONE, .9)
    for p0, p1, ls in CAP:
        q = win(t, p0 - .06, p1, .14, .14)
        for j, l in enumerate(ls): text(im, (520, 1530 + (j - (len(ls) - 1) / 2) * 56), l, 43, a=q)
    return np.clip(im * (1 - ez(t, END + .1, END + .75)) + A(10, 9, 12) * ez(t, END + .1, END + .75), 0, 255).astype(np.uint8)
def enc(p): import imageio_ffmpeg; return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", "30", "-video_track_timescale", "15360", p], stdin=subprocess.PIPE)
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills":
        o = [cv2.resize(frame(float(t)), (432, 768), interpolation=cv2.INTER_AREA) for t in sys.argv[3:]]; o += [o[0] * 0] * (-len(o) % 5); cv2.imwrite(sys.argv[2], np.vstack([np.hstack(o[i:i + 5]) for i in range(0, len(o), 5)])[..., ::-1], [1, 92])
    if k == "--cover": cv2.imwrite(sys.argv[2], frame(float(sys.argv[3]) if len(sys.argv) > 3 else .6)[..., ::-1], [1, 95])
    if k == "--part":
        i, n = int(sys.argv[2]), int(sys.argv[3]); N = round((END + .75) * FPS); e = enc(sys.argv[4])
        for q in range(N * i // n, N * (i + 1) // n): e.stdin.write(frame(q / FPS).tobytes())
        e.stdin.close(); e.wait()
