"""South America by night, dark until each of its five midnights lights it in the next colour of a sunset, spreading out from the real towns. earth(t, lon0, lat0, R, hours, CY, on) -> image, xy(lon, lat).  on(k, dist) -> (0..1 lit, 0..1 leading edge)"""
import math, os, datetime as dt, numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
import ephem
H_ = os.path.dirname(os.path.abspath(__file__)); W, H, SS = 1080, 1920, 1.25; BG = (17, 14, 30); PAPER, STONE, GOLD = (246, 242, 235), (206, 200, 214), (248, 206, 132)
BAND = [None, (255, 226, 158), (250, 176, 92), (240, 118, 98), (214, 88, 146), (150, 112, 232)]                       # gold, apricot, coral, rose, violet
A = lambda *v: np.array(v, np.float32); _c = {}
def cached(k, f):
    if k not in _c: _c[k] = f()
    return _c[k]
def S01(x, a, b): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
def load(p): z = np.load(p); return {k: z[k] for k in z.files}
def sun(h): s = ephem.Sun(); o = ephem.Date(dt.datetime(2026, 12, 31) + dt.timedelta(hours=h)); s.compute(o, epoch=o); g = ephem.Observer(); g.lon = 0; g.date = o; return math.degrees(s.dec), (math.degrees(s.ra - g.sidereal_time()) + 540) % 360 - 180
def noises():
    r = np.random.default_rng(2112)
    def n(sy, sx, lo=4.): q = r.standard_normal((1024, 1024)).astype(np.float32); a = gaussian_filter(q, (sy, sx), mode="wrap") - .85 * gaussian_filter(q, (sy * lo, sx * lo), mode="wrap"); return (a / a.std()).astype(np.float32)
    return n(8, 15, 3.6), n(2.4, 4.4, 4.2), n(1.1, 1.9)
def sky(w, h):
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]; s = np.ones((h, w, 1), np.float32) * (A(*BG) * (1 - y) + A(30, 20, 46) * y); r = np.random.default_rng(11); n = 900
    for x, yy, b in zip(r.integers(0, w, n), r.integers(0, h, n), r.random(n) ** 3 * 150): s[yy, x] += b
    return cv2.GaussianBlur(s, (3, 3), .7)
def earth(t, lon0, lat0, R, hours, CY=1000, on=None):
    w, h = int(W * SS), int(H * SS); r = math.radians; p = r(lat0); L = cached("lo", lambda: load(H_ + "/../new-year-light/data/world7.npz")); D = cached("hi", lambda: load(H_ + "/data/hi.npz")); f = np.float32
    X, Y = np.meshgrid((np.arange(w, dtype=np.float64) + .5 - w / 2) / (R * SS), (CY * SS - np.arange(h, dtype=np.float64) - .5) / (R * SS)); rho = np.hypot(X, Y); k = np.where(rho > .9995, .9995 / np.maximum(rho, 1e-9), 1); X, Y = X * k, Y * k; Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    lat = np.degrees(np.arcsin(np.clip(Z * math.sin(p) + Y * math.cos(p), -1, 1))); lon = (lon0 + np.degrees(np.arctan2(X, Z * math.cos(p) - Y * math.sin(p))) + 180) % 360 - 180
    hw, ww = L["land"].shape; mx, my = ((lon + 180) / 360 * ww - .5).astype(f), ((90 - lat) / 180 * hw - .5).astype(f); hh, wh = D["land"].shape; hx, hy = ((lon + 95) / 70 * wh - .5).astype(f), ((15 - lat) / 75 * hh - .5).astype(f)
    m = (S01(lon, -95, -93) * S01(-lon, 25, 28) * S01(lat, -60, -58) * S01(-lat, -15, -13.5)).astype(f)
    lv = max(0, int(round(math.log2(max(68.57 / (R * SS * math.pi / 180), 1)))))                                     # a smaller copy of the detail when far out, so nothing sparkles
    def hi(n): return cached((n, lv), lambda: D[n] if lv == 0 else cv2.resize(D[n], (wh >> lv, hh >> lv), interpolation=cv2.INTER_AREA))
    sc = 1 / 2 ** lv; qx, qy = (hx + .5) * sc - .5, (hy + .5) * sc - .5
    def q(n, a=None):
        a = cv2.remap(L[n], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f); b = cv2.remap(hi(n), qx, qy, cv2.INTER_CUBIC if lv == 0 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f); mm = m if a.ndim == 2 else m[..., None]; return a * (1 - mm) + b * mm
    day, land, coast, li, gl = q("day"), q("land")[..., None] / 255, q("coast")[..., None] / 255, q("lights")[..., None] / 255, q("glow")[..., None] / 255
    shd = 1 + .75 * ((cv2.remap(hi("shade"), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f) - 128) / 127 * m)[..., None]; lum = (day @ A(.3, .59, .11))[..., None] / 255
    ice = S01(-lat, 60, 63).astype(f)[..., None]; day = day * (1 - ice) + (A(150, 172, 214) + (lum ** 2) * A(66, 58, 34)) * ice
    sla, slo = sun(hours); la = np.radians(lat); alt = np.degrees(np.arcsin(np.clip(np.sin(la) * math.sin(r(sla)) + np.cos(la) * math.cos(r(sla)) * np.cos(np.radians(lon - slo)), -1, 1))).astype(f)
    s_, m_, f_ = cached("noise", noises); nz = 15 * R / 1100 if R < 1700 else 15 * 1700 / 1100; nx, ny = (((lon + 60 + 540) % 360 - 180) * np.cos(la) * nz).astype(f), (-lat * nz).astype(f); T = lambda n, a, b: cv2.remap(n, np.mod(nx + a + 512, 1024).astype(f), np.mod(ny + b + 512, 1024).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    hg = T(s_, -t * 2.2, t * 1.5) * .62 + T(m_, -t * 6, -t * 3.2) * .42 + T(f_, t * 4.2, -t * 5) * .22; gy, gx = np.gradient(hg); a, b = -gx * .55, -gy * .55; c = 1 / np.sqrt(a * a + b * b + 1); a, b = a * c, b * c
    d1, d2 = np.clip(a * -.25 + b * .31 + c * .918, 0, 1), np.clip(a * .26 - b * .22 + c * .94, 0, 1); vis = np.clip(Z * 3 - .6, 0, 1).astype(f); sd = S01(alt, -.65, 1.95); tw = np.exp(-((alt + .3) / 1.8) ** 2); dusk = (S01(alt, -15, -.6) ** 2)
    xp = [-16, -9, -4, -1.6, -.3, .6, 2, 5]; sea = np.stack([np.interp(alt, xp, v).astype(f) for v in ([24, 34, 78, 140, 206, 196, 120, 88], [24, 32, 50, 78, 128, 146, 134, 128], [56, 68, 96, 112, 122, 140, 170, 184])], -1)
    sea += .8 * (((d2 ** 9) * (.30 + .7 * sd))[..., None] * A(20, 28, 54) + ((d1 ** 14) * (.16 + .5 * sd + .4 * tw + .5 * dusk))[..., None] * A(62, 42, 60) + ((d1 ** 46) * (.10 + .4 * sd + .75 * tw + .5 * dusk))[..., None] * A(170, 104, 96) + ((d1 ** 135) * (.06 + .25 * sd + .95 * tw + .5 * dusk))[..., None] * A(236, 184, 150)) * vis[..., None]
    df = S01(alt, -5, 3)[..., None]; night = (A(46, 42, 78) + A(60, 58, 96) * lum) * (.55 + .5 * lum) * shd + dusk[..., None] * A(86, 44, 52) * shd; ld = np.exp(-((alt - 1.5) / 3.) ** 2)[..., None] * ice * A(70, 4, -14) + night * (1 - df) + day * (.95 * shd) * df; q1, q2 = T(f_, 0, 0), T(f_, 311, 187); gm = lambda w: math.cos(w * t) * q1 + math.sin(w * t) * q2                    # points of light that swell and fade in place
    tk, tf = S01(gm(2.3), .1, 1.9).astype(f)[..., None], S01(gm(3.7), 1.25, 2.3).astype(f)[..., None]; amber = gl * A(230, 140, 80) + li * A(255, 226, 184) * (.95 + .9 * tk); ld += amber * .34 * (1 - df)
    rgb = sea * (1 - land) + ld * land; ck = coast * .50; rgb = rgb * (1 - ck) + (A(142, 136, 184) * (1 - df) + A(230, 190, 170) * df) * ck
    if on is not None:
        zi = cv2.remap(D["zone"], hx, hy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0); hd, wd = D["dist"].shape; di = cv2.remap(D["dist"], (hx + .5) * wd / wh - .5, (hy + .5) * hd / hh - .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        so, sf, col = np.zeros((h, w), f), np.zeros((h, w), f), np.zeros((h, w, 3), f)
        for k_ in range(1, 6):
            q_ = zi == k_
            if q_.any(): o, e = on(k_, di[q_]); so[q_], sf[q_] = o, e; col[q_] = BAND[k_]
        so, sf, col = (cv2.GaussianBlur(v, (0, 0), 1.0 * SS) for v in (so, sf, col)); so, sf = so[..., None], sf[..., None]
        tgt = col * (.40 + .74 * np.minimum(lum, .9) ** .75) * (1 + (shd - 1) * 1.15) + amber * .75; k_ = np.clip(so * land * .95, 0, 1); rgb = rgb * (1 - k_) + tgt * k_; rgb += sf * land * (col * .62 + A(74, 62, 46)) + sf * land * tf * A(255, 236, 196) * 1.1 + so * land * (li * tk * 1.0 + gl * tf * .8) * A(255, 232, 186);      # midnight glows and glitters as it crosses, and the towns it has passed keep glittering
        rgb += coast * so * col * .42
        g = 6; sm = cv2.resize(col * so * land * (1 + 1.3 * sf), (w // g, h // g), interpolation=cv2.INTER_AREA); gls = [cv2.resize(cv2.GaussianBlur(sm, (0, 0), s), (w, h)) for s in (7, 24)]                      # the lit land glows on the sea around it, and the ripples catch it
        rgb += (1 - land) * vis[..., None] * (gls[0] * .26 + gls[1] * .34 + (gls[0] + gls[1]) * ((d1 ** 46) * .75 + (d1 ** 135) * .8)[..., None])
    rgb *= (.70 + .30 * np.sqrt(Z.astype(f)))[..., None]; lit = S01(alt, -9, 3)[..., None]; warm = np.exp(-((alt + 3) / 4.5) ** 2)[..., None]; air = lit * A(120, 148, 220) + (1 - lit) * A(98, 80, 164) + warm * A(120, 40, 10); px = ((rho - 1) * R).astype(f)[..., None]
    ri = np.exp(-(np.clip(-px, 0, None) / (.012 * R + 6)) ** 1.5) * .22; rgb = rgb * (1 - ri) + air * ri; disc = np.clip(.5 - px * SS, 0, 1); out = rgb * disc + (cached("sky", lambda: sky(w, h)) + air * np.exp(-(np.clip(px, 0, None) / (.018 * R + 8)) ** 1.2) * .9) * (1 - disc)
    kn = 205.; ov = np.maximum(out - kn, 0); out = np.where(out > kn, kn + (255 - kn) * (1 - np.exp(-ov / (255 - kn) * .8)), out)                              # soft shoulder: no hard white
    im = cv2.resize(out.astype(f), (W, H), interpolation=cv2.INTER_AREA) + cached("gr", lambda: (np.random.default_rng(7).standard_normal((H, W)).astype(f) * 1.3)[..., None])
    _c["landmask"] = cv2.resize(land[..., 0].astype(f), (W, H), interpolation=cv2.INTER_AREA)
    def xy(lo, la_): a, b = r(la_), r(lo - lon0); z = math.sin(p) * math.sin(a) + math.cos(p) * math.cos(a) * math.cos(b); return W / 2 + R * math.cos(a) * math.sin(b), CY - R * (math.cos(p) * math.sin(a) - math.sin(p) * math.cos(a) * math.cos(b)), z
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGBA"), xy
