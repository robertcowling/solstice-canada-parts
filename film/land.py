"""land.py: the lake and its mountains as real ground. Sentinel-2 colour (EOX cloudless 2016, CC BY 4.0) over real heights, seen in perspective,
with light, haze, sun on the water, NASA city lights, and cold night air drawn as fine threads that run down the real valleys.
Units: kilometres east (x) and north (y) of the middle of the lake; heights stretched VE times."""
import math, os
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data"); W, H = 1080, 1920; f32 = np.float32; A = lambda *c: np.array(c, f32)
N, S_, W_, E_ = 11.7, 7.1, -74.0, -69.0; LA0, LO0 = 9.75, -71.5; VE = 2.6; RE = 6371.
merc = lambda la: math.degrees(math.asinh(math.tan(math.radians(la)))); K = 111.32 * math.cos(math.radians(9.5))
X0, X1, Y0, Y1 = (W_ - LO0) * K, (E_ - LO0) * K, (merc(S_) - merc(LA0)) * K, (merc(N) - merc(LA0)) * K
km_ = lambda la, lo: ((lo - LO0) * K, (merc(la) - merc(LA0)) * K)
def km(la, lo): return (lo - LO0) * K, (merc(la) - merc(LA0)) * K
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
WIDE = ((-76.0 - LO0) * K, (-67.0 - LO0) * K, (merc(4.4) - merc(LA0)) * K, (merc(12.6) - merc(LA0)) * K)
def lookw(m, x, y, inter=cv2.INTER_LINEAR): a, b, c, d = WIDE; h, w = m.shape[:2]; return cv2.remap(m, ((x - a) / (b - a) * w - .5).astype(f32), ((d - y) / (d - c) * h - .5).astype(f32), inter, borderMode=cv2.BORDER_REPLICATE)
def edge(x, y): return sm(np.minimum(np.minimum(x - X0, X1 - x), np.minimum(y - Y0, Y1 - y)), 2, 22).astype(f32)
@lru_cache(None)
def wide(): a = cv2.imread(f"{D}/s2/wide.jpg")[..., ::-1]; return [a, cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA), cv2.resize(a, (a.shape[1] // 4, a.shape[0] // 4), interpolation=cv2.INTER_AREA)]
def look(m, x, y, inter=cv2.INTER_LINEAR): h, w = m.shape[:2]; return cv2.remap(m, ((x - X0) / (X1 - X0) * w - .5).astype(f32), ((Y1 - y) / (Y1 - Y0) * h - .5).astype(f32), inter, borderMode=cv2.BORDER_REPLICATE)
def kept(fn):
    @lru_cache(None)
    def go():
        p = f"{D}/s2/{getattr(fn, '__name__', '')}.npy"
        if not os.path.exists(p): a = fn(); np.save(p + f".{os.getpid()}.npy", a); os.replace(p + f".{os.getpid()}.npy", p)
        return np.load(p)
    return go
@kept
def dem():
    a = cv2.imread(f"{D}/s2/dem.png").astype(f32); h = a[..., 2] * 256 + a[..., 1] + a[..., 0] / 256 - 32768; h = np.maximum(h, 0) / 1000; h = cv2.GaussianBlur(cv2.medianBlur(h, 3), (0, 0), .8); return h
@kept
def water():
    """1 on water: the sea and the lake, from colour and height, cleaned up."""
    a = cv2.imread(f"{D}/s2/s2.jpg"); a = cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA).astype(f32); h = cv2.resize(dem(), (a.shape[1], a.shape[0])); w = ((h < .012) & (a[..., 0] > a[..., 2] + 6) & (a[..., 0] > a[..., 1] - 12)).astype(np.uint8); w = cv2.morphologyEx(cv2.morphologyEx(w, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); n, l, st, _ = cv2.connectedComponentsWithStats(w); keep = np.zeros(n, np.uint8); keep[1:] = st[1:, 4] > 3000; w = keep[l]
    import json; g = [f["geojson"] for f in json.load(open(f"{D}/osm.json", encoding="utf8")) if f["geojson"]["type"] == "Polygon"][0]; sy, sx = w.shape; px = lambda la, lo: (((np.array(km_(la, lo)) - np.array([X0, Y1])) * np.array([sx / (X1 - X0), -sy / (Y1 - Y0)])))
    q = np.array([px(la, lo) for lo, la in g["coordinates"][0]]); m = np.zeros_like(w); cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1); (ax, ay), (bx, by) = px(10.55, -73.2), px(8.4, -70.5); w[int(ay):int(by), int(ax):int(bx)] = m[int(ay):int(by), int(ax):int(bx)]      # the lake itself from its surveyed outline, so marsh stays land
    n, l, st, _ = cv2.connectedComponentsWithStats(1 - w); fill = np.zeros(n, np.uint8); fill[1:] = st[1:, 4] < 3000; w = np.maximum(w, fill[l]); return cv2.GaussianBlur(w.astype(f32), (0, 0), .9)
def seam(s):
    h, w = s.shape[:2]; f = w / 1250; yy, xx = np.mgrid[0:h, 0:w].astype(f32); L = np.interp(np.arange(h), [470 * f, 1000 * f, 1166 * f], [452 * f, 332 * f, 318 * f])[:, None]; g = np.ones_like(s); dx = xx - L; r = []
    for y in range(h):
        a = slice(max(y - 40, 0), y + 40); l, rr = s[a][(dx[a] < -3) & (dx[a] > -22)], s[a][(dx[a] > 3) & (dx[a] < 22)]; r.append(np.median(rr, 0) / np.maximum(np.median(l, 0), 1))
    r = cv2.GaussianBlur(np.clip(np.array(r, f32), .8, 1.7)[:, None], (0, 0), 20); on = sm(yy, 430 * f, 520 * f)[..., None]; k = (dx < 0)[..., None] * np.exp(np.minimum(dx, 0) / (75 * f))[..., None]; return cv2.GaussianBlur((1 + (r - 1) * k * on).astype(f32), (0, 0), .8)
@kept
def base():
    """the ground's colour, 8 bits a channel; the lake's patchwork of dates smoothed to one water colour."""
    a = cv2.imread(f"{D}/s2/s2.jpg")[..., ::-1]; h, w = a.shape[:2]; s = cv2.resize(a, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(f32); ws = cv2.resize(water(), (w // 8, h // 8), interpolation=cv2.INTER_AREA)[..., None]; b = cv2.GaussianBlur(s * ws, (0, 0), 14) / np.maximum(cv2.GaussianBlur(ws, (0, 0), 14), 1e-3)[..., None]; out = np.empty_like(a); gain = seam(s)
    for y in range(0, h, 512):
        e = min(y + 512, h); yy, xx = np.mgrid[y:e, 0:w].astype(f32); m = lambda M, k: cv2.remap(M, (xx + .5) / k - .5, (yy + .5) / k - .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); k = m(water(), 2)[..., None]; out[y:e] = np.clip(a[y:e] * m(gain, 8) * (1 - k) + (m(b, 8) * .92 + 6) * k, 0, 255).astype(np.uint8)
    return out
@lru_cache(None)
def colour():
    lv = [base()]
    for i in range(5): lv.append(cv2.resize(lv[-1], (lv[-1].shape[1] // 2, lv[-1].shape[0] // 2), interpolation=cv2.INTER_AREA))
    return lv
@kept
def lights():
    from PIL import Image
    n = np.asarray(Image.open(f"{D}/night/mar.jpg").convert("L")).astype(f32); h, w = 2400, 2600; lo = np.linspace(W_, E_, w); my = np.linspace(merc(N), merc(S_), h); la = np.degrees(np.arctan(np.sinh(np.radians(my)))); q = n.shape[1] / 5; x, y = np.meshgrid((lo + 74) * q, (12.5 - la) * q); v = cv2.remap(n, x.astype(f32), y.astype(f32), cv2.INTER_CUBIC); v = np.clip((v - 92) / 160, 0, 1) ** 1.7
    a = cv2.imread(f"{D}/s2/s2.jpg", 0).astype(f32); a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA); d = a - cv2.GaussianBlur(a, (0, 0), 5); g = np.random.default_rng(2).random((h, w)).astype(f32); return cv2.GaussianBlur(v * np.clip(.30 + d / 16, .06, 2.4) * (.35 + 2.4 * (g > .72)), (0, 0), .55) * (1 - .9 * cv2.resize(water(), (w, h)))
@kept
def lightb(): return cv2.GaussianBlur(lights(), (0, 0), 7).astype(f32)
@lru_cache(4)
def shade(az, el): return kept(type('f', (), {'__name__': f'shade_{az}_{el}', '__call__': lambda self: shade_(az, el)})())()
def shade_(az, el):
    """light on the slopes (with cast shadows) for a sun at this bearing and height, as a map."""
    h = dem() * VE; kx = (X1 - X0) / h.shape[1]; gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, scale=.125) / kx; gy = -cv2.Sobel(h, cv2.CV_32F, 0, 1, scale=.125) / kx; a, e = math.radians(az), math.radians(el); s = (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)); L = np.maximum((-gx * s[0] - gy * s[1] + s[2]) / np.sqrt(1 + gx * gx + gy * gy), 0) / s[2]
    y, x = np.mgrid[0:h.shape[0], 0:h.shape[1]].astype(f32); m = np.full_like(h, -9.); st = 1.
    for i in range(60): st_ = i * 1.4 + 1; m = np.maximum(m, cv2.remap(h, x + s[0] / math.cos(e) * st_, y - s[1] / math.cos(e) * st_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - st_ * kx * math.tan(e))
    return cv2.GaussianBlur((np.clip(L, 0, 2.4) * (1 - .8 * sm(m - h, 0, .25))).astype(f32), (0, 0), .7)
@kept
def demw(): a = cv2.imread(f"{D}/s2/demw.png").astype(f32); return cv2.GaussianBlur(np.maximum(a[..., 2] * 256 + a[..., 1] + a[..., 0] / 256 - 32768, 0) / 1000, (0, 0), .7)
@kept
def seaw():
    h = demw(); m = (h < .003).astype(np.uint8); m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)); yy = np.linspace(WIDE[3], WIDE[2], h.shape[0]); m[yy < 110] = 0; return cv2.GaussianBlur(m.astype(f32), (0, 0), 1.0)
@kept
def shw():
    h = demw() * VE; k = (WIDE[1] - WIDE[0]) / h.shape[1]; gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0, scale=.125) / k, -cv2.Sobel(h, cv2.CV_32F, 0, 1, scale=.125) / k; return np.clip((gx * .55 + gy * .35 + .75) / np.sqrt(1 + gx * gx + gy * gy) / .75, 0, 2)
def hgt(x, y): e = edge(x, y); return (look(dem(), x, y) * e + lookw(demw(), x, y) * (1 - e)) * VE
def cam(x, y, alt, head, pitch, fov=40, cy=.5):
    """head: bearing looked along; pitch: degrees below level."""
    a, p = math.radians(head), math.radians(pitch); F = np.array([math.sin(a) * math.cos(p), math.cos(a) * math.cos(p), -math.sin(p)]); R = np.array([math.cos(a), -math.sin(a), 0]); return np.array([x, y, alt], float), R, np.cross(R, F), F, W / 2 / math.tan(math.radians(fov / 2)), cy * H
def march(c, sc):
    """where each pixel's ray meets the ground: one sweep of heights per bearing, or, looking steeply down, by successive approximation."""
    P, R, U, F, f, cy = c; w, h = int(W * sc), int(H * sc); X, Y = np.meshgrid((np.arange(w) + .5) / sc - W / 2, cy - (np.arange(h) + .5) / sc); d = [((F[i] * f + X * R[i] + Y * U[i])).astype(f32) for i in range(3)]; n = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2); d = [a / n for a in d]; hz = np.maximum(np.sqrt(d[0] ** 2 + d[1] ** 2), 1e-4)
    if F[2] < -.80:
        t = P[2] / np.maximum(-d[2], .05)
        for i in range(6): t = (P[2] + (hz * t) ** 2 / (2 * RE) - hgt(P[0] + d[0] * t, P[1] + d[1] * t)) / np.maximum(-d[2], .05)
        return d, t.astype(f32), np.ones((h, w), bool), f * sc
    a0 = math.atan2(F[0], F[1]); az = (np.arctan2(d[0], d[1]) - a0 + math.pi) % (2 * math.pi) - math.pi; el = np.arctan2(d[2], hz); m0, m1, e0, e1 = float(az.min()), float(az.max()), float(el.min()), float(el.max()); na, ne = int(w * 1.3), int(h * 1.6); s = np.geomspace(max(P[2] * .02, 1), 900, 3000).astype(f32); aa = np.linspace(m0, m1, na) + a0
    z = hgt(P[0] + np.sin(aa)[:, None] * s, P[1] + np.cos(aa)[:, None] * s); inside = (np.abs(P[0] + np.sin(aa)[:, None] * s) < 900); ang = np.arctan2(z - P[2] - s * s / (2 * RE), s); run = np.maximum.accumulate(ang, axis=1); eg = np.linspace(e0, e1, ne); tab = np.empty((na, ne), f32)
    for k in range(na): q = np.searchsorted(run[k], eg); q1 = np.clip(q, 1, len(s) - 1); lo, hi = run[k][q1 - 1], ang[k][q1]; u = np.clip((eg - lo) / np.maximum(hi - lo, 1e-9), 0, 1); tab[k] = np.where(q >= len(s), 1e5, s[q1 - 1] + (s[q1] - s[q1 - 1]) * u)
    S = cv2.remap(np.minimum(tab, 5000), ((el - e0) / (e1 - e0) * (ne - 1)).astype(f32), ((az - m0) / (m1 - m0) * (na - 1)).astype(f32), cv2.INTER_LINEAR); hit = S < 895; return d, np.where(hit, S / hz, 1e5).astype(f32), hit, f * sc
def render(c, sun=(245, 24), night=0., sc=1., t=0., glint=1., lightk=1., wind=None, sheet=None, haze=1., mix=None, lake=None, ember=0., landk=1., glow=None):
    """night 0 = late sun, 1 = night. sheet: function(x, y) -> (colour, alpha) for cloud at 13 km, laid over.
    mix: (sun, sun, how far between) for a moving day; lake: map of water temperature in C (lakemap), painted on the water; ember: how much of it still glows after dark."""
    P, R, U, F, f, cy = c; d, T, hit, fs = march(c, sc); x, y = P[0] + d[0] * T, P[1] + d[1] * T; x, y = np.where(hit, x, 0).astype(f32), np.where(hit, y, 0).astype(f32); lv = colour(); q = lv[0].shape[1] / (X1 - X0); L = np.clip(np.log2(np.maximum(T / fs * q * 1.1, 1e-3)), 0, 5); g = 0
    for i, a in enumerate(lv):
        w = np.clip(1 - np.abs(L - i), 0, 1).astype(f32)
        if w.max() > 0: g = g + look(a, x, y, cv2.INTER_CUBIC).astype(f32) * w[..., None]
    ed = edge(x, y)[..., None]; wl = wide(); wq = np.clip(np.log2(np.maximum(T / fs * wl[0].shape[1] / (WIDE[1] - WIDE[0]), 1e-3)), 0, 1.99); g2 = sum(lookw(a, x, y, cv2.INTER_CUBIC).astype(f32) * np.clip(1 - np.abs(wq - i), 0, 1).astype(f32)[..., None] for i, a in enumerate(wl)); g = g * ed + g2 * (1 - ed); g = np.clip(g / 255, 0, 1) ** 1.9; sea = np.maximum(lookw(seaw(), x, y) * (1 - ed[..., 0]), look(water(), x, y) * ed[..., 0] * sm(y, 150, 215))[..., None]; past = sm(y, WIDE[3] - 14, WIDE[3] - 5)[..., None]; g = g * (1 - past) + A(.004, .022, .045) * past; sea = np.maximum(sea, past) * .92; dry = 1 - sea / .92; g = np.concatenate([g[..., :1] - np.maximum(g[..., :1] - 1.7 * g[..., 1:2], 0) * dry, g[..., 1:2], g[..., 2:] - np.maximum(g[..., 2:] - 1.1 * g[..., 1:2], 0) * dry], -1); g = g * (1 - sea) + (A(.006, .034, .060) + .35 * np.minimum(g, .05)) * sea; wa = (look(water(), x, y) * ed[..., 0])[..., None]; wa = wa if lake is None else wa * (1 - sm(y, 88, 118))[..., None]; l = g.mean(-1, keepdims=True); g = np.maximum(l + (g - l) * .86, 0); shd = look(shade(*sun), x, y) if mix is None else look(shade(*mix[0]), x, y) * (1 - mix[2]) + look(shade(*mix[1]), x, y) * mix[2]; low = 1. if mix is None else float(1 - sm(sun[1], 14, 50)); sd = (shd * ed[..., 0] + lookw(shw(), x, y).astype(f32) * (1 - ed[..., 0]))[..., None]
    day = g * ((A(1.20, 1.13, 1.02) * (1 - low) + A(1.36, 1.13, .88) * low) * sd * 1.75 + A(.26, .42, .72) * .36); 
    if landk < 1: ld = day.mean(-1, keepdims=True); day = (ld + (day - ld) * .80) * landk                  # the land held back, so the water is what you look at
    # the sun on the water
    a, e = math.radians(sun[0]), math.radians(sun[1]); s = (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)); n1 = noise(x * 5.1 + t * 3, y * 5.1 - t * 2); n2 = noise(x * 13 - t * 5, y * 13 + t * 4); fade = np.exp(-T / 260); nx, ny = (n1 * .05 + n2 * .06 * fade), (noise(x * 5.1 + 77, y * 5.1 + t * 3) * .05 + noise(x * 13 + 31, y * 13 - t * 5) * .06 * fade); hx, hy, hz = [s[i] - d[i] for i in range(3)]; hn = np.sqrt(hx * hx + hy * hy + hz * hz); k = np.clip((hx * nx + hy * ny + hz) / hn, 0, 1); gl = (np.exp((k - 1) * 260) * 1.6 + np.exp((k - 1) * 45) * .22)[..., None] * A(1.5, .95, .48) * glint; fr = ((1 - np.clip(-d[2], 0, 1)) ** 4)[..., None]; day = day * (1 - wa * fr * .5) + wa * (A(.004, .030, .055) + gl + fr * A(.20, .30, .42) * .45)
    if lake is not None:
        T_, amt = lake; lt = lookl(T_, x, y); u = np.clip((lt - 32.35) / 4.0 + .018 * noise(x * .5 + t * 1.2, y * .5 - t * .8) + .010 * noise(x * 1.7 - t * 2, y * 1.7), 0, 1); heat = ramp(u); w_ = wa * amt * float(1 - night); day = day * (1 - w_) + w_ * (heat * (.96 + .05 * n1[..., None]) + gl * .5 * low + fr * A(.20, .24, .30) * .35)
    # night: moonlight, towns
    ms = (look(shade(120, 38), x, y) * ed[..., 0] + lookw(shw(), x, y).astype(f32) * (1 - ed[..., 0]))[..., None]; nt = (g * 1.0 + .010) * A(.20, .30, .42) * (.30 + .85 * ms) + wa * A(.002, .006, .011); nt = nt + (0 if lake is None else wa * lake[1] * (ramp(u) * A(1.1, 1.05, .55) * ember - nt * .75)); li = look(lights(), x, y) * ed[..., 0]; bl = look(lightb(), x, y) * ed[..., 0]; nt = nt + (li[..., None] * A(1.5, .92, .42) * 1.15 + bl[..., None] * A(.55, .27, .09)) * lightk; col = day * (1 - night) + nt * night + (li[..., None] * A(1.5, .92, .42) + bl[..., None] * A(.6, .28, .10)) * lightk * (night * (1 - night) * 1.6)
    # air
    up = np.clip(d[2] + math.sqrt(2 * max(P[2], .1) / RE), -1, 1); hzn = np.exp(-np.maximum(up, 0) / .055)[..., None]; hzn2 = np.exp(-np.maximum(up, 0) / .20)[..., None]; az = np.clip((d[0] * s[0] + d[1] * s[1]) / np.maximum(np.sqrt(d[0] ** 2 + d[1] ** 2), 1e-4), -1, 1)[..., None]; warm = (.5 + .5 * az) ** 2; dsky = A(.10, .20, .40) * .75 + hzn2 * A(.24, .30, .36) + hzn * (A(.30, .30, .30) * (1 - warm) + A(1.05, .66, .34) * warm); nsky = A(.004, .008, .018) + hzn2 * A(.008, .020, .036) + hzn * A(.030, .062, .088); dusk = night * (1 - night) * 4; nsky = nsky + dusk * hzn * A(.55, .22, .10) * warm; sky = dsky * (1 - night) + nsky * night
    fog = (1 - np.exp(-(np.maximum(T - P[2] * 1.15, 0) / (560 / haze)) ** 1.35))[..., None] * .9; fog = np.maximum(fog, np.maximum(sm(T, max(430, 1.3 * P[2]), max(640, 1.3 * P[2] + 210)), sm(-y, -(WIDE[2] + 130), -(WIDE[2] + 25)) * float(P[2] < 440))[..., None] * hit[..., None]); hc = (dsky_h(warm) * (1 - night) + (A(.026, .054, .078) + dusk * A(.30, .12, .06) * warm) * night); hc = hc + (sky - hc) * np.clip((fog - .35) / .6, 0, 1); m = hit[..., None].astype(f32); col = (col * (1 - fog) + hc * fog) * m + sky * (1 - m)
    if night > .02: col = col + stars(c, sc) * ((1 - m) * night * sm(up, .05, .2)[..., None])
    if sheet is not None and hasattr(sheet, "march"): cc, al, ts = sheet.march(P, d); al = al[..., None] * hit[..., None]; fg = np.minimum(fog, .5) * .5; col = col * (1 - al) + (cc * (1 - fg) + hc * fg) * al
    elif sheet is not None: ts = np.where(d[2] < -.01, (P[2] - 13 * 1.0) / np.maximum(-d[2], .01), 1e5); sx, sy = (P[0] + d[0] * ts).astype(f32), (P[1] + d[1] * ts).astype(f32); cc, al = sheet(sx, sy); far = (1 - sm(ts, max(300, P[2] * 1.5), max(640, P[2] * 1.5 + 340)))[..., None]; al = al[..., None] * far; col = col * (1 - al) + cc * far
    if glow is not None: col = col + glow.light(P, d) * hit[..., None]
    if wind is not None: col = wind(col, c, sc, T)
    return col
LKB = (8.8, 11.2, -72.4, -70.8)
@lru_cache(None)
def lakes(): z = np.load(f"{D}/lake.npz"); return z["h"].astype(f32), z["T"].astype(f32)
def lakemap(h): H, T = lakes(); i = int(np.clip(np.searchsorted(H, h, "right") - 1, 0, len(H) - 2)); k = float(np.clip(h - H[i], 0, 1)); return T[i] * (1 - k) + T[i + 1] * k
def lookl(m, x, y): lo = LO0 + x / K; la = np.degrees(np.arctan(np.sinh(np.radians(y / K + merc(LA0))))); return cv2.remap(m, ((lo - LKB[2]) * 60 - .5).astype(f32), ((LKB[1] - la) * 60 - .5).astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
RAMP = np.array([(.004, .026, .046), (.006, .050, .072), (.030, .075, .078), (.150, .098, .058), (.420, .165, .046), (.700, .275, .060), (.90, .40, .095)], f32)
def ramp(u): p = np.clip(u, 0, 1) * (len(RAMP) - 1); i = np.minimum(p.astype(int), len(RAMP) - 2); k = (p - i)[..., None]; k = k * k * (3 - 2 * k) * .5 + k * .5; return RAMP[i] * (1 - k) + RAMP[i + 1] * k
def dsky_h(warm): return A(.40, .46, .52) * (1 - warm) + A(1.05, .72, .46) * warm
@lru_cache(None)
def _nz():
    a = np.random.default_rng(9).standard_normal((512, 512)).astype(f32); k = np.hypot(np.fft.fftfreq(512)[:, None], np.fft.rfftfreq(512)[None]); a = np.fft.irfft2(np.fft.rfft2(a) * np.exp(-(k * 1.3 * 6.283) ** 2 / 2)); return (a / a.std()).astype(f32)
def noise(x, y): return cv2.remap(_nz(), (x % 512).astype(f32), (y % 512).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
def stars(c, sc):
    P, R, U, F, f, cy = c; g = np.random.default_rng(5); v = g.normal(size=(5000, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; mg = g.pareto(2.2, 5000) * .10 + .04; z = v @ F; k = z > .2; x, y = (W / 2 + f * (v[k] @ R) / z[k]) * sc, (cy - f * (v[k] @ U) / z[k]) * sc; w, h = int(W * sc), int(H * sc); m = np.zeros((h, w), f32); ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); np.add.at(m, (y[ok].astype(int), x[ok].astype(int)), np.minimum(mg[k][ok], .9)); return cv2.GaussianBlur(m, (0, 0), .8 * max(sc, .6))[..., None] * A(.9, .97, 1.1) * 4
# ---- cold air running down the valleys
@lru_cache(None)
def threads(n=2600):
    """paths of air: seeds high on the slopes around the lake, moved downhill along the real valleys, then out over the water."""
    h = dem(); q = h.shape[1] / (X1 - X0); a, b = cv2.GaussianBlur(h, (0, 0), 1.6 * q), cv2.GaussianBlur(h, (0, 0), 7 * q); G = []
    for m in (a, b): gx, gy = cv2.Sobel(m, cv2.CV_32F, 1, 0, scale=.125) * q, -cv2.Sobel(m, cv2.CV_32F, 0, 1, scale=.125) * q; G.append((-gx, -gy))
    g = np.random.default_rng(4); cx, cy = km(9.55, -71.5); x, y = g.uniform(-205, 175, 60000), g.uniform(-215, 120, 60000); hh = look(h, x.reshape(200, 300), y.reshape(200, 300)).ravel(); r = np.hypot(x - cx, y - cy); ok = (hh > .45) & (r < 215); x, y = x[ok][:n], y[ok][:n]; PX, PY = [x], [y]; vx = vy = 0; a0, r0 = g.uniform(0, 6.283, len(x)), 42 * np.sqrt(g.random(len(x))); tx, ty = cx, cy
    for i in range(360):
        X, Y = x[None].astype(f32), y[None].astype(f32); u = v = 0
        for (gx, gy), w in zip(G, (1.0, 1.5)): u = u + look(gx, X, Y)[0] * w * 14; v = v + look(gy, X, Y)[0] * w * 14
        dx, dy = tx - x, ty - y; r = np.maximum(np.hypot(dx, dy), .1); pull = .50; swirl = .16; wob = noise(X * .055, Y * .055)[0] * .22; u, v = u - dy / r * wob, v + dx / r * wob; u, v = u + dx / r * pull - dy / r * swirl, v + dy / r * pull + dx / r * swirl; s = np.hypot(u, v); u, v = u / np.maximum(s, .3), v / np.maximum(s, .3); vx, vy = vx * .86 + u * .14, vy * .86 + v * .14; st = .75 * np.clip((r - 6) / 25, .05, 1); x, y = x + vx * st, y + vy * st; PX.append(x); PY.append(y)
    PX, PY = np.array(PX).T, np.array(PY).T; Z = look(h, PX.astype(f32), PY.astype(f32)); rr = np.hypot(PX - cx, PY - cy); ok = (Z[:, 0] - Z[:, 150] > .15) & (rr[:, 300] < 25) & (np.abs(np.gradient(rr, axis=1)).max(1) < 2) & (Z.max(1) < Z[:, 0] + .5); return PX[ok], PY[ok], Z[ok], np.random.default_rng(6).random((ok.sum(), 4))
def wind(k, t):
    """k: how much; t: seconds since it began. Returns the painter that render() calls."""
    def go(im, c, sc, T):
        if k <= 0: return im
        P, R, U, F, f, cy = c; X, Y, Z, g = threads(); w, h = int(W * sc), int(H * sc); lay = np.zeros((h, w), np.uint8); near = np.zeros((h, w), np.uint8); NP = X.shape[1]; LEN = 80; CX, CY = km(9.55, -71.5)
        z = Z * VE + (.55 + 1.5 * g[:, [2]]) ; dx, dy = X - P[0], Y - P[1]; dz = z - (dx * dx + dy * dy) / (2 * RE) - P[2]; zc = dx * F[0] + dy * F[1] + dz * F[2]; sx = (W / 2 + f * (dx * R[0] + dy * R[1]) / np.maximum(zc, 1)) * sc; sy = (cy - f * (dx * U[0] + dy * U[1] + dz * U[2]) / np.maximum(zc, 1)) * sc; dist = np.sqrt(dx * dx + dy * dy + dz * dz); xi, yi = np.clip(sx, 0, w - 1).astype(int), np.clip(sy, 0, h - 1).astype(int); vis = ((zc > 5) & (sx > -200) & (sx < w + 200) & (sy > -200) & (sy < h + 200) & (dist < T[yi, xi] * 1.01 + 1.5))
        for i in range(len(X)):
            hd = (g[i, 0] * (NP + LEN) + t * (34 + 16 * g[i, 1])) % (NP + LEN); a = max(int(hd) - LEN, 0); b = min(int(hd), NP - 1)
            if b - a < 6: continue
            j = np.arange(a, b, 2); u = (j - (hd - LEN)) / LEN; al = np.sin(np.pi * np.clip(u, 0, 1) ** 1.5) * np.minimum(j / 25, 1) * np.clip((np.hypot(X[i, j] - CX, Y[i, j] - CY) - 10) / 48, 0, 1) ** 1.3 * (.35 + .65 * g[i, 3]) * vis[i, j] * np.clip(230 / dist[i, j], .4, 1.1); tgt = near if g[i, 3] > .86 else lay
            px = (np.stack([sx[i, j], sy[i, j]], 1) * 16).clip(-30000, 60000).astype(np.int32)
            tmp = [(m, int(255 * al[m])) for m in range(len(j) - 1) if al[m] > .02 and vis[i, j[m + 1]]]
            for m, v in tmp: cv2.line(tgt, tuple(int(q) for q in px[m]), tuple(int(q) for q in px[m + 1]), v, 1 if tgt is lay else max(1, round(1.6 * sc)), cv2.LINE_AA, 4)
        lay, near = lay.astype(f32) / 255, near.astype(f32) / 255
        b = cv2.GaussianBlur(lay, (0, 0), .8 * max(sc, .6)) * .50 + cv2.GaussianBlur(lay, (0, 0), 4 * sc) * .5 + cv2.GaussianBlur(lay, (0, 0), 16 * sc) * .55 + cv2.GaussianBlur(near, (0, 0), 1.0 * sc) * .75 + cv2.GaussianBlur(near, (0, 0), 8 * sc) * .6; b = (1 - np.exp(-b * .95)) * k; return im * (1 - b[..., None] * .35) + b[..., None] * A(.42, .60, .70) * .85
    return go
def finish(col, t=0., sc=1., expo=1.):
    br = np.maximum(col - .75, 0); col = col + cv2.GaussianBlur(br, (0, 0), 10 * sc) * .35 + cv2.GaussianBlur(br, (0, 0), 44 * sc) * .3; x = np.maximum(col * expo, 0); x = x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14); x = np.clip(x, 0, 1) ** (1 / 2.1); return np.clip((x + np.random.default_rng(int(t * 30) + 1).normal(0, .006, x.shape[:2])[..., None]) * 255, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    import sys, time
    sc = float(sys.argv[1]); 
    V = {"day": lambda: render(cam(8, 225, 190, 183, 43), sc=sc), "day2": lambda: render(cam(30, 150, 130, 193, 40), sc=sc), "dusk": lambda: render(cam(4, 160, 185, 182, 50), night=.93, sc=sc, wind=wind(1, 4), t=4), "night": lambda: render(cam(0, 30, 330, 0, 84, 44), night=1, sc=sc)}
    for n in sys.argv[2:]: t0 = time.time(); cv2.imwrite(f"{D}/L_{n}.jpg", finish(V[n](), sc=sc)[..., ::-1]); print(n, round(time.time() - t0, 1), flush=True)
