"""planet.py: the Earth from space at one real moment, 3 October 2026, about 03:00 GMT. Ground, seabed and city lights: NASA. Cloud: GOES-19 infrared, the whole face of the Earth. Lightning: GOES-19.
The sun is where it was, so the last of the sunset sits on the Pacific edge.   py planet.py SCALE d,lat,lon ... -> data/pl_*.jpg"""
import math, os, sys
from functools import lru_cache
import cv2, numpy as np
import storm as S, land as G, lights as L
D = S.D; W, H, f32 = 1080, 1920, np.float32; A = lambda *v: np.array(v, f32); sm = S.sm; LAKE = (9.75, -71.5); SUNLAT = -4.0
def sun(h): return S.pt(SUNLAT, 180 - 15 * h - 2.7)
MOON = S.pt(24, -18)                                                  # two days past last... high in the east: a soft light from the right
def look(la, lo, dist, roll=0., cy=1010):
    c, R, U, F, f, _ = S.look(la, lo, 0, 0, dist, cy=cy); a = math.radians(roll); return c, R * math.cos(a) + U * math.sin(a), U * math.cos(a) - R * math.sin(a), F, f, cy
@lru_cache(None)
def disc(): z = np.load(f"{D}/disc.npz"); return z["t"], z["c"]
@lru_cache(4)
def flow(i): a, b = disc()[1][i], disc()[1][i + 1]; g = lambda p, q: cv2.calcOpticalFlowFarneback(p, q, None, .5, 4, 21, 3, 7, 1.5, 0); return g(a, b), g(b, a)
@lru_cache(2)
def cloud(k):
    """the cloud at step k of 240 an hour: (thickness, relief seen in moonlight, tops)"""
    h = k / 240; t, c = disc(); i = int(np.clip(np.searchsorted(t, h, "right") - 1, 0, len(t) - 2)); u = float(np.clip((h - t[i]) / (t[i + 1] - t[i]), 0, 1)); fa, fb = flow(i); y, x = np.mgrid[0:c.shape[1], 0:c.shape[2]].astype(f32)
    w = lambda I, f, s: cv2.remap(I, x - f[..., 0] * s, y - f[..., 1] * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f32); v = (w(c[i], fa, u) * (1 - u) + w(c[i + 1], fb, 1 - u) * u) / 255
    lat = np.linspace(72, -72, v.shape[0], dtype=f32)[:, None]; v = np.maximum(v - .085 - .20 * np.clip((np.abs(lat) - 18) / 50, 0, 1) ** 1.2, 0) / .62; b = cv2.GaussianBlur(v, (0, 0), 1.0); rl = cv2.Sobel(b, cv2.CV_32F, 1, 0, scale=.125) * .8 - cv2.Sobel(b, cv2.CV_32F, 0, 1, scale=.125) * .5
    return np.dstack([sm(v, .02, .62) ** .8, np.clip(-rl * 5, -.7, 1.0), np.clip(v, 0, 1.2)]).astype(f32)
def at(m, lon, lat): q = 22; return cv2.remap(m, ((lon + 152) * q - .5).astype(f32), ((72 - lat) * q - .5).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
@lru_cache(None)
def sky():
    """stars: many faint, a few bright, true star colours; and a faint band of the Milky Way"""
    g = np.random.default_rng(11); n = 34000; v = g.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; ax = np.array([.55, -.35, .76]); ax /= np.linalg.norm(ax); b = np.abs(v @ ax); keep = g.random(n) < .30 + .70 * np.exp(-(b / .20) ** 2); v = v[keep]; m = .040 * g.random(len(v)) ** (-1 / 1.55); T = g.random(len(v))
    col = np.where((T < .62)[:, None], A(.98, 1.0, 1.02), np.where((T < .84)[:, None], A(.84, .96, 1.10), A(1.22, .95, .68))); return v, np.minimum(m, 2.6).astype(f32), col.astype(f32), ax
def stars(cam, T, sc):
    c, R, U, F, f, cy = cam; v, m, col, ax = sky(); z = v @ F; k = z > .3; x, y = (W / 2 + f * (v[k] @ R) / z[k]) * sc, (cy - f * (v[k] @ U) / z[k]) * sc; w, h = int(W * sc), int(H * sc); ok = (x > 2) & (x < w - 3) & (y > 2) & (y < h - 3); x, y, mm, cc = x[ok], y[ok], m[k][ok], col[k][ok]; i = np.flatnonzero(k)[ok]; mm = mm * (1 + .16 * np.sin(T * (1.3 + i % 7 * .33) + i)); im, big = np.zeros((h, w, 3), f32), np.zeros((h, w, 3), f32); xi, yi = x.astype(int), y.astype(int); fx, fy = x - xi, y - yi
    for ox, oy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)): np.add.at(im, (yi + oy, xi + ox), (mm * ww)[:, None] * cc); np.add.at(big, (yi + oy, xi + ox), (np.maximum(mm - .30, 0) * ww)[:, None] * cc)
    o = cv2.GaussianBlur(im, (0, 0), .72 * sc) * 4.2 * sc ** 2 + cv2.GaussianBlur(big, (0, 0), 1.5 * sc) * 9 * sc ** 2 + cv2.GaussianBlur(big, (0, 0), 7 * sc) * 14 * sc ** 2
    qh, qw = 240, 135; X, Y = np.meshgrid(((np.arange(qw) + .5) * 8 - W / 2) / f, (cy - (np.arange(qh) + .5) * 8) / f); d = F[None, None] + X[..., None] * R + Y[..., None] * U; d /= np.linalg.norm(d, axis=2)[..., None]; a = np.abs(d @ ax); n = S.nz(S.noise(1024, 9, 8), d[..., 0] * 700 + 200, d[..., 1] * 700 + 300) + .7 * S.nz(S.noise(1024, 3.5, 9), d[..., 0] * 700 + 500, d[..., 1] * 700); mw = np.exp(-(a / .20) ** 2) * np.clip(1 + .30 * n, .2, 2.0); mw = cv2.resize(mw.astype(f32), (w, h), interpolation=cv2.INTER_CUBIC); return o + mw[..., None] * A(.0042, .0052, .0080) + A(.0011, .0017, .0034)
def flashes(cam, h, T, sc, w, hh):
    """each real flash as a small soft burst of light, seen through its own cloud"""
    c, R, U, F, f, cy = cam; r = .012; X = S.flashes(); a, b = np.searchsorted(X[:, 0], [h - r, h]); q = X[a:b]; e = L.env((h - q[:, 0]) / r, .26) * L.st(q[:, 3]); la, lo = np.radians(q[:, 1]), np.radians(q[:, 2]); v = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1) * 1.002; u = v - c; z = u @ F; x, y = (W / 2 + f * (u @ R) / z) * sc, (cy - f * (u @ U) / z) * sc; ok = (z > 0) & (((c - v) * v).sum(1) > 0) & (x > 1) & (x < w - 2) & (y > 1) & (y < hh - 2); m = np.zeros((hh, w), f32); xi, yi = x[ok].astype(int), y[ok].astype(int); np.add.at(m, (yi, xi), e[ok].astype(f32))
    dist = np.linalg.norm(c) - 1; s = min(max(1.25, 5.2 / max(dist, .2)), 11) * sc * .62; g1, g2 = cv2.GaussianBlur(m, (0, 0), s * .55), cv2.GaussianBlur(m, (0, 0), s * 2.3); k1 = g1 * (s * .55) ** 2 * 6.28 * .8; k2 = g2 * (s * 2.3) ** 2 * 6.28 * 1.0; return k1 / (1 + .7 * k1), k2 / (1 + .9 * k2)
def render(cam, h, T, sc=1., SS=1.4, cl=1., lk=1.):
    """linear light, W x H x sc"""
    q = 1 / (sc * SS); w, hh = int(W * sc * SS), int(H * sc * SS); c, R, U, F, f, cy = cam; cc = float(c @ c); dist = math.sqrt(cc) - 1; d, nr, b = S.rays(cam, w, hh, q); disc_ = b * b - (cc - 1); hit = (disc_ > 0) & (b < 0); per = np.sqrt(np.maximum(cc - b * b, 1e-9)); t = np.where(hit, -b - np.sqrt(np.maximum(disc_, 0)), np.maximum(-b, 0)); P, rr, lon, lat = S.ll(c, d, t); s = sun(h)
    ed = (per - 1).astype(f32); N = [p / rr for p in P]; mu = sum(N[i] * s[i] for i in range(3)).astype(f32)                     # height of the sun over each point
    day, tw = sm(mu, -.03, .16)[..., None], np.exp(-((mu + .015) / .075) ** 2)[..., None]
    # the edge of the air: a thin bright line, a wide faint veil, sunset where the sun has just gone
    k = max(.0065 * min(1, dist * 1.6), .0016); lim = np.maximum(ed, 0)[..., None]; lit = sm(mu, -.32, .10)[..., None]; air = np.exp(-lim / k) * A(.050, .135, .30) * .85 + np.exp(-lim / (k * 4.2)) * A(.010, .032, .080) + np.exp(-((lim - k * 2.6) / (k * .7)) ** 2) * A(.004, .016, .010)
    gold = np.exp(-((mu + .055) / .055) ** 2)[..., None]; air = air * (1 - .8 * gold) + day * (np.exp(-lim / (k * 1.25)) * A(.45, .95, 1.6) + np.exp(-lim / (k * 4.5)) * A(.04, .16, .40)) + gold * (np.exp(-lim / (k * 1.2)) * A(1.5, .74, .22) + np.exp(-lim / (k * 3.2)) * A(.20, .11, .035)); out = cv2.resize(stars(cam, T, sc), (w, hh), interpolation=cv2.INTER_LINEAR) * np.clip((ed - k * 1.5) / (k * 3), 0, 1)[..., None] + air
    cv_ = np.clip(-sum(d[i] * P[i] for i in range(3)), .03, 1); fp = np.degrees(t * nr / f * q) / np.maximum(cv_, .15) ** .6; fm = float(np.median(fp[hit])); dy, wa, lt, e = S.ground("world", lon, lat, fp)
    if fm < .12:
        x0, x1, y0, y1 = S.BOX["ven"]; m = sm(np.minimum(np.minimum(lon - x0, x1 - lon), np.minimum(lat - y0, y1 - lat)), 0, 1.6).astype(f32) * hit * float(1 - sm(fm, .07, .12)); a_, b_, l_, e_ = S.ground("ven", lon, lat, fp); dy = dy * (1 - m[..., None]) + a_ * m[..., None]; wa, lt, e = wa * (1 - m) + b_ * m, lt * (1 - m) + l_ * m, e * (1 - m) + e_ * m
    g = np.clip(dy, 0, 1) ** 1.75 * 1.15; lum = g.mean(-1, keepdims=True); g = np.maximum(lum + (g - lum) * 1.12, 0)
    if dist < .75:                                                    # the sharp ground, from ten metre pictures, melted into the wide one
        X, Y = (lon - G.LO0) * G.K, (np.degrees(np.arcsinh(np.tan(np.radians(np.clip(lat, -60, 60))))) - G.merc(G.LA0)) * G.K; a0, a1, a2, a3 = G.WIDE; m = sm(np.minimum(np.minimum(X - a0, a1 - X), np.minimum(Y - a2, a3 - 14 - Y)), 0, 150).astype(f32) * hit * float(1 - sm(dist, .45, .75)); ws = G.wide(); lv = np.clip(np.log2(np.maximum(fp * ws[0].shape[1] / 9.0, 1e-3)), 0, 2); g2 = 0
        for i in range(3): g2 = g2 + G.lookw(ws[i], X, Y, cv2.INTER_AREA if i else cv2.INTER_LINEAR).astype(f32) * np.clip(1 - np.abs(lv - i), 0, 1).astype(f32)[..., None]
        g2 = np.clip(g2 / 255, 0, 1) ** 1.9; l2 = g2.mean(-1, keepdims=True); g2 = np.maximum(l2 + (g2 - l2) * .86, 0); m = (m * (1 - .8 * wa))[..., None]; g = g * (1 - m) + g2 * m
    px = np.maximum(fp, 1e-5) * 111000; gx, gy = cv2.Sobel(e.astype(f32), cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(e.astype(f32), cv2.CV_32F, 0, 1, scale=.125); ex = np.clip(3.2 + 8 * sm(np.log2(px / 250), 0, 4), 3.2, 11); sh = np.clip(.5 + np.clip(-(gx * -.62 + gy * .70) / px * ex, -.62, 1.0), .05, 1.6)[..., None]; land = 1 - wa[..., None]; dep = np.clip(-e / 5200, 0, 1)[..., None] ** .7
    moon = np.clip(sum(N[i] * MOON[i] for i in range(3)), 0, 1).astype(f32)[..., None]; hv = [MOON[i] - d[i] for i in range(3)]; hn = np.sqrt(sum(a * a for a in hv)); gl = np.clip(sum(hv[i] * N[i] for i in range(3)) / hn, 0, 1).astype(f32)[..., None]
    nland = (g + .012) * A(.20, .30, .42) * (.34 + .80 * sh) * (.55 + .60 * moon); nsea = (A(.0045, .0150, .0300) * (1 - dep) + A(.0016, .0058, .0150) * dep) * (.7 + .5 * moon) + (gl ** 26) * A(.010, .015, .021); gnd = nland * land + nsea * (1 - land)
    dcol = (g * 1.15 * land + (A(.020, .105, .160) * (1 - dep) + A(.010, .045, .105) * dep) * (1 - land)) * np.clip(mu * 2.2 + .10, 0, 1)[..., None]; gnd = gnd * (1 - day) + dcol * day
    C = at(cloud(int(round(h * 240))), lon, lat); vis = sm(cv_, .05, .22) * sm(np.minimum(lon + 152, 2 - lon), .5, 12); al = (C[..., 0] * .90 * vis * cl)[..., None]; rel = (1 + .95 * C[..., 1:2]); top = np.clip(C[..., 2:3], 0, 1.1)
    f1, f2 = flashes(cam, h, T, sc * SS, w, hh); lt = lt * (1 - day[..., 0]); bl = cv2.GaussianBlur(lt.astype(f32), (0, 0), 2.6 * sc * SS); city = (lt[..., None] * A(1.7, 1.02, .46) * 1.25 + bl[..., None] * A(.60, .30, .11)) * lk; gnd = gnd + city * (1 - al * .82)
    ccol = (A(.030, .040, .056) + A(.105, .132, .168) * top ** 1.3) * rel * (.35 + .85 * moon) * (1 - day) + (A(1.0, .98, .95) * (.35 + .65 * top) * rel * np.clip(mu * 2.6 + .06, 0, 1)[..., None]) * day + A(1.3, .46, .16) * tw * .30 * (.3 + .7 * top) * rel; gnd = gnd * (1 - al) + ccol * al
    # lightning inside the cloud: it lights the cloud's own shape
    gnd = gnd + f2[..., None] * A(.26, .38, .56) * (.28 + .9 * top * rel) * (.4 + .6 * cl) + f1[..., None] * float(.25 + .75 * sm(dist, .15, .7)) * A(1.05, 1.20, 1.45) * (.35 + .6 * top)
    # air over the ground, thicker toward the edge, blue by night and gold at the sunset line
    am = 1 - np.exp(-.026 / np.maximum(cv_, .03))[..., None]; gnd = gnd * (1 - am * .75) + (A(.010, .030, .068) * (1 - day) + A(.26, .48, .90) * day * np.clip(mu * 2.5 + .15, 0, 1)[..., None] + A(.85, .34, .12) * tw * .55) * am; aa = np.clip((1 - per) * f / nr * sc * SS / max(math.sqrt(cc - 1), .05) + .5, 0, 1)[..., None] * (b < 0)[..., None]; out = gnd * aa + out * (1 - aa)
    return cv2.resize(out.astype(f32), (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
if __name__ == "__main__":
    import time
    for i, a in enumerate(sys.argv[2:]): t0 = time.time(); d, la, lo = map(float, a.split(",")); cv2.imwrite(f"{D}/pl_{i}.jpg", G.finish(render(look(la, lo, d), 2.8, i, float(sys.argv[1]), cl=float(sm(d, .22, .7))), 0, float(sys.argv[1]))[..., ::-1]); print(a, round(time.time() - t0, 1), flush=True)
