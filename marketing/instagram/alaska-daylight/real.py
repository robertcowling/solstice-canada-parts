"""The globe in the solstice films' colours: NASA Blue Marble land, blue shimmering sea, coral sunset line, Black Marble city lights, near-black night."""
import os, math, datetime as dt, numpy as np, cv2
from PIL import Image
import film as N, globe as G
from film import A, W, H, SS, ramp, smooth, sun
S01 = lambda x, a, b: float(np.clip((x - a) / (b - a), 0, 1)) ** 2 * (3 - 2 * float(np.clip((x - a) / (b - a), 0, 1)))
D_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sat"); Image.MAX_IMAGE_PIXELS = None
img = lambda n: np.asarray(Image.open(os.path.join(D_, n)).convert("RGB"))
def tex(n, box, lon, lat):
    im = N.cached(n, lambda: img(n)); h, w = im.shape[:2]; x0, y0, x1, y1 = box; x = ((lon - x0) / (x1 - x0) * w - .5).astype(np.float32); y = ((y1 - lat) / (y1 - y0) * h - .5).astype(np.float32)
    m = np.clip(np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)) / 120, 0, 1); return cv2.remap(im, x, y, cv2.INTER_CUBIC if n[0] == "n" else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32), m[..., None]
NA = (-180, 10, -50, 80); WD = (-180, -90, 180, 90); BG0, BG1 = A(20, 17, 34), A(30, 25, 48)
def earth(t, lon0, lat0, R, hours, CY=1000, fine=(), day0=dt.datetime(2026, 12, 21)):
    lon0 = (lon0 + 180) % 360 - 180; w, h = int(W * SS), int(H * SS); r = math.radians; p = r(lat0); c = S01(math.log2(R / 485), 1.5, 4)
    X, Y = np.meshgrid((np.arange(w, dtype=np.float32) + .5 - w / 2) / (R * SS), (CY * SS - np.arange(h, dtype=np.float32) - .5) / (R * SS)); rho = np.hypot(X, Y); k = np.where(rho > .9995, .9995 / np.maximum(rho, 1e-9), 1); X, Y = X * k, Y * k; Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    lat = np.degrees(np.arcsin(np.clip(Z * math.sin(p) + Y * math.cos(p), -1, 1))); lon = (lon0 + np.degrees(np.arctan2(X, Z * math.cos(p) - Y * math.sin(p))) + 180) % 360 - 180
    sla, slo = sun(day0 + dt.timedelta(hours=hours)); la = np.radians(lat); alt = np.degrees(np.arcsin(np.clip(np.sin(la) * math.sin(r(sla)) + np.cos(la) * math.cos(r(sla)) * np.cos(np.radians(lon - slo)), -1, 1))).astype(np.float32)
    ly, lx = np.gradient(cv2.GaussianBlur(alt, (0, 0), 3)); q_ = np.hypot(lx, ly) + 1e-6; lx, ly = lx / q_, ly / q_
    e, _ = N.cached("world", lambda: N.T_("world_z4"))(lon, lat)
    for f_, r0 in fine:
        if R > r0: f, m = N.cached(f_, lambda: N.T_(f_))(lon, lat); m = m * S01(R, r0, r0 * 1.4); e = e * (1 - m) + f * m
    lb = np.clip(e / (16 - 8 * c) + .3, 0, 1).astype(np.float32); land = cv2.GaussianBlur(lb, (0, 0), .55 * SS); q = np.sqrt(np.maximum(e, 0)); gy, gx = np.gradient(cv2.GaussianBlur(q, (0, 0), 1.1 * SS)); gain = .30 * SS / 2 * (1 + .9 * c); ws = np.exp(-((alt - 3) / 14) ** 2)
    sh = np.clip((-gx * .8 - gy * .8) * gain * (1 - ws) - (gx * lx + gy * ly) * gain * 1.8 * ws, -1, 1)
    a, _ = tex("w_jul.jpg", WD, lon, lat); b, m = tex("na_jul.jpg", NA, lon, lat); g = np.clip(a * (1 - m) + b * m, 0, 255) / 255; lake = smooth(g[..., 2] - g[..., 1], .012, .04) * smooth(-g.max(-1), -.30, -.16); g = g ** .72 * 1.12; lum = g.mean(-1, keepdims=True); g = np.clip(lum + (g - lum) * 1.22, 0, 1) * A(1.02, 1.05, .94)      # opened up and a little greener
    df = smooth(alt, -5, 3)[..., None]; D = df[..., 0]; day = np.clip(g * 255 * (1 + .55 * sh[..., None]), 0, 255); ngt = (A(30, 27, 44) + lum * 34) * (1 + .5 * sh[..., None]); lnd = day * df + ngt * (1 - df)
    dep = np.clip(-e, 0, 7000); st = [0, 120, 1200, 3500, 6500]; sd = ramp(dep, st, [(132, 176, 238), (116, 158, 236), (100, 138, 226), (88, 122, 214), (78, 110, 204)]); sn = ramp(dep, st, [(34, 34, 60), (30, 29, 54), (26, 24, 47), (23, 21, 42), (21, 19, 38)])
    lv = max(0., math.log2(R / 485)); l0 = int(lv); fr = S01(lv - l0, .2, .8); hh = 0
    for i, wt in ((l0, 1 - fr), (l0 + 1, fr)):
        if wt < .01: continue
        qk = 1024 / 360 * 9 * 2 ** i; u, v = np.mod(lon * qk, 1024).astype(np.float32), np.mod(-lat * qk, 1024).astype(np.float32); f = lambda n, a_, b_: cv2.remap(n, np.mod(u + a_, 1024), np.mod(v + b_, 1024), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        hh = hh + wt * (f(G.SWELL, -t * 3, t * 2) * .6 + f(G.MID, 311 + t * 6, 97 - t * 4) * .42 + f(G.FINE, 53 - t * 6, 700 + t * 7) * .16)
    ny_, nx_ = np.gradient(hh); nx_, ny_ = -nx_ * SS * .72, -ny_ * SS * .72; inv = 1 / np.sqrt(nx_ ** 2 + ny_ ** 2 + 1); d = np.clip((nx_ * -.24 + ny_ * -.28 + .929) * inv, 0, 1); vis = smooth(Z, .18, .5); twi = np.exp(-((alt + .5) / 5) ** 2)
    sea = (sd * df + sn * (1 - df)) * (1 + .09 * (np.clip(-nx_ - ny_, -1, 1) * vis)[..., None]); sea += ((d ** 60) * vis * (.02 + .20 * D + .5 * twi))[..., None] * A(110, 110, 120); sea += ((d ** 420) * vis * (.03 + .75 * D + .9 * twi))[..., None] * A(235, 240, 255) * (1 - .3 * c)
    near = cv2.GaussianBlur(lb, (0, 0), 5 * SS); sea *= (1 - .22 * near)[..., None]; lm = (land * (1 - lake * smooth(Z, .1, .3)))[..., None]; rgb = sea * (1 - lm) + lnd * lm
    tx = np.clip(1 + .4 * sh[..., None] * lm, .6, 1.35); k2 = (.62 * np.exp(-((alt + 3.6) / 3.4) ** 2))[..., None]; k1 = (.80 * np.exp(-((alt + .3) / 2.0) ** 2))[..., None] * (1 - .25 * lm); rgb = rgb * (1 - k2) + A(150, 58, 92) * tex_(tx) * k2; rgb = rgb * (1 - k1) + np.minimum(A(250, 124, 118) * tx, 255) * k1
    b_ = cv2.GaussianBlur(lb, (0, 0), .7 * SS); edge = np.clip(4 * b_ * (1 - b_), 0, 1) ** 1.6 * smooth(Z, .08, .35); rgb = rgb * (1 - .34 * edge[..., None]) + (A(236, 244, 255) * df + A(120, 116, 160) * (1 - df)) * .34 * edge[..., None]
    L, m = tex("na_night.jpg", NA, lon, lat); l1 = np.clip((L.max(-1) - 95) / 130, 0, 1) * smooth(-alt, 1, 7) * m[..., 0]; gl = cv2.GaussianBlur(l1.astype(np.float32), (0, 0), 3.2 * SS)
    glw, LW = N.cached("lights", N.lights); hL, wL = LW.shape; lw = cv2.remap(LW, ((lon + 180) / 360 * wL - .5).astype(np.float32), ((90 - lat) / 180 * hL - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * smooth(-alt, 1, 7) * (1 - m[..., 0]); l1 = np.maximum(l1, lw)
    for a_, col in ((np.clip(gl * 1.5, 0, .7), A(255, 176, 112)), (np.clip(l1 * 1.15, 0, 1), A(255, 240, 208))): rgb = rgb * (1 - a_[..., None]) + col * a_[..., None]
    rgb *= (.74 + .26 * np.sqrt(Z))[..., None]; lim = ((1 - Z) ** 3.2 * D)[..., None] * .55; rgb = rgb * (1 - lim) + A(150, 190, 255) * lim
    px = (rho - 1) * R; yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]; out = (BG0 * (1 - yy) + BG1 * yy) * np.ones((h, w, 1), np.float32); halo = (np.exp(-np.clip(px, 0, None) / 26) * (.12 + .6 * D))[..., None]; out = out * (1 - halo) + A(120, 160, 245) * halo; disc = np.clip(.5 - px * SS, 0, 1)[..., None]
    out = np.clip(rgb, 0, 255) * disc + out * (1 - disc); im = cv2.resize(out.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    y = np.arange(H, dtype=np.float32); wash = (smooth(-y, -690, -400) * .96 * S01(R, 506, 580))[:, None, None]; im = im * (1 - wash) + BG0 * wash; im += N.cached("grain2", lambda: np.random.default_rng(5).normal(0, 1.6, (H, W, 1)).astype(np.float32))
    def xy(lo, la_):
        a, b = r(la_), r(lo - lon0); z = math.sin(p) * math.sin(a) + math.cos(p) * math.cos(a) * math.cos(b); return W / 2 + R * math.cos(a) * math.sin(b), CY - R * (math.cos(p) * math.sin(a) - math.sin(p) * math.cos(a) * math.cos(b)), z
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGBA"), xy
tex_ = lambda v: v
