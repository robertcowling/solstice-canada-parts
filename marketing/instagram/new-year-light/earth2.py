"""Second globe engine for the pastel films: clear coastlines, relief lit by the real sun, a glowing edge of night, real-looking fireworks."""
import math, datetime as dt, numpy as np, cv2
from PIL import Image
import globe as G
from globe import A, ramp, smooth, sun
import film as N
W, H, SS = 1080, 1920, 1.5; ZGOLD = (255, 206, 112); ZSEA = None; ZLAND, ZWAT, ZDAY, ZLINE = .80, .46, .72, .10      # film6 turns these up
S01 = lambda x, a, b: float(smooth(x, a, b))
def earth(t, lon0, lat0, R, hours, CY=1000, fine=(), light=None, band=1., day0=dt.datetime(2026, 12, 31), zones=None):
    lon0 = (lon0 + 180) % 360 - 180; w, h = int(W * SS), int(H * SS); r = math.radians; p = r(lat0); c = S01(math.log2(R / 485), 1.5, 4)
    X, Y = np.meshgrid((np.arange(w, dtype=np.float32) + .5 - w / 2) / (R * SS), (CY * SS - np.arange(h, dtype=np.float32) - .5) / (R * SS))
    rho = np.hypot(X, Y); k = np.where(rho > .9995, .9995 / np.maximum(rho, 1e-9), 1); X, Y = X * k, Y * k; Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    lat = np.degrees(np.arcsin(np.clip(Z * math.sin(p) + Y * math.cos(p), -1, 1))); lon = (lon0 + np.degrees(np.arctan2(X, Z * math.cos(p) - Y * math.sin(p))) + 180) % 360 - 180
    sla, slo = sun(day0 + dt.timedelta(hours=hours)); la = np.radians(lat)
    alt = np.degrees(np.arcsin(np.clip(np.sin(la) * math.sin(r(sla)) + np.cos(la) * math.cos(r(sla)) * np.cos(np.radians(lon - slo)), -1, 1))).astype(np.float32)
    ly, lx = np.gradient(cv2.GaussianBlur(alt, (0, 0), 3)); q_ = np.hypot(lx, ly) + 1e-6; lx, ly = lx / q_, ly / q_
    if light is not None: alt = light(lat).astype(np.float32)
    e, _ = N.cached("world", lambda: N.T_("world_z4"))(lon, lat)
    for f_, r0 in fine:
        if R > r0: f, m = N.cached(f_, lambda: N.T_(f_))(lon, lat); m = m * S01(R, r0, r0 * 2); e = e * (1 - m) + f * m
    lb = np.where(lat < -84.5, 1, np.clip(e / (16 - 8 * c) + .3, 0, 1)).astype(np.float32); land = cv2.GaussianBlur(lb, (0, 0), .55 * SS)
    el = np.maximum(e, 0); q = np.sqrt(el); gy, gx = np.gradient(cv2.GaussianBlur(q, (0, 0), 1.2 * SS)); gain = .42 * SS / 2 * (1 + .9 * c)
    ws = np.exp(-((alt - 3) / 16) ** 2) if light is None else 0 * alt
    sh = np.clip((-gx * .8 - gy * .8) * gain * (1 - ws) - (gx * lx + gy * ly) * gain * 1.9 * ws, -1, 1)                       # low sun: long light and shadow
    day = ramp(q, [0, 12, 25, 42, 62, 80], [(248, 128, 132), (252, 148, 126), (255, 176, 128), (255, 204, 148), (255, 230, 196), (255, 247, 236)])
    ngt = ramp(q, [0, 25, 50, 80], [(186, 172, 236), (200, 188, 242), (220, 210, 248), (242, 236, 255)])
    ice = np.clip(smooth(-lat, 63, 67) + smooth(lat, 60, 62) * ((lon > -60) & (lon < -18)), 0, 1)[..., None]; day = day * (1 - ice) + A(255, 240, 236) * ice; ngt = ngt * (1 - ice) + A(214, 212, 248) * ice
    df = smooth(alt, -7, 5)[..., None]; D = df[..., 0]; lnd = np.clip(day * (1 + .5 * sh[..., None]), 0, 255) * df + np.clip(ngt * (1 + .55 * sh[..., None]), 0, 255) * (1 - df)
    dep = np.clip(-e, 0, 7000); st = [0, 150, 1500, 4000, 6500]
    sd = ramp(dep, st, [(240, 186, 214), (234, 174, 212), (222, 156, 210), (204, 138, 206), (182, 122, 202)]); sn = ramp(dep, st, [(118, 126, 212), (110, 118, 207), (98, 107, 199), (88, 97, 190), (78, 87, 179)])
    lv = max(0., math.log2(R / 485)); l0 = int(lv); fr = S01(lv - l0, .2, .8); hh = 0
    for i, wt in ((l0, 1 - fr), (l0 + 1, fr)):
        if wt < .01: continue
        qk = 1024 / 360 * 9 * 2 ** i; u, v = np.mod(lon * qk, 1024).astype(np.float32), np.mod(-lat * qk, 1024).astype(np.float32)
        f = lambda n, a, b: cv2.remap(n, np.mod(u + a, 1024), np.mod(v + b, 1024), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        hh = hh + wt * (f(G.SWELL, -t * 3, t * 2) * .6 + f(G.MID, 311 + t * 6, 97 - t * 4) * .42 + f(G.FINE, 53 - t * 6, 700 + t * 7) * .16)
    ny_, nx_ = np.gradient(hh); nx_, ny_ = -nx_ * SS * .72, -ny_ * SS * .72; inv = 1 / np.sqrt(nx_ ** 2 + ny_ ** 2 + 1); d = np.clip((nx_ * -.24 + ny_ * -.28 + .929) * inv, 0, 1)
    vis = smooth(Z, .18, .5); twi = np.exp(-((alt + .5) / 7.5) ** 2) * band; sea = (sd * df + sn * (1 - df)) * (1 + .08 * (np.clip(-nx_ - ny_, -1, 1) * vis)[..., None])
    sea += ((d ** 60) * vis * (.08 + .2 * D + .7 * twi))[..., None] * A(130, 90, 76) * (1 - .5 * c); sea += ((d ** 420) * vis * (.18 + .7 * D + 1.2 * twi))[..., None] * A(255, 232, 206) * (1 - .35 * c)
    sx, sy = (np.arange(w) / w - .5)[None], (np.arange(h) / h - .5)[:, None]; path = np.exp(-(((sx - .06) / .16) ** 2 + ((sy - .08) / .2) ** 2)); sea += ((d ** 130) * path)[..., None] * (A(230, 200, 236) * (1 - df) + A(255, 244, 226) * df) * .45
    # land lifted off the sea: a soft shadow on the water, then a clean bright coastline
    near = cv2.GaussianBlur(lb, (0, 0), 5 * SS); sea *= (1 - .26 * near)[..., None]; lm = land[..., None]; rgb = sea * (1 - lm) + lnd * lm
    T = band * 1.; k1 = (.90 * T * np.exp(-((alt - 1.5) / 4.2) ** 2))[..., None]; k2 = (.74 * T * np.exp(-((alt + 6) / 5.0) ** 2))[..., None]; tex = np.clip(1 + .1 * lm + .5 * sh[..., None] * lm, .55, 1.35)
    if c > 0: fz = S01(R, 6000, 16000); k1, k2 = k1 * (1 - .3 * c) * (1 - .62 * fz), k2 * (1 - .3 * c) * (1 - .4 * fz)
    rgb = rgb * (1 - k2) + A(255, 84, 150) * tex * k2; rgb = rgb * (1 - k1) + np.minimum(A(255, 186, 104) * tex, 255) * k1
    if zones is not None:                                                                                                     # time zones light up as midnight reaches them and stay lit
        ids, mid = N.cached("zones", lambda: (lambda z: (z["ids"], z["mid"]))(np.load(N.os.path.join(N.HERE, "zones", "zones.npz")))); hz, wz = ids.shape; on, fl, k = zones(mid)
        zi = cv2.remap(ids, np.mod((lon + 180) / 360 * wz, wz - 1).astype(np.float32), np.clip((90 - lat) / 180 * hz, 0, hz - 1).astype(np.float32), cv2.INTER_NEAREST); s_, f_ = (cv2.GaussianBlur(np.asarray(q, np.float32)[zi], (0, 0), 1.3 * SS) for q in (on, fl)); nt = 1 - ZDAY * D
        a = (k * nt * ((ZLAND * s_ + (.98 - ZLAND) * f_) * land + (ZWAT * s_ + (.80 - ZWAT) * f_) * (1 - land)))[..., None]; gold = A(*ZGOLD) * tex * lm + (A(*(ZSEA or (166, 134, 226))) * (1 - f_[..., None]) + A(255, 186, 150) * f_[..., None]) * (1 - lm); rgb = rgb * (1 - a) + np.minimum(gold, 255) * a
        e3 = np.ones((3, 3), np.uint8); ln = cv2.GaussianBlur((cv2.dilate(zi, e3) != cv2.erode(zi, e3)).astype(np.float32), (0, 0), .9 * SS) * smooth(Z, .1, .4) * k; ln = np.clip(ln * (2.2 * cv2.dilate(f_, e3) + ZLINE), 0, .95)[..., None]; rgb = rgb * (1 - ln) + A(255, 246, 214) * ln
    b = cv2.GaussianBlur(lb, (0, 0), .85 * SS); edge = np.clip(4 * b * (1 - b), 0, 1) ** 1.3 * smooth(Z, .08, .35); ec = (A(255, 250, 240) * df + A(232, 228, 255) * (1 - df)); rgb = rgb * (1 - .82 * edge[..., None]) + ec * .82 * edge[..., None]
    glow, L = N.cached("lights", N.lights); hL, wL = L.shape; mx, my = ((lon + 180) / 360 * wL - .5).astype(np.float32), ((90 - lat) / 180 * hL - .5).astype(np.float32); nk = smooth(-alt, 1, 9)
    for im, g_, col in ((glow, 1.7, A(255, 128, 104)), (L, 1.15, A(255, 228, 150))):
        a = np.clip(cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * g_ * nk, 0, 1)[..., None] * (1 - ice); rgb = rgb * (1 - a) + col * a
    rgb *= (.80 + .20 * np.sqrt(Z))[..., None]; px = (rho - 1) * R; yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]; out = (A(253, 214, 226) * (1 - yy) + A(255, 230, 208) * yy) * np.ones((h, w, 1), np.float32)
    halo = np.exp(-np.clip(px, 0, None) / 34)[..., None]; out = out * (1 - .75 * halo) + A(255, 250, 244) * .75 * halo; disc = np.clip(.5 - px * SS, 0, 1)[..., None]
    if band > 0 and c < 1:                                                                                                    # light spilling along the edge of night
        s = cv2.resize((np.exp(-((alt - 0) / 3.2) ** 2) * disc[..., 0]).astype(np.float32), (w // 6, h // 6), interpolation=cv2.INTER_AREA); s = cv2.resize(cv2.GaussianBlur(s, (0, 0), 7) + .8 * cv2.GaussianBlur(s, (0, 0), 20), (w, h))[..., None] * (1 - c) * band
        rgb = 255 - (255 - np.clip(rgb, 0, 255)) * (1 - np.clip(s * A(255, 170, 110) / 255 * .62, 0, .9)); out = 255 - (255 - out) * (1 - np.clip(s * A(255, 214, 150) / 255 * .8, 0, .9))
    out = np.clip(rgb, 0, 255) * disc + out * (1 - disc); im = cv2.resize(out.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    y = np.arange(H, dtype=np.float32); wash = smooth(-y, -730, -430) * .97 * S01(R, 506, 580); wash = wash[:, None, None]; im = im * (1 - wash) + A(254, 220, 224) * wash
    im *= 1 + N.cached("grain", lambda: np.random.default_rng(5).normal(0, .012, (H, W, 1)).astype(np.float32))
    def xy(lo, la_):
        a, b = r(la_), r(lo - lon0); z = math.sin(p) * math.sin(a) + math.cos(p) * math.cos(a) * math.cos(b)
        return W / 2 + R * math.cos(a) * math.sin(b), CY - R * (math.cos(p) * math.sin(a) - math.sin(p) * math.cos(a) * math.cos(b)), z
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGBA"), xy

PAL = [((255, 196, 92), (255, 240, 200)), ((255, 92, 150), (255, 206, 220)), ((255, 244, 226), (255, 255, 255)), ((255, 138, 96), (255, 222, 180)), ((196, 168, 255), (240, 230, 255))]
def fireworks(im, shells):
    """shells: (x, y, age, seed, radius). Sparks fly out in 3D, slow in the air, fall and glitter; light is added, not painted."""
    cv = np.zeros((H, W, 3), np.uint8); hit = False
    for x, y, a, seed, rad in shells:
        if not -.45 < a < 2.1: continue
        hit = True; rng = np.random.default_rng(seed); col, hot = (np.array(c, np.float32) for c in PAL[seed % len(PAL)]); P = lambda u, v: (int(u * 16), int(v * 16))
        if a < 0:
            f = (a + .45) / .45; y0 = y + rad * 1.7; y1 = y0 + (y - y0) * (1 - (1 - f) ** 2); y2 = y0 + (y - y0) * (1 - (1 - max(0, f - .22)) ** 2); cv2.line(cv, P(x, y2), P(x, y1), tuple(map(int, hot * .8)), max(1, int(rad / 60)), cv2.LINE_AA, 4); continue
        n = int(np.clip(rad * .8, 34, 120)); v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; sp = rng.uniform(.82, 1.04, n); life = rng.uniform(1.25, 1.95, n); tw = rng.uniform(0, 6.3, n)
        pos = lambda s: (x + rad * v[:, 0] * sp * (1 - np.exp(-3.1 * s)), y + rad * v[:, 1] * sp * (1 - np.exp(-3.1 * s)) + rad * .30 * s * s)
        seg = [pos(max(0, a - .05 * j)) for j in range(7)]; th = max(1, int(round(rad / 75)))
        for i in range(n):
            f = 1 - a / life[i]
            if f <= 0: continue
            br = f ** .7 * min(1, .2 + a * 3) * (1 if a < .8 else .55 + .45 * math.sin(26 * a + tw[i])); base = hot * max(0, 1 - a * 1.6) + col * min(1, a * 1.6)
            for j in range(5, -1, -1): cv2.line(cv, P(seg[j + 1][0][i], seg[j + 1][1][i]), P(seg[j][0][i], seg[j][1][i]), tuple(map(int, np.clip(base * br * (1 - j / 6.5) ** 1.4, 0, 255))), th, cv2.LINE_AA, 4)
            cv2.circle(cv, P(seg[0][0][i], seg[0][1][i]), int(max(1.1, rad / 62) * 16), tuple(map(int, np.clip(hot * br, 0, 255))), -1, cv2.LINE_AA, 4)
        if a < .1: cv2.circle(cv, P(x, y), int(rad * .05 * 16), (255, 246, 220), -1, cv2.LINE_AA, 4)
    if not hit: return im
    g = cv.astype(np.float32); s = cv2.resize(g, (W // 3, H // 3), interpolation=cv2.INTER_AREA); g = g + cv2.resize(cv2.GaussianBlur(s, (0, 0), 2.2) * 1.2 + cv2.GaussianBlur(s, (0, 0), 9) * .9, (W, H)); b = np.asarray(im.convert("RGB"), np.float32)
    return Image.fromarray((255 - (255 - b) * (1 - np.clip(g / 255, 0, 1))).astype(np.uint8)).convert("RGBA")
def show(x, y, t, t0, seed, rad, n=5, gap=.42, spread=1.):
    rng = np.random.default_rng(seed + 100); return [(x + rng.uniform(-1.25, 1.25) * rad * spread * (k > 0), y - rad * rng.uniform(.5, 1.9) * (k > 0) - rad * .5, t - t0 - k * gap, seed + k * 3 + k, rad * rng.uniform(.8, 1.15)) for k in range(n)]
