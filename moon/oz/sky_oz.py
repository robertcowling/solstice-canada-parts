"""sky_oz.py: the Earth at nightfall, for the Australia film, in an icy teal-blue night: clear daylight to the west, a broad gold, rose and violet dusk, dark blue night with city lights to the east.
Uses ../moonsky.py's textures, Sun and stars. frame(cam, h, T) -> uint8; h = hours after 00:00 GMT 23 December; dim < 1 quietens the ground (for the state map)."""
import math, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import moonsky as S  # noqa: E401,E402
W, H, f32, sm = S.W, S.H, np.float32, S.sm; S.BOX["oz"] = (106, 164, -50, -2, 56)
def C(*c): return np.array(c, f32)
def frame(cam, h, T, SS=1.25, scale=1., lights=1.):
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
        inb = hit & (lon > 106) & (lon < 164) & (lat > -50) & (lat < -2); a_, b_, h_, m = S.tex("oz").get(lon, lat, fp); m = (m * inb).astype(f32); dy = dy * (1 - m[..., None]) + a_ * m[..., None]; lt = lt * (1 - m) + b_ * m; e = e * (1 - m) + h_ * m; e = np.where((lon > 134) & (lon < 143) & (lat > -31.6) & (lat < -25), np.maximum(e, 8), e).astype(f32)          # Lake Eyre lies below the sea, but it is land
        land = cv2.GaussianBlur(np.clip(e / 14 + .25, 0, 1).astype(f32), (0, 0), .5 * SS)[..., None]; px = np.maximum(fp, 1e-5) * 111000
        # relief: fine ridges over broad shapes, lit from the west and a little north, as the low Sun does here
        def lit(a, k, ): gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=.125); return (gx * .88 + gy * .42) / px * k
        up = np.maximum(e, 0); fine, wide = lit(up, 15), lit(cv2.GaussianBlur(up, (0, 0), 4 * SS), 26); sh = fine + wide * .8; sh = (sh / np.sqrt(1 + (sh / .95) ** 2))[..., None] * land; sea = lit(np.minimum(e, 0), 5); sea = (sea / np.sqrt(1 + (sea / .5) ** 2))[..., None] * (1 - land)
        lum = dy.mean(-1, keepdims=True); g = np.clip(lum + (dy - lum) * 1.75, 0, 1) ** .80; dry = np.clip((g[..., :1] - g[..., 1:2]) * 7 - .15, 0, 1); g = g * (1 - dry) * C(.74, .86, .62) + g ** 1.45 * dry * C(1.16, .73, .56); hi = sm(e, 1800, 4600)[..., None]; snow = sm(lum[..., 0], .50, .80)[..., None] * hi
        dl = g * C(1.12, 1.03, .92) * .90 * (1 + .95 * sh) + .012; dl = dl * (1 - snow) + C(1.0, .98, .96) * (1.02 + .55 * sh) * snow
        nl = (C(.012, .034, .078) + g * C(.150, .150, .230) * .85) * (1 + 1.0 * sh); nl = nl * (1 - snow) + C(.22, .34, .56) * (.80 + .85 * sh) * snow              # moonlit, not murky: the ground keeps its own colours, cooled
        depth = np.exp(-np.clip(-e, 0, None) / 240)[..., None]; deep = np.exp(-np.clip(-e, 0, None) / 2300)[..., None]
        ds = (C(.004, .058, .120) + C(.004, .070, .085) * deep + C(.040, .270, .235) * depth) * (1 + .55 * sea); ns = (C(.003, .028, .054) + C(.003, .032, .044) * deep + C(.006, .075, .078) * depth) * (1 + .7 * sea)
        gnd = (nl * land + ns * (1 - land)) * (1 - day) + (dl * land + ds * (1 - land)) * day
        # dusk: on land it colours the ground and catches the slopes that face the Sun; on the sea it lies as a soft, moving sheen
        catch = np.clip(.55 + 1.25 * sh, 0, 1.9); gnd = gnd * (1 - land * .34 * bell(-1.5, 5.) - (1 - land) * .30 * bell(0, 6)); gnd = gnd + dusk * land * (.12 + .95 * g + .45 * snow) * catch
        n1, n2 = S.nz(S.noise(4., 21), lon * 22 + T * 3.0, lat * 34 - T * 2.0), S.nz(S.noise(9., 22), lon * 14 - T * 2.2, lat * 26 + T * 1.6); shim = np.clip(1 + .045 * n1 + .075 * n2, .7, 1.4)[..., None]; gnd = gnd + (1 - land) * dusk * C(.92, .62, .74) * (.40 + .10 * depth) * shim
        gnd = gnd + (1 - land) * C(.10, .20, .30) * np.clip(n1 * n2 * .5, 0, 1)[..., None] ** 1.5 * .03 * (.3 + .7 * day)
        glow = bell(-1.0, 4.5) * hi * np.clip(sh, 0, 1); gnd = gnd + C(1.0, .46, .24) * glow * .55                                                                      # last light on the high snow
        co = cv2.GaussianBlur(land, (0, 0), 1.1 * SS); gnd = gnd + (4 * co * (1 - co))[..., None] * C(.10, .32, .40) * .26 * (1 - day)
        tw = 1 + .16 * S.nz(S.noise(2.2, 21), lon * 40 + T * 5, lat * 40 - T * 4)[..., None]; on = (1 - sm(alt, -13.5, -6.5))[..., None] * lights; l2 = lt ** 1.15; b1, b2, b3 = (cv2.GaussianBlur(l2, (0, 0), k * SS)[..., None] for k in (1.3, 5, 17))
        gnd = gnd + (l2[..., None] * C(1.75, 1.36, .78) * tw + b1 * C(.80, .50, .20) + b2 * C(.46, .23, .07) + b3 * C(.34, .15, .04)) * on * .95
        am = (1 - np.exp(-.030 / np.maximum(cv, .03)))[..., None]; gnd = gnd * (1 - am * .65) + (C(.10, .38, .56) * (.10 + .90 * day) + dusk * .5) * am
        aa = np.clip((1 - per) * f / nr * scale * SS / max(math.sqrt(cc - 1), .05) + .5, 0, 1)[..., None] * (b < 0)[..., None]; out = gnd * aa + sky * (1 - aa)
    im = cv2.resize(out.astype(f32), (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA); br = np.maximum(im - .80, 0); im = im + cv2.GaussianBlur(br, (0, 0), 6 * scale) * .40 + cv2.GaussianBlur(br, (0, 0), 28 * scale) * .22
    im = np.clip(1 - np.exp(-im * 1.75), 0, 1) ** (1 / 1.75); im = np.clip(im - .045 * (1 - im) ** 3, 0, 1); im = im + np.random.default_rng(int(T * 30) + 1).normal(0, .006, im.shape[:2])[..., None].astype(f32); return np.clip(im * 255, 0, 255).astype(np.uint8)
