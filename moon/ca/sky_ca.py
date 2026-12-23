"""sky_ca.py: the Earth at nightfall, for the Canada film, in an icy teal-blue night: clear daylight to the west, a broad gold, rose and violet dusk, dark blue night with city lights to the east.
Uses ../moonsky.py's textures, Sun and stars. frame(cam, h, T) -> uint8; h = hours after 00:00 GMT 23 December; dim < 1 quietens the ground (for the state map)."""
import math, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import moonsky as S  # noqa: E401,E402
W, H, f32, sm = S.W, S.H, np.float32, S.sm; S.BOX["usa"] = (-128, -64, 22, 52, 64)
def C(*c): return np.array(c, f32)
def frame(cam, h, T, SS=1.25, scale=1., lights=1.):
    c, R, U, F, f, cy = cam; w, hh = int(W * scale * SS), int(H * scale * SS); q = 1 / (scale * SS); sun = S.sun(h).astype(f32)
    X, Y = np.meshgrid(((np.arange(w) + .5) * q - W / 2) / f, (cy - (np.arange(hh) + .5) * q) / f); d = [F[i] + X * R[i] + Y * U[i] for i in range(3)]; nr = np.sqrt(1 + X * X + Y * Y); d = [a / nr for a in d]
    b = sum(d[i] * c[i] for i in range(3)); cc = float(c @ c); disc = b * b - (cc - 1); hit = (disc > 0) & (b < 0); per = np.sqrt(np.maximum(cc - b * b, 1e-9)); t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), -b)
    P = [((c[i] + t * d[i]) / np.where(hit, 1, per)).astype(f32) for i in range(3)]; lat = np.degrees(np.arcsin(np.clip(P[2], -1, 1))).astype(f32); lon = np.degrees(np.arctan2(P[1], P[0])).astype(f32)
    alt = np.degrees(np.arcsin(np.clip(sum(P[i] * sun[i] for i in range(3)), -1, 1))).astype(f32)
    day = sm(alt, -4.5, 6.5)[..., None]; bell = lambda m, s: np.exp(-((alt - m) / s) ** 2)[..., None]
    dusk = C(1.00, .62, .22) * bell(3.2, 3.) * .50 + C(1.00, .30, .30) * bell(-.6, 3.) * .60 + C(.46, .20, .62) * bell(-5., 2.8) * .42
    lim = np.where(b < 0, per - 1, math.sqrt(cc) - 1 + b * .6); yy = np.linspace(0, 1, hh, dtype=f32)[:, None, None]; sky = (C(.003, .014, .034) * (1 - yy) + C(.006, .040, .064) * yy) * np.ones((hh, w, 1), f32)
    e1, e2 = np.exp(-np.maximum(lim, 0) / .010)[..., None], np.exp(-np.maximum(lim, 0) / .05)[..., None]; air = C(.08, .36, .58) * (.16 + .84 * day) + dusk * .75; sky = sky + e1 * air * .85 + e2 * air * .16
    if not hit.all():
        V, mag = S.stars(); z = V @ F; k = z > .2; sx, sy = (W / 2 + f * (V[k] @ R) / z[k]) / q, (cy - f * (V[k] @ U) / z[k]) / q; m2 = mag[k] * (.8 + .2 * np.sin(T * 3 + np.arange(k.sum())))
        ok = (sx > 2) & (sx < w - 3) & (sy > 2) & (sy < hh - 3); st = np.zeros((hh, w), f32); np.add.at(st, (sy[ok].astype(int), sx[ok].astype(int)), np.minimum(m2[ok], 1.4) * SS * SS * 1.7); sky = sky + (cv2.GaussianBlur(st, (0, 0), .62 * SS) * (lim > .012))[..., None] * C(.92, .95, 1.08)
    out = sky
    if hit.any():
        cv = np.clip(-sum(d[i] * P[i] for i in range(3)), .02, 1).astype(f32); fp = (np.degrees(t * nr / f * q) / np.maximum(cv, .15) ** .6).astype(f32); dy, lt, e, _ = S.tex("world").get(lon, lat, fp)
        x0, x1, y0, y1, _q = S.BOX["usa"]; inb = hit & (lon > x0) & (lon < x1) & (lat > y0) & (lat < y1)
        if inb.mean() > .01: a_, b_, h_, m = S.tex("usa").get(lon, lat, fp); m = (m * inb).astype(f32); dy = dy * (1 - m[..., None]) + a_ * m[..., None]; lt = lt * (1 - m) + b_ * m; e = e * (1 - m) + h_ * m
        land = cv2.GaussianBlur(np.clip(e / 14 + .25, 0, 1).astype(f32), (0, 0), .5 * SS)[..., None]; px = np.maximum(fp, 1e-5) * 111000; gx, gy = cv2.Sobel(e, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(e, cv2.CV_32F, 0, 1, scale=.125)
        ex = np.clip(2.5 + 7 * sm(np.log2(px / 250), 0, 4), 2.5, 10); sh = np.clip((gx * .75 + gy * .66) / px * ex * -1.5, -.8, 1.1)[..., None]; lum = dy.mean(-1, keepdims=True); g = np.clip(lum + (dy - lum) * 1.05, 0, 1); gr = np.clip(g[..., 1:2] - np.maximum(g[..., :1], g[..., 2:]), 0, 1); wt = np.clip(gr * 9 + .25, 0, .85); g = np.clip(g * (1 - wt) + lum * C(1.17, 1.03, .74) * wt, 0, 1) ** .84
        dl = g * C(1.20, 1.10, 1.00) * 1.10 * (1 + .75 * sh) + .02; nl = (C(.008, .066, .112) + g * C(.045, .120, .150) * .75) * (1 + .75 * sh)
        shelf = np.exp(-np.clip(-e, 0, None) / 160)[..., None]; ds, ns = C(.05, .20, .42) + C(.05, .16, .19) * shelf, C(.002, .022, .044) + C(.003, .020, .030) * shelf
        gnd = (nl * land + ns * (1 - land)) * (1 - day) + (dl * land + ds * (1 - land)) * day; gold = C(1.00, .62, .22) * bell(3.2, 3.) * .50 * (1 - land); gnd = gnd * (1 - .30 * bell(0, 5) - .42 * bell(3.2, 3.4) * (1 - land)) + (dusk - gold * .55) * (.34 + .55 * land * (.35 + g) + .14 * (1 - land))
        co = cv2.GaussianBlur(land, (0, 0), 1.1 * SS); gnd = gnd + (4 * co * (1 - co))[..., None] * C(.08, .28, .36) * .30 * (1 - day)      # a thread of light keeps the shore readable at night
        tw = 1 + .22 * S.nz(S.noise(2.2, 21), lon * 40 + T * 5, lat * 40 - T * 4)[..., None]; on = (1 - sm(alt, -8.5, -2.5))[..., None] * lights; bl, bb = cv2.GaussianBlur(lt, (0, 0), 2.4 * SS)[..., None], cv2.GaussianBlur(lt, (0, 0), 8 * SS)[..., None]
        gnd = gnd + (lt[..., None] * C(1.55, 1.12, .58) * tw + bl * C(.62, .40, .18) + bb * C(.34, .20, .08)) * on * .92
        am = (1 - np.exp(-.030 / np.maximum(cv, .03)))[..., None]; gnd = gnd * (1 - am * .65) + (C(.10, .38, .56) * (.10 + .90 * day) + dusk * .5) * am
        aa = np.clip((1 - per) * f / nr * scale * SS / max(math.sqrt(cc - 1), .05) + .5, 0, 1)[..., None] * (b < 0)[..., None]; out = gnd * aa + sky * (1 - aa)
    im = cv2.resize(out.astype(f32), (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA); br = np.maximum(im - .80, 0); im = im + cv2.GaussianBlur(br, (0, 0), 6 * scale) * .40 + cv2.GaussianBlur(br, (0, 0), 28 * scale) * .22
    im = np.clip(1 - np.exp(-im * 1.75), 0, 1) ** (1 / 1.75); im = np.clip(im - .045 * (1 - im) ** 3, 0, 1); im = im + np.random.default_rng(int(T * 30) + 1).normal(0, .006, im.shape[:2])[..., None].astype(f32); return np.clip(im * 255, 0, 255).astype(np.uint8)
