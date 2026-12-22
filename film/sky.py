"""sky.py: the Earth on New Year's Eve, in real perspective. NASA city lights and Blue Marble, terrain relief, the real sun, sea under moonlight, stars.
Places that have reached 2027 glow gold. frame(cam, hours, T, front) -> uint8, and project() for labels."""
import math, os, datetime as dt
from functools import lru_cache
import cv2, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data"); W, H = 1080, 1920; r = math.radians; f32 = np.float32
A3 = lambda *c: np.array(c, f32)
from fetch import BOX
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def pt(la, lo): return np.array([math.cos(r(la)) * math.cos(r(lo)), math.cos(r(la)) * math.sin(r(lo)), math.sin(r(la))])
def enu(la, lo): return np.array([-math.sin(r(lo)), math.cos(r(lo)), 0]), np.array([-math.sin(r(la)) * math.cos(r(lo)), -math.sin(r(la)) * math.sin(r(lo)), math.cos(r(la))]), pt(la, lo)
def orbit(la, lo, head, tilt, dist, fov=36, cy=1040):
    e, n, u = enu(la, lo); fw = e * math.sin(r(head)) + n * math.cos(r(head)); c = u + dist * (math.cos(r(tilt)) * u - math.sin(r(tilt)) * fw); F = u - c; F /= np.linalg.norm(F); up = fw if tilt < 1 else u; R = np.cross(F, up); R /= np.linalg.norm(R)
    return c, R, np.cross(R, F), F, W / 2 / math.tan(r(fov / 2)), cy
def project(cam, v):
    c, R, U, F, f, cy = cam; q = v - c; z = q @ F; return W / 2 + f * (q @ R) / z, cy - f * (q @ U) / z, bool(z > 0 and (c - v) @ v > 0)
def sun(h):
    """Unit vector to the sun, h hours after 00:00 GMT 31 December 2026 (NOAA)."""
    jc = ((dt.date(2026, 12, 31) - dt.date(2000, 1, 1)).days + h / 24 - .5) / 36525; L0 = (280.46646 + jc * 36000.76983) % 360; M = 357.52911 + jc * 35999.05029; e = .016708634
    C = math.sin(r(M)) * 1.914602 + math.sin(r(2 * M)) * .019993; lam = L0 + C - .00569; eps = 23.436; dec = math.asin(math.sin(r(eps)) * math.sin(r(lam))); y = math.tan(r(eps / 2)) ** 2
    eq = 4 * math.degrees(y * math.sin(2 * r(L0)) - 2 * e * math.sin(r(M)) + 4 * e * y * math.sin(r(M)) * math.cos(2 * r(L0))); lon = r(180 - ((h % 24) * 60 + eq) / 4); return np.array([math.cos(dec) * math.cos(lon), math.cos(dec) * math.sin(lon), math.sin(dec)])
@lru_cache(None)
def pic(p): return np.asarray(Image.open(f"{D}/{p}.jpg"))
AT = (-157.625, -157.115, 1.655, 2.105)
def clouds(lon, lat, T, fp):
    c = pic("clouds"); hh, ww = c.shape; x, y = lambda o: (((lon + o + 180) % 360) / 360 * ww - .5).astype(f32), ((90 - lat) / 180 * hh - .5).astype(f32); return cv2.remap(cmip(fp), x(T * .012), y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f32) / 255
@lru_cache(None)
def cblur(k): return cv2.GaussianBlur(pic("clouds"), (0, 0), k)
def cmip(fp): k = fp / (360 / 8192); return pic("clouds") if k < 1.4 else cblur(round(k * .45 * 2) / 2 or .5)
class Tex:
    """One box of the Earth with mip levels: day colour, lights, relief."""
    def __init__(s, k):
        x0, x1, y0, y1, q = BOX[k]; s.k, s.x0, s.x1, s.y0, s.y1, s.q = k, x0, x1, y0, y1, q; rd = lambda d: np.asarray(Image.open(f"{D}/{d}/{k}.jpg").convert("RGB")); day, ngt = rd("day"), rd("night"); s.q = day.shape[1] / (x1 - x0)
        lg = np.clip((ngt.astype(f32).max(-1) - 78) / 150, 0, 1) ** 1.25; h = np.load(f"{D}/h_{k}.npz")["h"].astype(f32); s.hq = h.shape[1] / (x1 - x0); s.h = h; s.lv = []
        for i in range(6 if k != "world" else 4):
            s.lv.append((day, (lg * 255).astype(np.uint8))); sz = (day.shape[1] // 2, day.shape[0] // 2); day = cv2.resize(day, sz, interpolation=cv2.INTER_AREA); lg = cv2.resize(lg, sz, interpolation=cv2.INTER_AREA)
    def get(s, lon, lat, fp):
        """day, lights, height, weight. fp: degrees per pixel."""
        L = np.clip(np.log2(np.maximum(fp * s.q, 1e-3)), 0, len(s.lv) - 1); day = lt = 0
        for i, (a, b) in enumerate(s.lv):
            w = np.clip(1 - np.abs(L - i), 0, 1).astype(f32)
            if w.max() <= 0: continue
            q = s.q / 2 ** i; x, y = ((lon - s.x0) * q - .5).astype(f32), ((s.y1 - lat) * q - .5).astype(f32); m = cv2.BORDER_REPLICATE; day = day + cv2.remap(a, x, y, cv2.INTER_LINEAR, borderMode=m).astype(f32) * w[..., None]; lt = lt + cv2.remap(b, x, y, cv2.INTER_LINEAR, borderMode=m).astype(f32) * w
        h = cv2.remap(s.h, ((lon - s.x0) * s.hq - .5).astype(f32), ((s.y1 - lat) * s.hq - .5).astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        b = 1 if s.k == "world" else sm(np.minimum(np.minimum(lon - s.x0, s.x1 - lon), np.minimum(lat - s.y0, s.y1 - lat)), 0, .06 * (s.x1 - s.x0)); return day / 255, lt / 255, h, b
@lru_cache(None)
def tex(k): return Tex(k)
@lru_cache(None)
def zones(): z = np.load(os.path.join(HERE, "zones.npz")); return z["ids"], z["mid"]
@lru_cache(None)
def noise(s, seed):
    n = np.random.default_rng(seed).standard_normal((1024, 1024)).astype(f32); k = np.hypot(np.fft.fftfreq(1024)[:, None], np.fft.rfftfreq(1024)[None]); a = np.fft.irfft2(np.fft.rfft2(n) * np.exp(-(k * s * 6.283) ** 2 / 2) * (1 - np.exp(-(k * s * 25) ** 2 / 2))); return (a / a.std()).astype(f32)
def nz(n, u, v): return cv2.remap(n, (u % 1024).astype(f32), (v % 1024).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
@lru_cache(None)
def stars():
    g = np.random.default_rng(12); v = g.normal(size=(5200, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; return v, g.pareto(2.2, 5200) * .16 + .06
def frame(cam, hours, T, arrive=None, SS=1.5, scale=1.0, gold=1.0):
    """arrive(mid) -> (0..1 how far each zone is into 2027, 0..1 flash as it arrives)."""
    c, R, U, F, f, cy = cam; w, h = int(W * scale * SS), int(H * scale * SS); q = 1 / (scale * SS); S = sun(hours).astype(f32); X, Y = np.meshgrid(((np.arange(w) + .5) * q - W / 2) / f, (cy - (np.arange(h) + .5) * q) / f)
    d = [F[i] + X * R[i] + Y * U[i] for i in range(3)]; nr = np.sqrt(1 + X * X + Y * Y); d = [a / nr for a in d]; b = sum(d[i] * c[i] for i in range(3)); cc = float(c @ c); disc = b * b - (cc - 1); hit = (disc > 0) & (b < 0); per = np.sqrt(np.maximum(cc - b * b, 1e-9)); t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), -b)
    P = [(c[i] + t * d[i]) / np.where(hit, 1, per) for i in range(3)]; lat = np.degrees(np.arcsin(np.clip(P[2], -1, 1))).astype(f32); lon = np.degrees(np.arctan2(P[1], P[0])).astype(f32); P = [a.astype(f32) for a in P]; d = [a.astype(f32) for a in d]; t, per, b, nr = t.astype(f32), per.astype(f32), b.astype(f32), nr.astype(f32); alt = np.degrees(np.arcsin(np.clip(sum(P[i] * S[i] for i in range(3)), -1, 1))).astype(f32)
    # sky: deep blue, stars, and the thin line of air, lit where the sun is not far off
    lim = np.where(b < 0, per - 1, math.sqrt(cc) - 1 + b * .6); yy = np.linspace(0, 1, h, dtype=f32)[:, None]; sky = (A3(.016, .020, .052) * (1 - yy)[..., None] + A3(.030, .032, .085) * yy[..., None]) * np.ones((h, w, 1), f32)
    air = np.exp(-np.maximum(lim, 0) / .010)[..., None]; day = sm(alt, -9, 6)[..., None]; dusk = np.exp(-((alt + 3) / 4.2) ** 2)[..., None]; sky = sky + air * (A3(.10, .20, .52) * .8 + A3(.35, .62, 1.05) * day + A3(1.0, .42, .28) * dusk * .8) + np.exp(-np.maximum(lim, 0) / .045)[..., None] * (A3(.03, .06, .17) + A3(.10, .20, .42) * day)
    if not hit.all():
        V, mag = stars(); z = V @ F; k = z > .2; sx = (W / 2 + f * (V[k] @ R) / z[k]) / q; sy = (cy - f * (V[k] @ U) / z[k]) / q; m2 = mag[k] * (.8 + .2 * np.sin(T * 3 + np.arange(k.sum()))); ok = (sx > 2) & (sx < w - 3) & (sy > 2) & (sy < h - 3); st = np.zeros((h, w), f32); np.add.at(st, (sy[ok].astype(int), sx[ok].astype(int)), np.minimum(m2[ok], 1.6) * SS * SS * 2.2); st = cv2.GaussianBlur(st, (0, 0), .62 * SS); sky = sky + (st * (lim > .012))[..., None] * A3(.9, .95, 1.1)
    out = sky
    if hit.any():
        cv = np.clip(-sum(d[i] * P[i] for i in range(3)), .02, 1); fp = (np.degrees(t * nr / f * q) / np.maximum(cv, .15) ** .6).astype(f32)
        dy, lt, e, _ = tex("world").get(lon, lat, fp); fm = float(np.median(fp[hit]))
        for k in BOX:
            if k == "world" or fm > .16: continue
            x0, x1, y0, y1, _q = BOX[k]; inb = hit & (lon > x0) & (lon < x1) & (lat > y0) & (lat < y1)
            if inb.mean() < .01: continue
            a_, b_, h_, m = tex(k).get(lon, lat, fp); m = m * hit * inb; dy = dy * (1 - m[..., None]) + a_ * m[..., None]; lt = lt * (1 - m) + b_ * m; e = e * (1 - m) + h_ * m
        land = np.clip(e / 14 + .25, 0, 1).astype(f32); land = np.where(lat < -84, 1, land); near = hit & (lon > AT[0]) & (lon < AT[1]) & (lat > AT[2]) & (lat < AT[3]); land = np.where(np.hypot(lon + 157.4, lat - 1.9) < .6, 0, land); atoll = None
        if near.any():
            j = pic("day/atoll"); al = pic("atoll_a"); s_ = max(1, fm / (.51 / 2400)); j, al = [cv2.resize(z, None, fx=1 / s_, fy=1 / s_, interpolation=cv2.INTER_AREA) if s_ > 1.3 else z for z in (j, al)]; x, y = ((lon - AT[0]) / (AT[1] - AT[0]) * j.shape[1] - .5).astype(f32), ((AT[3] - lat) / (AT[3] - AT[2]) * j.shape[0] - .5).astype(f32)
            atoll = cv2.remap(al, x, y, cv2.INTER_LINEAR).astype(f32) / 255 * near; dy = dy * (1 - atoll[..., None]) + cv2.remap(j, x, y, cv2.INTER_CUBIC).astype(f32) / 255 * atoll[..., None]; land = np.maximum(land, atoll); e = e * (1 - atoll) + 4 * atoll
        land = cv2.GaussianBlur(land, (0, 0), .5 * SS)[..., None]
        # relief, from moonlight high on the left; measured on the ground so it holds still as the camera moves
        px = np.maximum(fp, 1e-5) * 111000; gx, gy = cv2.Sobel(e, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(e, cv2.CV_32F, 0, 1, scale=.125); ex = np.clip(2.5 + 7 * sm(np.log2(px / 250), 0, 4), 2.5, 10); sh = np.clip((gx * .75 + gy * .66) / px * ex * -1, -1.0, 1.0)[..., None]
        lum = dy.mean(-1, keepdims=True); g = np.clip(lum + (dy - lum) * 1.25, 0, 1) ** .80; D_ = day
        night = (g * A3(.26, .40, .74) * .40 + A3(.018, .030, .078)) * (1 + .85 * sh); lit = g * A3(1.15, 1.08, 1.0) * (1 + .55 * sh) * 1.05
        dep = np.clip(-e / 6000, 0, 1)[..., None]; sn = A3(.026, .066, .185) * (1 - dep) + A3(.010, .024, .082) * dep; shelf = np.exp(-np.clip(-e, 0, None) / 130)[..., None]; sn = sn + A3(.018, .075, .125) * shelf; sd = A3(.10, .26, .60) * (1 - .45 * dep) + A3(.10, .24, .22) * shelf
        # moon path on the sea
        mu = 190 / max(fm * 110, .8); u, v = lon * np.cos(np.radians(lat)) * mu * 4, lat * mu * 4; n1 = nz(noise(1.4, 1), u + T * 5, v - T * 3) + nz(noise(1.4, 1), u * .71 - T * 4 + 300, v * .71 + T * 5); n2 = nz(noise(3.5, 2), u * .3 + T * 2, v * .3)
        Mn = c / math.sqrt(cc) * .55 + U * .62 + R * -.30; Mn = (Mn / np.linalg.norm(Mn)).astype(f32); hv = [Mn[i] - d[i] for i in range(3)]; hn = np.sqrt(sum(a * a for a in hv)) + 1e-6; nh = np.clip(sum(hv[i] * P[i] for i in range(3)) / hn, .02, 1); tt = np.sqrt(np.maximum(1 / nh ** 2 - 1, 0)); calm = .35 + .65 * float(sm(math.log2(max(fm, 1e-5) / .004), 0, 4)); wx = (n1 * .022 + n2 * .02) * calm
        sp = np.exp(-np.maximum(tt + wx, 0) ** 2 / .05) * .20 * (1 + .30 * calm * np.clip(n1, -1.5, 3)) + np.exp(-tt ** 2 / .5) * .09; sp = sp * (.45 + .55 * calm); sea = (sn * (1 - D_) + sd * D_) * (1 + .10 * calm * np.clip(n1 * .5 + n2 * .5, -2, 2))[..., None] + sp[..., None] * A3(.42, .58, .92) * (1 - .5 * D_)
        gnd = sea * (1 - land) + (night * (1 - D_) + lit * D_) * land; 
        if atoll is not None: gnd = gnd + atoll[..., None] * (dy ** 1.5) * A3(.30, .52, .62)                                   # the lagoon, bright under the moon
        cd = clouds(lon, lat, T, fm) * (.35 + .65 * sm(math.log2(max(fm, 1e-5) / .006), 0, 3.4)); cs = clouds(lon - .10 * min(1, fm * 12), lat + .10 * min(1, fm * 12), T, fm); cd = cd ** 1.25; cdn = cd[..., None] * (.60 - .34 * land); gnd = gnd * (1 - .22 * cs[..., None] * (1 - cd[..., None])); gnd = gnd * (1 - cdn) + (A3(.36, .45, .72) * (.62 + .55 * cd[..., None]) * (1 - D_) + A3(1.05, 1.08, 1.12) * D_) * cdn
        gnd = gnd + dusk * A3(.20, .085, .035) * (.5 + .5 * land)
        # 2027: a gold wash over land that has arrived, and its city lights turned up
        on = fl = 0
        if arrive is not None:
            ids, mid = zones(); o, l = arrive(mid); hz, wz = ids.shape; x, y = ((lon + 180) / 360 * wz - .5).astype(f32), ((90 - lat) / 180 * hz - .5).astype(f32); io = cv2.remap(o.astype(f32)[ids], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); il = cv2.remap(l.astype(f32)[ids], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP);
            sg = min(.075 / max(fm, 1e-4), 60); smz = (lambda a: cv2.GaussianBlur(a, (0, 0), sg)) if sg > 1.2 else (lambda a: a); sharp = lambda a: sm(a, .42, .58) if sg > 1.2 else a
            pk = float(max(io.max(), 1e-3)); io = sharp(smz(io)) if pk > .98 else smz(io); il = smz(il); on, fl = io[..., None] * gold, il[..., None] * gold
            on = on * (1 - .72 * atoll[..., None]) if atoll is not None else on; fl = fl * (1 - .6 * atoll[..., None]) if atoll is not None else fl
            gnd = gnd + land * (on * (A3(.40, .205, .035) * (.40 + 1.25 * g) * (1 + .9 * sh)) * (1 - .75 * D_) + fl * A3(.95, .58, .20) * (.55 + .5 * g))
        nl = (1 - sm(alt, -6, 1))[..., None] * (1 - .35 * cd[..., None]); L = lt[..., None] * nl; bl = cv2.GaussianBlur(lt.astype(f32), (0, 0), 2.6 * SS)[..., None] * nl; bb = cv2.GaussianBlur(lt.astype(f32), (0, 0), 9 * SS)[..., None] * nl; k = .72 + .55 * on + .9 * fl
        gnd = gnd + (L * A3(1.35, .98, .52) + bl * A3(.50, .27, .09) + bb * A3(.34, .16, .045)) * k * (.55 + .45 * float(sm(math.log2(max(fm, 1e-4) / .008), 0, 3)))
        am = (1 - np.exp(-.035 / np.maximum(cv, .03)))[..., None]; gnd = gnd * (1 - am * .8) + (A3(.045, .090, .26) + A3(.30, .52, .85) * D_ + A3(.30, .15, .10) * dusk) * am
        aa = np.clip((1 - per) * f / nr * scale * SS / max(math.sqrt(cc - 1), .05) + .5, 0, 1)[..., None] * (b < 0)[..., None]; out = gnd * aa + sky * (1 - aa)
    im = cv2.resize(out.astype(f32), (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA); br = np.maximum(im - .75, 0); im = im + cv2.GaussianBlur(br, (0, 0), 7 * scale) * .45 + cv2.GaussianBlur(br, (0, 0), 34 * scale) * .30
    im = 1 - np.exp(-im * 1.75); im = np.clip(im, 0, 1) ** (1 / 1.75); im = im + np.random.default_rng(int(T * 30) + 1).normal(0, .007, im.shape[:2])[..., None].astype(f32); return np.clip(im * 255, 0, 255).astype(np.uint8)
