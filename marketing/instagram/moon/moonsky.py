"""moonsky.py: the Earth on the night of the Christmas supermoon, in real perspective (from ../new-year-story/sky.py). The real Sun drives day and dusk, the real
Moon drives the moonrise edge. frame(cam, h, T, pal="uk"|"au", cloud=None) -> uint8; h = hours after 00:00 GMT 23 December 2026. orbit(), project(), pt() for cameras and labels."""
import json, math, os
from functools import lru_cache
import cv2, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data"); W, H = 1080, 1920; r = math.radians; f32 = np.float32
BOX = dict(world=(-180, 180, -90, 90, 30), uk=(-12, 8, 48, 62, 128), aus=(110, 158, -46, -8, 80)); USE = {"uk": ("uk",), "au": ("aus",)}
RISE = .178                                        # geocentric altitude of the Moon's centre when its upper edge clears a sea horizon (parallax 61.5', radius 17', refraction 34')
A3 = lambda *c: np.array(c, f32)
#          night tint     ambient          moonlit tint     edge silver      edge honey       city lights      air/limb         dusk             day tint
PAL = dict(uk=dict(night=(.40, .36, .66), base=(.036, .028, .074), moon=(.80, .82, 1.12), silver=(.92, .95, 1.15), honey=(1.10, .66, .28), city=(1.35, .96, .50), air=(.27, .25, .52), dusk=(.62, .30, .42), day=(.98, .90, 1.10), sea=(.034, .036, .105), glint=(.62, .68, 1.0), sat=.30, top=(.018, .010, .040), bot=(.040, .026, .085)),
           au=dict(night=(.56, .34, .50), base=(.050, .024, .058), moon=(1.05, .84, .92), silver=(1.05, .96, 1.05), honey=(1.20, .64, .26), city=(1.40, .94, .46), air=(.52, .28, .58), dusk=(1.0, .34, .30), day=(1.18, .92, .86), sea=(.050, .032, .092), glint=(.92, .72, .86), sat=1.25, top=(.024, .009, .034), bot=(.062, .024, .070)))
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def pt(la, lo): return np.array([math.cos(r(la)) * math.cos(r(lo)), math.cos(r(la)) * math.sin(r(lo)), math.sin(r(la))])
def enu(la, lo): return np.array([-math.sin(r(lo)), math.cos(r(lo)), 0]), np.array([-math.sin(r(la)) * math.cos(r(lo)), -math.sin(r(la)) * math.sin(r(lo)), math.cos(r(la))]), pt(la, lo)
def orbit(la, lo, head, tilt, dist, fov=36, cy=1040):
    """Camera looking at (la, lo) from dist Earth radii away, tilt degrees off vertical, facing compass bearing head."""
    e, n, u = enu(la, lo); fw = e * math.sin(r(head)) + n * math.cos(r(head)); c = u + dist * (math.cos(r(tilt)) * u - math.sin(r(tilt)) * fw); F = u - c; F /= np.linalg.norm(F); up = fw if tilt < 1 else u; R = np.cross(F, up); R /= np.linalg.norm(R)
    return c, R, np.cross(R, F), F, W / 2 / math.tan(r(fov / 2)), cy
def project(cam, v):
    c, R, U, F, f, cy = cam; q = v - c; z = q @ F; return W / 2 + f * (q @ R) / z, cy - f * (q @ U) / z, bool(z > 0 and (c - v) @ v > 0)
def mask(cam, SS=1., scale=1.):
    """1 on the Earth, 0 on the sky, soft at the limb, at the finished frame's size: for putting the Moon behind the horizon."""
    c, R, U, F, f, cy = cam; q = 1 / scale; X, Y = np.meshgrid(((np.arange(int(W * scale)) + .5) * q - W / 2) / f, (cy - (np.arange(int(H * scale)) + .5) * q) / f); nr = np.sqrt(1 + X * X + Y * Y); b = sum((F[i] + X * R[i] + Y * U[i]) / nr * c[i] for i in range(3)); cc = float(c @ c); per = np.sqrt(np.maximum(cc - b * b, 1e-9))
    return (np.clip((1 - per) * f / nr * scale / max(math.sqrt(cc - 1), .05) + .5, 0, 1) * (b < 0)).astype(f32)
@lru_cache(None)
def subs():
    a = np.array(json.load(open(os.path.join(HERE, "facts.json")))["sub_every_10min_from_2026-12-23T00Z"], float); f = lambda la, lo: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)), np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))], 1); return f(a[:, 0], a[:, 1]), f(a[:, 2], a[:, 3])
def _at(k, h): v = subs()[k]; x = min(max(h * 6, 0), len(v) - 1.001); i = int(x); p = v[i] * (1 - x + i) + v[i + 1] * (x - i); return p / np.linalg.norm(p)
def moon(h): return _at(0, h)
def sun(h): return _at(1, h)
def moon_alt(la, lo, h): return math.degrees(math.asin(float(pt(la, lo) @ moon(h)))) - RISE
def rise(la, lo, h0, h1):
    """Hour the Moon rises at a place, between h0 and h1."""
    for _ in range(40): m = (h0 + h1) / 2; h0, h1 = (m, h1) if moon_alt(la, lo, m) < 0 else (h0, m)
    return h1
@lru_cache(None)
def pic(p): return np.asarray(Image.open(f"{D}/{p}.jpg"))
class Tex:
    def __init__(s, k):
        x0, x1, y0, y1, q = BOX[k]; s.k, s.x0, s.x1, s.y0, s.y1 = k, x0, x1, y0, y1; rd = lambda d: np.asarray(Image.open(f"{D}/{d}/{k}.jpg").convert("RGB")); day, ngt = rd("day"), rd("night"); s.q = day.shape[1] / (x1 - x0)
        lg = np.clip((ngt.astype(f32).max(-1) - 78) / 150, 0, 1) ** 1.25; s.h = np.load(f"{D}/h_{k}.npz")["h"].astype(f32); s.hq = s.h.shape[1] / (x1 - x0); s.lv = []
        for i in range(6 if k != "world" else 4):
            s.lv.append((day, (lg * 255).astype(np.uint8))); sz = (day.shape[1] // 2, day.shape[0] // 2); day = cv2.resize(day, sz, interpolation=cv2.INTER_AREA); lg = cv2.resize(lg, sz, interpolation=cv2.INTER_AREA)
    def get(s, lon, lat, fp):
        L = np.clip(np.log2(np.maximum(fp * s.q, 1e-3)), 0, len(s.lv) - 1); day = lt = 0; m = cv2.BORDER_REPLICATE
        for i, (a, b) in enumerate(s.lv):
            w = np.clip(1 - np.abs(L - i), 0, 1).astype(f32)
            if w.max() <= 0: continue
            q = s.q / 2 ** i; x, y = ((lon - s.x0) * q - .5).astype(f32), ((s.y1 - lat) * q - .5).astype(f32); day = day + cv2.remap(a, x, y, cv2.INTER_LINEAR, borderMode=m).astype(f32) * w[..., None]; lt = lt + cv2.remap(b, x, y, cv2.INTER_LINEAR, borderMode=m).astype(f32) * w
        h = cv2.remap(s.h, ((lon - s.x0) * s.hq - .5).astype(f32), ((s.y1 - lat) * s.hq - .5).astype(f32), cv2.INTER_CUBIC, borderMode=m)
        b = 1 if s.k == "world" else sm(np.minimum(np.minimum(lon - s.x0, s.x1 - lon), np.minimum(lat - s.y0, s.y1 - lat)), 0, .06 * (s.x1 - s.x0)); return day / 255, lt / 255, h, b
@lru_cache(None)
def tex(k): return Tex(k)
@lru_cache(None)
def noise(s, seed):
    n = np.random.default_rng(seed).standard_normal((1024, 1024)).astype(f32); k = np.hypot(np.fft.fftfreq(1024)[:, None], np.fft.rfftfreq(1024)[None]); a = np.fft.irfft2(np.fft.rfft2(n) * np.exp(-(k * s * 6.283) ** 2 / 2) * (1 - np.exp(-(k * s * 25) ** 2 / 2))); return (a / a.std()).astype(f32)
def nz(n, u, v): return cv2.remap(n, (u % 1024).astype(f32), (v % 1024).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
@lru_cache(None)
def stars(): g = np.random.default_rng(12); v = g.normal(size=(5200, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; return v, g.pareto(2.2, 5200) * .16 + .06
@lru_cache(None)
def fluff():
    """Soft fractal texture, 0..1, to break forecast cloud into believable edges."""
    a = sum(noise(s, 40 + i) * w for i, (s, w) in enumerate(((20, 1.), (9, .62), (4, .38), (1.8, .2)))); return sm(a / a.std(), -1.8, 1.8).astype(f32)
def frame(cam, h, T, pal="uk", cloud=None, SS=1.25, scale=1., edge=1., lift=1., grain=1.):
    """cloud(lon, lat) -> (low, mid, high) each 0..1, or None for clear. edge: strength of the moonrise line. lift: brightness of moonlit ground."""
    p_ = {k: A3(*v) if isinstance(v, tuple) else v for k, v in PAL[pal].items()}; c, R, U, F, f, cy = cam; w, hh = int(W * scale * SS), int(H * scale * SS); q = 1 / (scale * SS); S, Mo = sun(h).astype(f32), moon(h).astype(f32); X, Y = np.meshgrid(((np.arange(w) + .5) * q - W / 2) / f, (cy - (np.arange(hh) + .5) * q) / f)
    d = [F[i] + X * R[i] + Y * U[i] for i in range(3)]; nr = np.sqrt(1 + X * X + Y * Y); d = [a / nr for a in d]; b = sum(d[i] * c[i] for i in range(3)); cc = float(c @ c); disc = b * b - (cc - 1); hit = (disc > 0) & (b < 0); per = np.sqrt(np.maximum(cc - b * b, 1e-9)); t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), -b)
    P = [(c[i] + t * d[i]) / np.where(hit, 1, per) for i in range(3)]; lat = np.degrees(np.arcsin(np.clip(P[2], -1, 1))).astype(f32); lon = np.degrees(np.arctan2(P[1], P[0])).astype(f32); P = [a.astype(f32) for a in P]; d = [a.astype(f32) for a in d]; t, per, b, nr = t.astype(f32), per.astype(f32), b.astype(f32), nr.astype(f32)
    al = lambda V: np.degrees(np.arcsin(np.clip(sum(P[i] * V[i] for i in range(3)), -1, 1))).astype(f32); alt, ma = al(S), al(Mo) - RISE
    lim = np.where(b < 0, per - 1, math.sqrt(cc) - 1 + b * .6); yy = np.linspace(0, 1, hh, dtype=f32)[:, None]; sky = (p_["top"] * (1 - yy)[..., None] + p_["bot"] * yy[..., None]) * np.ones((hh, w, 1), f32)
    D_ = sm(alt, -7, 15)[..., None]; dusk = np.exp(-((alt + 1.5) / 4.5) ** 2)[..., None]; ml = sm(ma, 0, 9)[..., None]; warm = np.exp(-np.maximum(ma, 0) / 1.8)[..., None] * (ma > 0)[..., None]
    sky = sky + np.exp(-np.maximum(lim, 0) / .010)[..., None] * p_["air"] * (.30 + .5 * D_ + .62 * ml) + np.exp(-np.maximum(lim, 0) / .010)[..., None] * (p_["dusk"] * dusk * .7 + p_["honey"] * warm * .28 * sm(ma, 0, 9)[..., None]) + np.exp(-np.maximum(lim, 0) / .05)[..., None] * p_["air"] * (.07 + .13 * D_ + .13 * ml)
    if not hit.all():
        V, mag = stars(); z = V @ F; k = z > .2; sx = (W / 2 + f * (V[k] @ R) / z[k]) / q; sy = (cy - f * (V[k] @ U) / z[k]) / q; m2 = mag[k] * (.8 + .2 * np.sin(T * 3 + np.arange(k.sum()))); ok = (sx > 2) & (sx < w - 3) & (sy > 2) & (sy < hh - 3); st = np.zeros((hh, w), f32); np.add.at(st, (sy[ok].astype(int), sx[ok].astype(int)), np.minimum(m2[ok], 1.4) * SS * SS * 1.7); st = cv2.GaussianBlur(st, (0, 0), .62 * SS); sky = sky + (st * (lim > .012))[..., None] * A3(.98, .94, 1.08)
    out = sky
    if hit.any():
        cv = np.clip(-sum(d[i] * P[i] for i in range(3)), .02, 1); fp = (np.degrees(t * nr / f * q) / np.maximum(cv, .15) ** .6).astype(f32); dy, lt, e, _ = tex("world").get(lon, lat, fp); fm = float(np.median(fp[hit]))
        for k in USE[pal]:
            if fm > .16: continue
            x0, x1, y0, y1, _q = BOX[k]; inb = hit & (lon > x0) & (lon < x1) & (lat > y0) & (lat < y1)
            if inb.mean() < .01: continue
            a_, b_, h_, m = tex(k).get(lon, lat, fp); m = m * hit * inb; dy = dy * (1 - m[..., None]) + a_ * m[..., None]; lt = lt * (1 - m) + b_ * m; e = e * (1 - m) + h_ * m
        land = cv2.GaussianBlur(np.where(lat < -84, 1, np.clip(e / 14 + .25, 0, 1)).astype(f32), (0, 0), .5 * SS)[..., None]
        px = np.maximum(fp, 1e-5) * 111000; gx, gy = cv2.Sobel(e, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(e, cv2.CV_32F, 0, 1, scale=.125); ex = np.clip(2.5 + 7 * sm(np.log2(px / 250), 0, 4), 2.5, 10); sh = np.clip((gx * .75 + gy * .66) / px * ex * -1.5, -.8, 1.1)[..., None]
        lum = dy.mean(-1, keepdims=True); g = np.clip(lum + (dy - lum) * p_["sat"], 0, 1) ** .72
        dark = (g * p_["night"] * .27 + p_["base"] * .8) * (1 + 1.1 * sh); lit = (g ** 1.25) * p_["moon"] * 1.30 * lift * (1 + 1.25 * sh) + p_["base"]; day = g * p_["day"] * .82 * (1 + .55 * sh) + A3(.03, .025, .05)
        gl = dark * (1 - ml) + lit * ml; gl = gl * (1 - .34 * D_) + day * .34 * D_ * (.45 + .75 * ml) + lit * ml * D_ * .52; gl = gl + p_["honey"] * warm * g * .42
        dep = np.clip(-e / 6000, 0, 1)[..., None]; shelf = np.exp(-np.clip(-e, 0, None) / 130)[..., None]; sn = p_["sea"] * (1 - .55 * dep) + p_["sea"] * shelf * .8
        C0 = c / math.sqrt(cc); ax = np.cross(Mo, C0); ax = (ax / (np.linalg.norm(ax) + 1e-9)).astype(f32); sd_ = sum(P[i] * ax[i] for i in range(3)); dist = math.sqrt(cc) - 1; wd = .16 * min(dist, 1.2) + .012; ku = 26 / wd
        gls = nz(noise(5, 1), sd_ * ku * .9 + T * 1.5, np.radians(ma) * ku * 4.2 - T * 5) * .6 + nz(noise(9, 2), sd_ * ku * .5 - T, np.radians(ma) * ku * 2.6 + T * 3) * .5; gls = sm(gls, -.2, 1.7)
        fall = np.where(ma > 0, np.exp(-np.maximum(ma, 0) / (4 + 16 * min(dist, 1))), 0); pathw = np.exp(-(sd_ / (wd * (1 + np.maximum(ma, 0) / 14))) ** 2) * fall * sm(ma, 0, .6)
        sea = sn * (1 + .55 * D_) * (1 - .35 * (1 - ml)) + p_["glint"] * ml * .050 * (1 - .3 * D_) + (p_["glint"] * .62 + p_["honey"] * .22 * warm) * (pathw * (.42 + .42 * gls))[..., None] + p_["honey"] * warm * .05
        gnd = sea * (1 - land) + gl * land; gnd = gnd + p_["dusk"] * dusk * (.10 + .16 * land * g) * (1 - .4 * ml)
        # the moonrise line: a fine silver thread, honey just behind it, a breath of light ahead
        gr = np.hypot(cv2.Sobel(ma, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(ma, cv2.CV_32F, 0, 1, scale=.125)) + 1e-6; px_ = np.clip(ma / gr * q, -2000, 2000); gate = sm(cv, .10, .34) * hit      # distance to the line in finished pixels
        thr = np.exp(-(px_ / 1.5) ** 2) * .50 + np.exp(-(px_ / 6) ** 2) * .13; behind = np.where(px_ > 0, np.exp(-px_ / 130) * sm(px_, 0, 10), 0); wide = np.where(px_ > 0, np.exp(-px_ / 330) * sm(px_, 0, 10), 0)
        ed = (p_["silver"] * (thr * (1 - .25 * land[..., 0]))[..., None] + p_["honey"] * (behind * .24 + wide * .10)[..., None] * (.45 + 1.1 * land * g)) * (gate * edge)[..., None]
        nl = (1 - sm(alt, -7, 3))[..., None]; bl = cv2.GaussianBlur(lt, (0, 0), 2.6 * SS)[..., None]; bb = cv2.GaussianBlur(lt, (0, 0), 9 * SS)[..., None]; far = .55 + .45 * float(sm(math.log2(max(fm, 1e-4) / .008), 0, 3)); lights = (lt[..., None] * p_["city"] + bl * p_["city"] * A3(.38, .28, .19) + bb * p_["city"] * A3(.24, .16, .10)) * nl * .78 * far
        if cloud is not None:
            lo_, mi, hi = [np.asarray(a, f32) for a in cloud(lon, lat)]; uu, vv = lon * np.cos(np.radians(54)) * 26, lat * 26; tx = nz(fluff(), uu + T * 3.0, vv) * .6 + nz(fluff(), uu * 2.3 + T * 4.5, vv * 2.3 + 90) * .4; wisp = nz(fluff(), uu * .5 + T * 6, vv * 2.6 + 400)
            body = lambda cvr, tx, s: (sm(tx, 1 - cvr * 1.12 - s, 1 - cvr * 1.12 + s) * sm(cvr, .02, .30)).astype(f32)
            A = body(lo_, tx, .22); B = body(mi, tx * .5 + .5 * nz(fluff(), uu * 1.4 - 300, vv * 1.4 + T), .30); C_ = body(hi, wisp, .62); o_ = 1 - (1 - .93 * A) * (1 - .62 * B) * (1 - .30 * C_); dens = np.clip(A * .9 + B * .5 + C_ * .30, 0, 1.4)
            sd = cv2.GaussianBlur(dens, (0, 0), 5 * SS); rl = np.clip((cv2.Sobel(sd, cv2.CV_32F, 1, 0, scale=.125) * -.75 + cv2.Sobel(sd, cv2.CV_32F, 0, 1, scale=.125) * -.66) * 26, -.55, .8); cl_ = (p_["moon"] * (.26 + .22 * tx[..., None] + .16 * rl[..., None]) * (.35 + .65 * ml) + p_["base"]) * (1 - .3 * D_) + p_["day"] * .30 * D_
            lights = lights * (1 - .92 * o_[..., None]) + bb * o_[..., None] * p_["city"] * .05 * nl; gnd = gnd * (1 - o_[..., None]) + cl_ * o_[..., None]
        gnd = gnd + lights + ed
        am = (1 - np.exp(-.035 / np.maximum(cv, .03)))[..., None]; gnd = gnd * (1 - am * .72) + p_["air"] * (.12 + .45 * D_ + .40 * ml) * am + (p_["dusk"] * dusk * .4 + p_["honey"] * warm * .18) * am
        aa = np.clip((1 - per) * f / nr * scale * SS / max(math.sqrt(cc - 1), .05) + .5, 0, 1)[..., None] * (b < 0)[..., None]; out = gnd * aa + sky * (1 - aa)
    im = cv2.resize(out.astype(f32), (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA); br = np.maximum(im - .75, 0); im = im + cv2.GaussianBlur(br, (0, 0), 7 * scale) * .45 + cv2.GaussianBlur(br, (0, 0), 34 * scale) * .30
    im = 1 - np.exp(-im * 1.75); im = np.clip(im, 0, 1) ** (1 / 1.75); im = np.clip(im - .055 * (1 - im) ** 3, 0, 1); im = im + .16 * im * (1 - im) * (im - .32) * 2; im = im + np.random.default_rng(int(T * 30) + 1).normal(0, .007 * grain, im.shape[:2])[..., None].astype(f32); return np.clip(im * 255, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    F = json.load(open(os.path.join(HERE, "facts.json"))); bad = 0
    for g, d0 in (("uk23", 0), ("uk24", 24), ("au24", 24)):
        for n, v in F[g].items():
            hm = v["moonrise_gmt"].split()[1].split(":"); w_ = d0 + int(hm[0]) + int(hm[1]) / 60; e = (rise(v["lat"], v["lon"], w_ - 1, w_ + 1) - w_) * 60; bad = max(bad, abs(e))
    print("largest gap between the drawn line and the published minute: %.1f min" % bad)
