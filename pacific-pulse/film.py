"""film.py: the Pacific changes colour. py film.py --stills OUT.jpg t t .. | --part i n OUT.mp4 | --cover OUT.jpg
Colour of the sea: NASA PACE / OCI apparent visible wavelength (30-day means, NASA SVS 5690), one map a week from 21 Dec 2025 to 21 Dec 2026. 1997 and 1998: SeaWiFS chlorophyll, put on the same colour scale.
Nothing in the data is altered: only colour, light on top, and small cloud gaps filled from their neighbours. Trade winds, rising water and warm waves are drawn by us."""
import json, math, os, subprocess, sys, datetime
from functools import lru_cache
import cv2, numpy as np
from kit import *
import kit
cv2.setNumThreads(int(os.environ.get("CVT", 4))); SS = float(os.environ.get("SS", 1.5))
M = json.load(open(f"{HERE}/data/marks.json")); CAP = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); END = M["born"] - .55; m = lambda k: M[k]
JADE, CORAL, BLUE = (140, 240, 190), (255, 122, 84), (150, 196, 255)
# ---------------------------------------------------------------- the maps: 60E to 330E, 66N to 66S
X0, YT = 60., 66.
@lru_cache(None)
def meta(): z = np.load(f"{HERE}/data/avw_a.npz"); return z["a"], [datetime.date.fromisoformat(str(d)) for d in z["days"]]
@lru_cache(4)
def week(i):
    """the video's compression leaves speckle in the darkest blues: an edge-keeping smooth takes it out"""
    v = cv2.imread(f"{HERE}/data/avw/{i:02d}.jpg", 0).astype(f) / 4.5 + 446; v = cv2.bilateralFilter(cv2.medianBlur(v, 5), 9, 3.2, 4.); lo = 1 - S(cv2.GaussianBlur(v, (0, 0), 3), 456, 463); v = v * (1 - lo) + cv2.GaussianBlur(v, (0, 0), 3.2) * lo; return v, meta()[0][i].astype(f) / 255
@lru_cache(None)
def old(i):
    """SeaWiFS chlorophyll as a wavelength: the line through this film's own two Decembers (0.193 mg/m3 at 465.5 nm, 0.065 at 455.7)"""
    z = np.load(f"{HERE}/data/chl98.npz"); l = z["v"][i].astype(f) / 255 * 3.6 - 2.2; v = 465.5 + (l - math.log10(.193)) * 20.7; h, w = week(0)[0].shape; return cv2.resize(cv2.GaussianBlur(v, (0, 0), .8), (w, h), interpolation=cv2.INTER_LINEAR), cv2.resize(z["a"][i].astype(f) / 255, week(0)[1].shape[::-1], interpolation=cv2.INTER_AREA)
N = len(meta()[1]) - 1
def two(fn, k, n):
    k = min(max(k, 0), n); i = min(int(k), n - 1); q = k - i; a = fn(i)
    if q < 1e-3: return a
    b = fn(i + 1); return (b if q > .999 else (a[0] * (1 - q) + b[0] * q, a[1] * (1 - q) + b[1] * q))
def sea(st):
    """st: (week number, how much of 1997-98, 0 = Dec 1997 .. 1 = Aug 1998)"""
    k, o, e = st
    if o >= .999: return two(old, e, 1)
    a = two(week, k, N)
    if o <= .001: return a
    b = two(old, e, 1); return a[0] * (1 - o) + b[0] * o, a[1] * (1 - o) + b[1] * o
RAMP = np.array([(446, 4, 7, 34), (450, 5, 12, 52), (453.5, 7, 21, 80), (457, 9, 38, 112), (460, 10, 66, 130), (462.5, 16, 112, 136), (465, 32, 172, 138), (468, 82, 222, 152), (472, 132, 238, 158), (478, 120, 206, 122), (488, 150, 196, 100), (503, 186, 200, 116)], f)
LUT = np.stack([np.interp(np.arange(446, 503.01, .02), RAMP[:, 0], RAMP[:, j]) for j in (1, 2, 3)], -1).astype(f)
@lru_cache(None)
def land(): z = np.load(f"{HERE}/data/land.npz"); return z["l"].astype(f) / 255, z["s"].astype(f) / 127
def rm(a, la, lo, q, b=cv2.BORDER_REPLICATE, i=cv2.INTER_LINEAR): return cv2.remap(a, ((lo - X0) * q - .5).astype(f), ((YT - la) * q - .5).astype(f), i, borderMode=b)
def earth(cam, st, t, pulses=(), beat=0.):
    """pulses: (longitude of the crest, strength, colour) of light running east along the equator"""
    ss = SS; w, h = int(W * ss), int(H * ss); X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / ss / cam.f, (cam.cy - (np.arange(h) + .5) / ss) / cam.f); d = cam.F + X[..., None] * cam.R + Y[..., None] * cam.U; d /= np.sqrt((d * d).sum(-1))[..., None]; b = d @ cam.c; cc = cam.c @ cam.c; di = b * b - (cc - 1); p = cam.c + (-b - np.sqrt(np.maximum(di, 0)))[..., None] * d; per = np.sqrt(np.maximum(cc - b * b, 1e-9)); limb = np.where(b < 0, per - 1, .5).astype(f); vis = np.clip(-(p * d).sum(-1), 0, 1).astype(f)
    la, lo = np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1))), np.degrees(np.arctan2(p[..., 1], p[..., 0])) % 360; yy = np.linspace(0, 1, h, dtype=f)[:, None, None]
    sky = np.zeros((h, w, 3), f) + A(4, 7, 20) * (1 - yy) + A(7, 14, 34) * yy; v, s = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * ss, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); g = np.zeros((h, w), f); g[y[ok].astype(int), x[ok].astype(int)] = s[k][ok] * 620 + 30; sky += cv2.GaussianBlur(g, (0, 0), .75 * ss)[..., None] * A(.92, .97, 1)
    L0 = np.maximum(limb, 0); sky += np.exp(-L0 / .008)[..., None] * A(92, 176, 214) * .75 + np.exp(-L0 / .05)[..., None] * A(24, 74, 118) * .7
    V, a = sea(st); q = V.shape[1] / 270.; nm = rm(V, la, lo, q, i=cv2.INTER_CUBIC if cam.ppd * ss > q * 1.3 else cv2.INTER_LINEAR); ok = np.clip(rm(a, la, lo, a.shape[1] / 270.), 0, 1)
    c = LUT[np.clip((nm - 446) / .02, 0, len(LUT) - 1).astype(np.int32)]
    r = ss * 1.6; sm = cv2.GaussianBlur(nm, (0, 0), r); e = np.tanh((cv2.Sobel(sm, cv2.CV_32F, 1, 0) + cv2.Sobel(sm, cv2.CV_32F, 0, 1)) / 8 * -1.5); fine = np.clip((nm - cv2.GaussianBlur(nm, (0, 0), r * 6)) / 5, -1, 1); c = c * (1 + .26 * e + .20 * fine)[..., None]       # the colour's own edges, lit from the north-west like brushwork
    u = p.astype(f); sw = (np.sin(u[..., 0] * 29 + u[..., 1] * 19 + t * .55) + np.sin(u[..., 1] * 41 - u[..., 2] * 23 - t * .47) + np.sin(u[..., 2] * 33 + u[..., 0] * 13 + t * .39)) / 3; green = S(nm, 460.5, 466.5) * np.exp(-(la / 13) ** 2); c = c * (1.02 + .05 * sw + .16 * green * (.5 + .5 * sw) + .42 * beat * green)[..., None]
    c = c * ok[..., None] + A(10, 17, 38) * (1 - ok[..., None])
    for x_, s_, col, crest in pulses:
        if s_ <= .01: continue
        dl = lo - x_; pr = np.where(dl > 0, np.exp(-(dl / (1.5 if crest else 13.)) ** 2), np.exp(-(dl / (11. if crest else 24.)) ** 2)) * np.exp(-(la / 2.9) ** 2); ed = np.exp(-((dl + 1.1 * (la / 2.6) ** 2) / 1.7) ** 2) * np.exp(-(la / 3.6) ** 2) * crest; mx = np.clip((pr * (.62 if crest else .34) + ed * .5) * s_, 0, .92).astype(f)[..., None]; c = c * (1 - mx) + A(*col) * mx * (.80 + .20 * ed[..., None].astype(f))
    l, sh = land(); l = rm(l, la, lo, 12); sh = rm(sh, la, lo, 12); k = S(l, .32, .68)[..., None]; ground = A(35, 43, 62) * (1 + .75 * sh)[..., None]; rim = np.clip(1 - np.abs(l - .5) * 2.4, 0, 1)[..., None]; c = c * (1 - k) + ground * k + rim * A(120, 150, 170) * .34
    c = c * (.50 + .52 * S(vis, .02, .75))[..., None]; gl = np.exp(-((vis - 1) / .16) ** 2); c = c + gl[..., None] * A(30, 52, 66) * .16; am = (1 - np.exp(-.04 / np.maximum(vis, .04)))[..., None]; c = c * (1 - am * .75) + A(58, 132, 176) * am * .62
    aa = np.clip((1 - per) * cam.f * ss / math.sqrt(cc - 1) + .5, 0, 1).astype(f)[..., None] * (b < 0)[..., None]; return cv2.resize((c * aa + sky * (1 - aa)).astype(f), (W, H), interpolation=cv2.INTER_AREA)
# ---------------------------------------------------------------- lines on and over the sea
def lines(im, cam, P, col, core, a, wide=2.4, glow=7.):
    """P: list of (lat, lon, height, brightness) arrays; one soft light under all of them"""
    if a <= .01 or not P: return
    q = 2; L = np.zeros((H * q, W * q), np.uint8)
    for la, lo, up, br in P:
        x, y, v = cam.project(vec(la, lo, up)); n = len(x)
        for j in range(n - 1):
            if v[j] and v[j + 1] and br[j + 1] > .02 and max(abs(x[j]), abs(y[j]), abs(x[j + 1]), abs(y[j + 1])) < 5000: cv2.line(L, (int(x[j] * q * 16), int(y[j] * q * 16)), (int(x[j + 1] * q * 16), int(y[j + 1] * q * 16)), int(min(br[j + 1], 1) * 255), max(1, int(round(wide * q / 2))), cv2.LINE_AA, 4)
    l = cv2.resize(L, (W, H), interpolation=cv2.INTER_AREA).astype(f) / 255; g = cv2.GaussianBlur(l, (0, 0), glow); im *= 1 - (l * .5 * a)[..., None]; im += (l[..., None] * A(*core) * .95 + g[..., None] * A(*col) * 1.1) * a
@lru_cache(None)
def seeds(): r = np.random.default_rng(12); return r.random((90, 4))
def trades(t, t0, t1):
    """the trade winds, drawn: threads blowing west either side of the equator, slowing and thinning as they fail"""
    o, k = [], 1 - .80 * ez(t, t0 + .4, t1)
    far = (t - t0) * 17 if t < t0 + .4 else (.4 + np.trapezoid([1 - .80 * ez(x, t0 + .4, t1) for x in np.linspace(t0 + .4, t, 40)], np.linspace(t0 + .4, t, 40))) * 17
    for i, (a, b, c, d) in enumerate(seeds()[:76]):
        if d > k * 1.05 + .08: fade = max(0, 1 - (d - k * 1.05 - .08) * 7)
        else: fade = 1
        la0 = -15 + 30 * a; u = (b * 110 + far * (.8 + .4 * c)) % 110; n = np.linspace(0, 1, 16); L = (5 + 7 * c) * (.45 + .55 * k); lo = 278 - u + L * (1 - n); la = la0 * (1 - .10 * (u - L * (1 - n)) / 110) + .5 * np.sin((lo + i * 9) / 7); o.append((la, lo, np.full(16, .012), n ** 1.6 * fade * min(1, u / 10, (110 - u) / 12) * .85))
    return o
def rising(t, t0, t1):
    """cold, rich water drawn as fine threads lifting along the equator; fewer and lower as the winds fail"""
    o, k = [], 1 - .88 * ez(t, t0 + 1.2, t1)
    for i in range(64):
        a, b, c, d = seeds()[i % 90]; lo = 192 + (i * 137.508 % 82); u = (t * .42 + b + i * .37) % 1; n = np.linspace(0, 1, 9); hgt = .085 * k * (.6 + .6 * c); y = hgt * np.clip(u * 1.5 - .5 * (1 - n), 0, 1); o.append((np.full(9, (a - .5) * 3.4 + ((i // 90) * .3)), np.full(9, lo), y, n * math.sin(math.pi * u) * k * .9))
    return o
def pin(im, cam, la, lo, s, a, dx=0, dy=-46, size=46, an="m", dot=True):
    x, y, v = cam.at(la, lo)
    if not v or a <= .01: return
    if dot: Yy, Xx = np.ogrid[:H, :W]; r = np.hypot(Xx - x, Yy - y)[..., None]; k = np.clip(7 - r, 0, 1) * a; im *= 1 - k; im += k * A(255, 250, 238); im += np.exp(-(r / 17) ** 2) * A(150, 210, 230) * .45 * a
    text(im, (x + dx, y + dy), s, size, PAPER, a, an, "Gloock-Regular")
# ---------------------------------------------------------------- the two-year trace: the colour of the equator, 170W to 120W
@lru_cache(None)
def series(): z = json.load(open(f"{HERE}/data/trace.json")); return np.array(z["x"], float), np.array(z["y"], float)
def trace(im, t, a, k):
    if a <= .01: return
    xs, ys = series(); cut = min(52.1 + k, 104.2); X = lambda x: 120 + x / 104.2 * 800; Y = lambda v: 1386 + (466.8 - v) / 14.6 * 128; n = np.linspace(0, cut, 500); v = np.interp(n, xs, ys); q = 2; o = np.zeros((H, W, 3), f); L = np.zeros((H * q, W * q, 3), np.uint8)
    for j in range(499):
        c = LUT[int(np.clip((v[j] - 446) / .02, 0, len(LUT) - 1))] * 1.25 + 34; cv2.line(L, (int(X(n[j]) * q * 16), int(Y(v[j]) * q * 16)), (int(X(n[j + 1]) * q * 16), int(Y(v[j + 1]) * q * 16)), tuple(float(min(z, 255)) for z in c), 8, cv2.LINE_AA, 4)
    l = cv2.resize(L, (W, H), interpolation=cv2.INTER_AREA).astype(f); im += (l * .9 + cv2.GaussianBlur(l, (0, 0), 9) * .9) * a; x, y = X(cut), Y(v[-1]); Yy, Xx = np.ogrid[:H, :W]; r = np.hypot(Xx - x, Yy - y)[..., None]; im += (np.exp(-(r / 8) ** 2) * 1.2 + np.exp(-(r / 26) ** 2) * .4) * A(236, 250, 246) * a
    text(im, (120, 1352), "Colour of the equator, two years", 28, STONE, a, "l"); text(im, (X(104.2), 1352), "greener", 28, JADE, a, "r"); text(im, (X(104.2) - 50, 1500), "bluer", 28, BLUE, a, "r")
# ---------------------------------------------------------------- camera: latitude, longitude, distance, height on screen, tilt
KEYS = [(-1., 2, 204, 1.96, 960, 0), (0., 2, 204.5, 1.94, 960, 0), (m("orbit"), 1.5, 207, 1.86, 960, 0), (m("band") - .1, 1, 209, 1.74, 950, 2), (m("life") + .5, 0, 196, .98, 930, 10), (m("drift") + .5, 0, 205, .92, 930, 14), (m("third") + .1, 0, 219, 1.40, 930, 8), (m("band_end"), 0, 221, 1.78, 900, 2),
        (m("year") + 1.0, 1, 219, 2.22, 832, 0), (m("gone") + .6, 1, 221, 2.20, 832, 0), (m("gone_end") - .1, 1, 223, 2.16, 832, 0), (m("why") + 1.6, 1, 232, .86, 960, 34), (m("why_end"), 1, 226, .78, 960, 36), (m("heart") + 1.8, 2, 209, 1.78, 900, 0), (m("nasa"), 2, 213, 1.70, 900, 0), (m("heart_end"), 2, 222, 1.52, 900, 0),
        (m("fish") + .4, -4, 272, .72, 950, 6), (m("land_end") + .2, -5, 279, .64, 950, 8), (m("after") - .2, 1, 226, 1.62, 900, 0), (m("back_end"), 1, 218, 1.86, 900, 0), (END + 1.2, 1, 215, 1.98, 900, 0)]
def cam_at(t): v = sum(smooth(KEYS, t + o) * w for o, w in ((-.36, .12), (-.18, .22), (0, .32), (.18, .22), (.36, .12))); return Cam(v[0], v[1], math.exp(v[2]), v[3], v[4])
FEB, JAN, APR = 7., 2., 18.
def go(t, a, b, k0, k1): x = min(max((t - a) / (b - a), 0), 1); e = .10; g = x * x / (2 * e) if x < e else x - e / 2 if x < 1 - e else 1 - e - (1 - x) ** 2 / (2 * e); return k0 + (k1 - k0) * g / (1 - e)
Y0, Y1 = m("year") + .9, m("gone") + 1.5
def state(t):
    """which week of the maps is showing, and how far into 1997-98"""
    if t < m("band") - .55: return go(t, .75, 3.6, 0, N), 0., 0.
    if t < Y0: return N * (1 - ez(t, m("band") - .55, m("band") + .55)), 0., 0.
    if t < m("why") - .5: return go(t, Y0, Y1, 0, N), 0., 0.
    if t < m("why") + .7: return N + (FEB - N) * ez(t, m("why") - .5, m("why") + .7), 0., 0.
    if t < m("heart") - .4: return go(t, m("why") + 1.6, m("why_end") + .2, FEB, N - 4), 0., 0.
    if t < m("heart") + .7: return N - 4 + (JAN - N + 4) * ez(t, m("heart") - .4, m("heart") + .7), 0., 0.
    if t < m("land") - .4: return go(t, m("heart") + .7, m("heart_end") + .3, JAN, APR), 0., 0.
    k = APR + (N - APR) * ez(t, m("land") - .4, m("land") + 1.0); return k, ez(t, m("back") + .9, m("after") + .5), ez(t, m("green") - .3, m("biggest") + .9)
def label(t):
    k, o, e = state(t)
    if o > .5: return "August 1998" if e > .55 else "December 1997"
    d = meta()[1][0] + datetime.timedelta(days=round(7 * k)); return d.strftime("%B %Y")
def lub(t, t0): d = t - t0; return 0. if d < 0 else math.exp(-((d - .10) / .085) ** 2) + .62 * math.exp(-((d - .38) / .10) ** 2)
def frame(t):
    c = cam_at(t); pl = []; bt = 0.
    for j in range(2): u = (t - (m("beat") - .75) - j * 1.05) / 1.9; pl.append((166 + 116 * u, .55 * max(0, math.sin(math.pi * min(max(u, 0), 1))) ** .7, (60, 200, 190), 0.))
    for j in range(2): bt += lub(t, m("beat") - .1 + j * .95) + lub(t, m("life") - .1 + j * .95)
    for j in range(4): u = (t - (m("heart") + .9) - j * 2.15) / 4.6; pl.append((152 + 128 * u, .95 * float(S(u, 0, .10)) * (1 - float(S(u, .88, 1.))), CORAL, 1.))
    im = earth(c, state(t), t, [q for q in pl if q[1] > .01], bt)
    a = win(t, m("third") - .1, m("band_end") + .7, .2, .5)                                    # twelve thousand kilometres of green
    if a > .01:
        u = ez(t, m("third") - .1, m("band_end") - .1); lo = np.linspace(164.8, 164.8 + 113.6 * u, 90); lines(im, c, [(lo * 0, lo, lo * 0 + .004, np.ones(90))], (120, 235, 190), (240, 255, 246), a, 3., 8.)
        for x_ in (lo[0], lo[-1]): lines(im, c, [(np.linspace(-1.7, 1.7, 5), np.full(5, x_), np.full(5, .004), np.ones(5))], (120, 235, 190), (240, 255, 246), a, 3., 6.)
        text(im, (540, c.at(-9, 221)[1]), "12,000 km", 84, PAPER, ez(t, m("third") + .5, m("third") + 1.) * a, face="Gloock-Regular")
    a = win(t, m("why") + .5, m("heart") + .1, .6, .5); lines(im, c, trades(t, m("why") + .5, m("why_end")) if a > .01 else [], (190, 220, 240), (244, 250, 255), a * .85, 2.2, 6.); lines(im, c, rising(t, m("why") + .5, m("why_end")) if a > .01 else [], (90, 230, 200), (190, 255, 226), a * .8, 4., 11.)
    a = win(t, m("land") + .6, m("land_end") + .6, .5, .5); fl = ez(t, m("floods") + .3, m("floods") + .9)
    pin(im, c, -.6, -90.6, "Galápagos", a, 0, -48, 40); pin(im, c, -1.6, -78.6, "Ecuador", a * fl, 0, 0, 50, dot=False); pin(im, c, -9.3, -75.6, "Peru", a * fl, 0, 0, 56, dot=False)
    y = np.arange(H, dtype=f)[:, None, None]; im *= 1 - .74 * np.clip((620 - y) / 330, 0, 1) - .55 * np.clip((y - 1330) / 420, 0, 1); im += cv2.GaussianBlur(np.clip(im - 165, 0, None), (0, 0), 15) * .55
    k = state(t)[0]; trace(im, t, win(t, Y0 - .7, m("why") - .15, .5, .4), k)
    im = 255 * (1 - np.exp(-np.maximum(im, 0) / 255 * 1.5)) ** 1.08 / (1 - math.exp(-1.5)) ** 1.08 + np.random.default_rng(int(t * 1000)).normal(0, 1.3, (H, W, 1)).astype(f)
    # words
    text(im, (540, 214), "warmsector.com", 28, STONE, .9)
    a = 1 - ez(t, m("band") - .75, m("band") - .35); text(im, (540, 326), "The Pacific Ocean", 98, a=a, face="Gloock-Regular"); text(im, (540, 432), "has *changed colour*", 98, a=a, face="Gloock-Regular"); text(im, (540, 1590), label(t), 76, a=a, face="Gloock-Regular")
    text(im, (540, 326), label(t), 84, a=ez(t, m("band") - .3, m("band") + .1) * (1 - ez(t, END - .2, END + .3)), face="Gloock-Regular")
    s = "warm waves, drawn for clarity" if m("heart") - .1 < t < m("land") - .3 else "winds and rising water, drawn for clarity" if m("why") - .1 < t < m("heart") - .1 else "chlorophyll, NASA SeaWiFS" if t > m("after") + .1 else "NASA PACE satellite, colours enhanced"
    text(im, (540, 392), s, 28, STONE, win(t, m("band") + .3, END + .2, .4, .4) * (1 - max(win(t, x - .4, x + .5, .3, .4) for x in (m("why") - .1, m("heart") - .1, m("land") - .3, m("after") + .1))))
    text(im, (540, 1476), "Josh Willis, NASA Jet Propulsion Laboratory", 28, STONE, win(t, m("nasa") + .3, m("heart_end") + .5))
    for p, q, s in CAP:
        if p - .05 <= t < q: text(im, (540, 1566), s, 50, a=ez(t, p - .05, p + .10))
    return np.clip(im, 0, 255).astype(np.uint8)
def cover():
    """two Decembers, one above the other"""
    o = np.zeros((H, W, 3), f) + A(5, 9, 24); Yy = np.arange(H, dtype=f)[:, None, None]
    for k, cy, y0, y1 in ((0, 838, 520, 1085), (N, 1452, 1095, 1720)):
        c = Cam(0, 221, 1.62, cy, 0); im = earth(c, (k, 0., 0.), 1.); q = S(Yy, y0, y0 + 60) * (1 - S(Yy, y1 - 60, y1)); o = o * (1 - q) + im * q
    o += cv2.GaussianBlur(np.clip(o - 150, 0, None), (0, 0), 15) * .6; o = 255 * (1 - np.exp(-np.maximum(o, 0) / 255 * 1.6)) ** 1.05 / (1 - math.exp(-1.6)) ** 1.05
    text(o, (540, 330), "The Pacific Ocean", 104, face="Gloock-Regular"); text(o, (540, 446), "has *changed colour*", 104, face="Gloock-Regular"); text(o, (540, 640), "December 2025", 56, face="Gloock-Regular"); text(o, (540, 1250), "December 2026", 56, face="Gloock-Regular"); return np.clip(o, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    a = sys.argv
    if a[1] == "--cover": cv2.imwrite(a[2], cover()[..., ::-1], [1, 94])
    elif a[1] == "--stills":
        o = [cv2.resize(frame(float(t)), (432, 768), interpolation=cv2.INTER_AREA) for t in a[3:]]; n = 5; o += [o[0] * 0] * (-len(o) % n); cv2.imwrite(a[2], np.vstack([np.hstack(o[i:i + n]) for i in range(0, len(o), n)])[..., ::-1], [1, 90])
    else:
        import imageio_ffmpeg
        i, n = int(a[2]), int(a[3]); T = round((END + .75) * FPS); r = range(T * i // n, T * (i + 1) // n)
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", a[4]], stdin=subprocess.PIPE)
        for k in r: p.stdin.write(frame(k / FPS).tobytes())
        p.stdin.close(); assert p.wait() == 0
