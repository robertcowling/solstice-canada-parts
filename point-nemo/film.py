"""film.py: "At Point Nemo, the nearest people are often in space." py film.py --stills OUT.jpg t t .. | --one OUT.jpg t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
cv2.setNumThreads(int(os.environ.get("CVT", 2))); HERE, W, H, FPS, f, A, S = G.HERE, G.W, G.H, 30, np.float32, G.A, G.S
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); END = M["born"] + .25; FX = json.load(open(f"{HERE}/data/facts.json")); NLA, NLO = FX["nemo"]
GOLD, PAPER, ICE, COPPER = (255, 206, 138), (250, 247, 240), (204, 204, 250), (255, 160, 92)
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.3, o=.3): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
def text(im, xy, s, size, col=PAPER, a=1., anchor="mm", face="Inter-Bold", sh=.85):
    if a <= .01: return
    ft = font(face, size); w, h = int(ft.getlength(s)) + 120, int(size * 1.6) + 90; x, y = xy; ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]; m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m")
    fx, fy = x - ax, y - h / 2; ix, iy = math.floor(fx), math.floor(fy); m = cv2.warpAffine(np.asarray(m), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f) / 255
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.6) * 1.7 + cv2.GaussianBlur(m, (0, 0), 13) * 1.5, 0, 1) * sh; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; k = s1[q][..., None] * a; r *= 1 - k; r += k * A(8, 6, 24) * .8; m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
def glow(im, x, y, r, col, a, big=2.6):
    k = int(r * big * 2.4) + 2; x0, x1, y0, y1 = max(0, int(x - k)), min(W, int(x + k)), max(0, int(y - k)), min(H, int(y + k))
    if x1 <= x0 or y1 <= y0 or a <= .01: return
    Yy, Xx = np.ogrid[y0:y1, x0:x1]; d = np.hypot(Xx + .5 - x, Yy + .5 - y); s = im[y0:y1, x0:x1]; s += (np.exp(-(d / (r * big)) ** 2) * .55 * a)[..., None] * A(*col); c = (np.clip(r - d + .5, 0, 1) * a)[..., None]; s *= 1 - c; s += c * A(255, 246, 224)
def lay(): return np.zeros((H * 2, W * 2, 3), np.uint8)
def add(im, l, blur=0., gain=1., cover=0.):
    l = cv2.resize(l, (W, H), interpolation=cv2.INTER_AREA).astype(f) * gain
    if cover: im *= 1 - np.clip(l.max(-1, keepdims=True) / 255, 0, 1) * cover
    im += l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.5 if blur else 0)
def poly(l, pts, col, w, closed=False): cv2.polylines(l, [np.round(np.asarray(pts) * 32).astype(np.int32)], closed, tuple(int(c) for c in col), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
# ---------- lines in the air and on the sea, hidden properly behind the globe
def line3(l, cam, la, lo, up, col, w, fade=None):
    """a line through real places and heights; fade gives each point's strength"""
    x, y, v = cam.project(G.vec(np.asarray(la, float), np.asarray(lo, float), up)); n = len(x); fade = np.ones(n) if fade is None else fade
    for i in range(n - 1):
        c = float(fade[i] + fade[i + 1]) / 2
        if v[i] and v[i + 1] and c > .012 and max(abs(x[i]), abs(y[i]), abs(x[i + 1]), abs(y[i + 1])) < 6000: cv2.line(l, (int(x[i] * 32), int(y[i] * 32)), (int(x[i + 1] * 32), int(y[i + 1] * 32)), tuple(int(u * min(c, 1)) for u in col), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
    return x, y, v
def gc(a, b, n=60):
    p, q = G.vec(*a), G.vec(*b); w = math.acos(float(np.clip(p @ q, -1, 1))); k = np.linspace(0, 1, n)[:, None]; v = (np.sin((1 - k) * w) * p + np.sin(k * w) * q) / math.sin(w); return np.degrees(np.arcsin(v[:, 2])), np.degrees(np.arctan2(v[:, 1], v[:, 0]))
@lru_cache(None)
def ring(deg, n=181):
    c = G.vec(NLA, NLO); e = np.cross([0, 0, 1.], c); e /= np.linalg.norm(e); m = np.cross(c, e); a = np.radians(np.linspace(0, 360, n))[:, None]; v = c * math.cos(math.radians(deg)) + (m * np.cos(a) + e * np.sin(a)) * math.sin(math.radians(deg)); return np.degrees(np.arcsin(v[:, 2])), np.degrees(np.arctan2(v[:, 1], v[:, 0]))
def nemo(im, cam, t, a, name=1., big=1., rings=1., hk=0.):
    """The point itself: a warm light on the water with slow rings, like a sounding."""
    if a <= .01: return
    x, y, v = cam.at(NLA, NLO); l = lay()
    for i in range(3): u = ((t + .9) / 3.0 + i / 3) % 1; la, lo = ring(round(.25 + 4.6 * u * min(1, cam.dist / .6) * big, 2), 91); line3(l, cam, la, lo, 0., GOLD, 2.0, np.full(len(la), (1 - u) ** 1.5 * min(1, u * 8) * a * rings))
    add(im, l, 5, 1.); glow(im, x, y, 9 * big, COPPER, a, 4.2); glow(im, x, y, 6 * big, GOLD, a); text(im, (x, y + 60 + 14 * hk), "Point Nemo", int(54 + 34 * hk), PAPER, a * name, face="Gloock-Regular", sh=1.)
def beam(im, cam, a, k=1., up=434 / G.KM):
    """straight up from the point to the station's height, true to scale"""
    if a <= .01 or k <= .01: return
    q = np.linspace(0, k, 24); l = lay(); line3(l, cam, np.full(24, NLA), np.full(24, NLO), q * up, GOLD, 3., a * (.55 + .45 * q)); add(im, l, 9, 1., cover=1.)
Z = np.load(f"{HERE}/data/passes.npz"); BEST = Z["best"]; CI = int(np.argmin(BEST[:, 3])); PASS = [Z[f"p{i}"] for i in range(int(Z["n"]))]
def sample(T, i): j = np.arange(len(T)); lo = np.unwrap(np.radians(T[:, 1])); return np.interp(i, j, T[:, 0]), np.degrees(np.interp(i, j, lo)), np.interp(i, j, T[:, 2])
def station(im, x, y, ang, s, a):
    """The space station, drawn big so it can be seen: truss, eight gold panels, white modules."""
    if a <= .01: return
    q = math.radians(ang); Q = np.array([[math.cos(q), -math.sin(q)], [math.sin(q), math.cos(q)]]); l = lay(); P = lambda b: np.round((np.array(b, float) * s @ Q.T + (x, y)) * 32).astype(np.int32); R = lambda a0, b0, a1, b1: [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]
    for cx in (-46, -32, 32, 46):
        for sg in (-1, 1): cv2.fillPoly(l, [P(R(cx - 5.5, sg * 4, cx + 5.5, sg * 34))], tuple(int(u * a) for u in (255, 178, 92)), cv2.LINE_AA, 4); cv2.line(l, *[tuple(int(u) for u in p) for p in P([(cx, sg * 4), (cx, sg * 34)])], tuple(int(u * a) for u in (150, 84, 40)), max(1, int(1.6 * s)), cv2.LINE_AA, 4)
    cv2.fillPoly(l, [P(R(-52, -2, 52, 2))], tuple(int(u * a) for u in (236, 236, 250)), cv2.LINE_AA, 4)
    for b in (R(-5, -24, 5, 18), R(-14, -14, 14, -6), R(-22, 5, -14, 17), R(14, 5, 22, 17)): cv2.fillPoly(l, [P(b)], tuple(int(u * a) for u in (255, 252, 244)), cv2.LINE_AA, 4)
    im[:] = im + cv2.GaussianBlur(cv2.resize(l, (W, H), interpolation=cv2.INTER_AREA), (0, 0), 16).astype(f) * .8; add(im, l, 0, 1., cover=1.)
def ribbon(im, cam, i, a, tail=75, sc=1., curtain=1., head=1.):
    """The real orbit at its real height: a glowing ribbon with a faint curtain down to the sea."""
    if a <= .01: return
    q = np.linspace(i - tail, i, 90); la, lo, up = sample(BEST, q); k = np.linspace(0, 1, 90); l = lay(); line3(l, cam, la, lo, up, (255, 196, 116), 3.6, k ** 1.4 * a); add(im, l, 10, 1., cover=1.); c = lay(); xt, yt, vt = cam.project(G.vec(la, lo, up)); xb, yb, vb = cam.project(G.vec(la, lo, 0.))
    for j in range(89):
        if vt[j] and vt[j + 1] and vb[j] and vb[j + 1] and max(abs(xt[j]), abs(yt[j]), abs(xb[j]), abs(yb[j])) < 5000: cv2.fillPoly(c, [np.round(np.array([(xt[j], yt[j]), (xt[j + 1], yt[j + 1]), (xb[j + 1], yb[j + 1]), (xb[j], yb[j])]) * 32).astype(np.int32)], tuple(int(u * k[j] ** 1.6 * a * curtain) for u in (255, 150, 70)), cv2.LINE_8, 4)
    c = cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA).astype(f); g = c[..., :1] / 255; im *= 1 - .20 * g; im += c * .17; a1, o1, u1 = sample(BEST, np.array([i, i + .6])); x, y, v = cam.project(G.vec(a1, o1, u1))
    if v[0] and head > .01: glow(im, x[0], y[0], 10 * sc, COPPER, a * head * .9, 5); station(im, x[0], y[0], math.degrees(math.atan2(y[1] - y[0], x[1] - x[0])) + 90, .95 * sc, a * head)
    return x[0], y[0], v[0]
# ---------- camera (lat, lon, distance, height on screen, tilt, turn)
L_, U_, X_, K_ = M["land"], M["up"], M["six"], M["wrecks"]
KEYS = [(-.5, NLA, NLO, .41, 1150, 57, -14), (M["hook_end"] - .4, NLA, NLO, .50, 1150, 55, 4), (M["pin"] + 2.6, NLA, NLO, 2.35, 930, 8, 0), (L_ + .4, -48.6, -121.8, 1.66, 960, 3, 0), (M["nobody"], -48.6, -121.6, 1.60, 945, 3, 0), (M["nobody_end"] + .2, -48.8, -122.2, 1.60, 935, 5, 0), (U_ + 2.2, NLA, NLO, .40, 1220, 63, 16), (M["up_end"], NLA, NLO, .37, 1220, 65, 34), (X_ + 1.0, NLA, NLO, 1.26, 960, 16, 10), (X_ + 4.2, NLA, NLO, 1.54, 965, 6, 2), (M["six_end"] + .2, NLA, NLO, 1.58, 965, 4, 0), (K_ + 1.4, -45, -137.5, 1.12, 960, 32, -6), (M["wrecks_end"] - 3.4, -44, -140, 1.30, 960, 30, 2), (END + .6, -45, -139, 1.36, 960, 26, 8)]
def camera(t):
    from scipy.interpolate import PchipInterpolator
    q = np.array(KEYS, float); c = lambda x: np.array(PchipInterpolator(q[:, 0], np.concatenate([q[:, 1:3], np.log(q[:, 3:4]), q[:, 4:]], 1))(np.clip(x, q[0, 0], q[-1, 0]))); g = np.linspace(-.4, .4, 9); w = np.exp(-(g / .26) ** 2); v = (np.stack([c(t + x) for x in g]) * w[:, None]).sum(0) / w.sum(); return G.Cam(v[0], v[1], math.exp(v[2]), v[3], v[4], v[5])
# ---------- words
LINES = """It's here.|A pin in the middle|of the South Pacific.|The nearest land?|Ducie Island.|A rock beside Easter Island.|And an island off Antarctica.|Each one is about|two thousand seven hundred|kilometres away.|And nobody lives|on any of them.|Now look up.|The space station passes over,|only about four hundred|and thirty kilometres up.|Six or seven times a day,|it rises over this horizon.|And every time,|its crew are closer|than anyone on land.|Since nineteen seventy-one,|more than two hundred and sixty|old spacecraft|have been brought down|in this part of the ocean.|Even Mir,|an entire space station.""".split("|")
SHOW = {"two thousand seven hundred": "2,700", "only about four hundred": "only about 430", "and thirty kilometres up.": "kilometres up.", "Since nineteen seventy-one,": "Since 1971,", "more than two hundred and sixty": "more than 260"}
def phrases():
    i = next(k for k, w in enumerate(WORDS) if w[2] == "It's"); o = []
    for L in LINES: n = len(L.split()); g = WORDS[i:i + n]; assert " ".join(w[2] for w in g) == L, (L, g); o.append([g[0][0], 0, g[-1][1], SHOW.get(L, L)]); i += n
    for a, b in zip(o, o[1:]): a[1] = b[0]
    o[-1][1] = 99; return o
PH = phrases()
def caption(im, t, y=1478):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06: k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, 54, PAPER, k, sh=1.)
def title(im, L, a, y=300, size=110, step=112):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=.9)
def shade(im, a=1.): Y = np.linspace(0, 1, H, dtype=f)[:, None, None]; im *= 1 - a * (.40 * np.clip((.27 - Y) / .27, 0, 1) + .56 * np.clip((Y - .66) / .24, 0, 1))
def tag(im, cam, la, lo, s, a, side="l", dx=24, dy=0, size=40, col=PAPER, r=6, sub=None):
    x, y, v = cam.at(la, lo)
    if v and a > .01:
        glow(im, x, y, r, col, a); an = side if side != "t" else "m"; X = x + dx * (1 if side == "l" else -1 if side == "r" else 0); text(im, (X, y + dy), s, size, col, a, an, sh=1.)
        if sub: text(im, (X, y + dy + size + 4), sub, size + 4, GOLD, a, an, sh=1.)
# ---------- the three measured lines
ISL = [("Ducie Island", (-24.682, -124.786), word("ducie", L_), "m"), ("Motu Nui, off Easter Island", (-27.202, -109.454), word("rock", L_), "r"), ("Maher Island, Antarctica", (-73.05, -126.6), word("and", L_), "m")]
def arcs(im, cam, t, a):
    if a <= .01: return
    for n, p, t0, side in ISL:
        k = ez(t, t0 - .15, t0 + .75)
        if k <= .01: continue
        la, lo = gc((NLA, NLO), p, 109); j = max(2, int(round(k * 108)) + 1); up = np.sin(np.linspace(0, math.pi, 109)) * .022; l = lay(); line3(l, cam, la[:j], lo[:j], up[:j], (255, 164, 84), 3.6, np.full(j, a)); x, y, v = cam.project(G.vec(la, lo, up))
        for m in range(4, 108, 4):                              # a tick every 100 km, longer every 500
            if m < j and v[m]: dx, dy = x[m + 1] - x[m - 1], y[m + 1] - y[m - 1]; L = math.hypot(dx, dy) + 1e-6; w = 13 if m % 20 == 0 else 6; poly(l, [(x[m] - dy / L * w, y[m] + dx / L * w), (x[m] + dy / L * w, y[m] - dx / L * w)], [c * a for c in (255, 196, 128)], 2.)
        add(im, l, 8, 1., cover=1.); e = min(j - 1, 108); glow(im, x[e], y[e], 7, COPPER, a, 3.4); g = ez(t, t0 + .15, t0 + .5) * a; km = f"{int(round(2700 * k / 10) * 10):,} km"; u = 1 + .10 * win(t, t0 + .7, t0 + 1.1, .12, .28)
        if side == "r": text(im, (960, y[108] - 104), "Motu Nui", 42, PAPER, g, "r", sh=1.); text(im, (960, y[108] - 60), "beside Easter Island", 30, ICE, g, "r", sh=1.); text(im, (x[60] + 30, y[60] + 26), km, int(50 * u), GOLD, g, "l", sh=1.)
        elif "Ducie" in n: text(im, (x[108] - 26, y[108] - 6), n, 42, PAPER, g, "r", sh=1.); text(im, (x[58] - 28, y[58]), km, int(50 * u), GOLD, g, "r", sh=1.)
        else: text(im, (x[108] + 26, y[108] - 6), "Maher Island", 42, PAPER, g, "l", sh=1.); text(im, (x[108] + 26, y[108] + 38), "off Antarctica", 30, ICE, g, "l", sh=1.); text(im, (x[62] + 28, y[62]), km, int(50 * u), GOLD, g, "l", sh=1.)
# ---------- spacecraft coming down
@lru_cache(None)
def wrecks():
    r = np.random.default_rng(21); o = []
    while len(o) < 264:
        la, lo = -44 + r.normal() * 7.5, -138 + r.normal() * 17
        if -62 < la < -31 and -172 < lo < -98: o.append((la, lo, r.random(), r.random()))
    o = np.array(o); T = K_ + .25 + 4.5 * np.sort(o[:, 2]) ** .8; return o, T
def fall(im, cam, t, a):
    if a <= .01: return 0
    o, T = wrecks(); l = lay(); e = lay(); x, y, v = cam.project(G.vec(o[:, 0], o[:, 1]))
    for i in range(len(T)):
        u = (t - T[i]) / 1.05
        if u <= 0: continue
        if u < 1.25:
            q = np.clip(np.linspace(u - .30, u, 12), 0, 1); la = o[i, 0] + 3.2 * (1 - q); lo = o[i, 1] - 13 * (1 - q); up = .052 * (1 - q ** 1.7); fd = np.linspace(0, 1, 12) ** 1.5 * (1 if u < 1 else (1.25 - u) / .25) * a; line3(l, cam, la, lo, up, (255, 190, 120), 2.6, fd)
        if u > .97 and v[i]: g = min(1, (u - .97) * 6) * (.52 + .48 * math.exp(-(u - 1) * 1.3)) * a; cv2.circle(e, (int(x[i] * 32), int(y[i] * 32)), int((2.6 + 3.2 * math.exp(-max(u - 1, 0) * 3)) * 32), tuple(int(c * g) for c in (255, 176, 104)), -1, cv2.LINE_AA, 4)
    add(im, l, 6, 1.); add(im, e, 5, 1.); return int((t > T + 1.0).sum())
MIR = word("mir", K_)
def mir(im, cam, t, a):
    """Mir, 23 March 2001: about 40S 160W. It broke into pieces that fell in a long line."""
    r = np.random.default_rng(8); l = lay(); u = (t - MIR + .35) / 1.9
    if a <= .01 or u <= 0: return
    for i in range(13):
        k = i / 12; dl = -2.6 + 6.5 * k + r.normal() * .4; dn = r.normal() * .55; q = np.clip(np.linspace(u - .26, u, 16) - .10 * r.random(), 0, 1); s = q ** 1.5; line3(l, cam, -40 + 5.5 * (1 - q) - dl * .22 + dn * s, -160 - 17 * (1 - q) + dl * s, .062 * (1 - q ** 1.8), (255, 196, 124), 2.4 + 1.6 * r.random(), np.linspace(0, 1, 16) ** 1.2 * a * (1 if u < 1.05 else max(0, 1 - (u - 1.05) * 2.5)))
        if u > 1: x, y, v = cam.at(-40 - dl * .22 + dn, -160 + dl); glow(im, x, y, 2.8, COPPER, .8 * a * min(1, (u - 1) * 6), 2.4)
    add(im, l, 7, 1., cover=.8); x, y, v = cam.at(-40, -158.6); g = ez(t, MIR + .1, MIR + .5) * a; text(im, (max(x, 76), y + 60), "Mir, 2001", 52, PAPER, g, "l", face="Gloock-Regular", sh=1.)
TOWN = [("Pitcairn", -25.067, -130.10, "r"), ("Easter Island", -27.15, -109.43, "r")]
def frame(t):
    cam = camera(t); hk = 1 - ez(t, M["pin"] - .1, M["pin"] + .3); w = win(t, K_ - .2, 99, .8); im = G.earth(cam, t, dim=.18 * win(t, X_, K_, .6, .6) + .30 * w); shade(im)
    # the hook: a point, a line straight up, people passing over
    i0 = CI + (t - 1.45) * 7.5
    beam(im, cam, 1 - ez(t, M["pin"] + .2, M["pin"] + 1.0), 1.); r = ribbon(im, cam, i0, 1 - ez(t, M["pin"] + .3, M["pin"] + 1.2), 70, 1.18)
    # look up
    up = win(t, U_ + .9, X_ + .5, .5, .5); T_OV = word("passes", U_) + .55; beam(im, cam, up, ez(t, word("only", U_) - .1, word("only", U_) + 1.1)); ribbon(im, cam, CI + (t - T_OV) * 6.5, up, 80, 1.5)
    nemo(im, cam, t, 1. - .35 * w, hk=hk, big=1 if t < K_ else .8, rings=1 - .5 * win(t, L_, U_, .5, .5) - .6 * w)
    if up > .01:
        x, y, _ = cam.at(NLA, NLO, 217 / G.KM); k = ez(t, word("only", U_) + .2, word("only", U_) + .7) * up; text(im, (x + 34, y - 6), f"{int(round(430 * ez(t, word('only', U_), word('only', U_) + 1.2) / 10) * 10)} km", 62, GOLD, k, "l", sh=1.)
    title(im, [("The nearest people", PAPER)], hk, 262, 100); text(im, (W / 2, 392), "are often in space", 122, GOLD, hk, face="Gloock-Regular")
    q = win(t, M["pin"] + .1, L_ - .1); title(im, [("The loneliest point", PAPER), ("in the ocean", GOLD)], q, 268, 98, 108)
    # the three measured lines
    aa = win(t, L_, U_ + .3, .3, .5); arcs(im, cam, t, aa); title(im, [("The nearest land?", PAPER)], win(t, L_, M["each"] - .15), 288, 104)
    title(im, [("Three islands, all", PAPER), ("2,700 km away", GOLD)], win(t, M["each"] - .1, M["nobody"] - .1), 268, 100, 110); title(im, [("Nobody lives", PAPER), ("on any of them", GOLD)], win(t, M["nobody"] - .05, U_ - .2), 268, 104, 112)
    title(im, [("Now look up", GOLD)], win(t, U_, word("only", U_) - .2), 300, 124); title(im, [("People, passing", PAPER), ("430 km overhead", GOLD)], win(t, word("only", U_) - .15, X_ - .1), 268, 100, 110)
    if .8 < up: text(im, (W / 2, 1395), "Real orbit and height, sped up. Station drawn large.", 28, ICE, .9 * win(t, U_ + 1.6, X_ - .1))
    # a day of passes
    sx = win(t, X_ + .1, K_ + .2, .4, .5)
    if sx > .01:
        l = lay(); hd = []; n = 0; T_EV = word("and", X_) - .1; keep = 1 - .55 * ez(t, T_EV, T_EV + .6)
        for i, T in enumerate(PASS):
            u = (t - X_ - .35 - i * .47) / .95
            if u <= 0: continue
            n = i + 1; m = len(T) - 1; e = min(u, 1) * m; q = np.linspace(0, e, 70); la, lo, uu = sample(T, q); fd = (.34 + .66 * np.clip(1 - (e - q) / 45, 0, 1) * (1 if u < 1 else max(0, 1 - (u - 1) * 3))) * keep * sx; en = np.clip(np.minimum(q, m - q) / 22, 0, 1); line3(l, cam, la, lo, uu, (255, 206, 140), 2.8, fd * en); hd += [(la[-1], lo[-1], uu[-1], 1)] if u < 1 else []
        add(im, l, 7, 1.)
        for la, lo, uu, _ in hd: x, y, v = cam.at(la, lo, uu); glow(im, x, y, 8, GOLD, sx * .95 if v else 0, 4)
        title(im, [("Over this horizon", PAPER), ("6 or 7 times a day", GOLD)], win(t, X_, T_EV), 268, 100, 110); title(im, [("Every time, closer", PAPER), ("than anyone on land", GOLD)], win(t, T_EV + .02, K_ - .1), 268, 100, 110); text(im, (W / 2, 1392), f"Pass {n}", 46, GOLD, win(t, X_ + .4, T_EV, .2, .2) * (n > 0), sh=1.)
        cr = win(t, T_EV + .1, K_ - .05, .5, .4); l = lay(); la, lo = ring(math.degrees(math.acos(G.KM / (G.KM + 433))), 181); line3(l, cam, la, lo, 0., (214, 206, 255), 2.4, cr * np.where(np.arange(181) % 4 < 2, 1, .0)); add(im, l, 5, 1.); x, y, _ = cam.at(-69.3, NLO); text(im, (x, y + 52), "Whenever it's up:", 34, ICE, cr, sh=1.); text(im, (x, y + 96), "within 2,400 km", 42, PAPER, cr, sh=1.)
        for (n_, la, lo, sd), (km) in zip(TOWN, ("2,720 km", "2,710 km")): c2 = win(t, word("anyone", X_) - .5, K_ - .05, .35, .4); x, y, v = cam.at(la, lo); glow(im, x, y, 7, COPPER, c2, 3.4); text(im, (x + (0 if n_ != "Pitcairn" else -20), y - 84), n_, 38, PAPER, c2, "m", sh=1.); text(im, (x + (0 if n_ != "Pitcairn" else -20), y - 42), km, 40, GOLD, c2, "m", sh=1.)
    # the spacecraft cemetery
    if w > .01:
        n = fall(im, cam, t, w); mir(im, cam, t, w); T26 = word("more", K_); q = win(t, K_ + 1.25, MIR - .15); text(im, (W / 2, 252), f"{min(n, 260)}" + ("+" if n >= 260 else ""), 170, GOLD, q * (n > 0), face="Gloock-Regular"); text(im, (W / 2, 392), "old spacecraft came down here", 66, PAPER, q, face="Gloock-Regular"); title(im, [("Even a whole", PAPER), ("space station", GOLD)], win(t, MIR - .1, END + .2), 268, 108, 114); text(im, (W / 2, 1395), "Where each one fell is drawn, not mapped", 28, ICE, .9 * win(t, K_ + 1.0, END))
    caption(im, t); text(im, (W / 2, 1566), "warmsector.com", 31, PAPER, .92, sh=.8); text(im, (W / 2, 1610), "Sea floor: NOAA ETOPO1. Orbit: CelesTrak. Coast: \u00a9 OpenStreetMap contributors", 20, ICE, .7, sh=.8); return tone(im, t)
def tone(im, t=None):
    im = np.clip(im, 0, None); hi = np.clip(im - 200, 0, None); im = im + cv2.GaussianBlur(hi, (0, 0), 7) * .25; im = 255 * (1 - np.exp(-im / 255 * 1.62)) / (1 - math.exp(-1.62)); n = 0 if t is None else np.random.default_rng(int(t * 30) % 7).normal(0, .8, (H, W, 1)); return np.clip(im + n, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex: L = list(ex.map(lambda s: cv2.resize(frame(float(s)), (540, 960), interpolation=cv2.INTER_AREA), sys.argv[3:]))
        n = 6; L += [L[0] * 0] * (-len(L) % n if len(L) > n else 0); cv2.imwrite(sys.argv[2], np.vstack([np.hstack(L[i:i + n]) for i in range(0, len(L), n)])[..., ::-1], [1, 90])
    if k == "--one": cv2.imwrite(sys.argv[2], frame(float(sys.argv[3]))[..., ::-1], [1, 94])
    if k == "--part":
        import imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n; p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", o], stdin=subprocess.PIPE)
        for j in range(a, b): p.stdin.write(frame(j / FPS).tobytes())
        p.stdin.close(); assert p.wait() == 0; print("part", i, a, b)
    if k == "--cover":
        c = G.Cam(NLA, NLO, .41, 1190, 57, -14); im = G.earth(c, 0.); shade(im); beam(im, c, 1., 1.); ribbon(im, c, CI + 1.0, 1., 70, 1.9); x, y, _ = c.at(NLA, NLO); nemo(im, c, 1.2, 1., name=0, big=1.3); text(im, (x, y + 96), "Point Nemo", 124, PAPER, 1., face="Gloock-Regular"); text(im, (W / 2, 392), "The nearest people", 104, PAPER, 1., face="Gloock-Regular"); text(im, (W / 2, 520), "are often in space", 122, GOLD, 1., face="Gloock-Regular"); text(im, (W / 2, 1480), "warmsector.com", 44, PAPER, .95); cv2.imwrite(sys.argv[2], tone(im)[..., ::-1], [1, 94])
